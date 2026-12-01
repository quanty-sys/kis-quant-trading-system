"""
order_engine.py
================
portfolio.py가 만든 "목표비중 delta"를 실제 KIS 주문(종목코드/수량)으로 바꾼다.

이 파일이 원래 main.py에 TODO로 비어있던 부분이다 (README "다음 할 일 3번").
일부러 비워뒀던 이유가 "실수하면 바로 손실"이기 때문이므로, 아래 원칙을 지킨다.

    1) 목표비중 -> 목표금액 -> 현재가로 나눠서 "몇 주"인지 계산 (내림, 소수 買 없음)
    2) 매수 시 실제 주문가능금액(현금)을 절대 넘기지 않는다
    3) 매도 시 실제 보유수량을 절대 넘기지 않는다
    4) 계산에 필요한 현재가/현금/보유수량 중 하나라도 못 가져오면
       그 종목 주문은 "SKIP"하고 이유를 남긴다 (모르는 값으로 임의 진행하지 않음)
"""

from dataclasses import dataclass, field

# 주문 상태 (Stage 5 확장): "주문을 보냈다 = 체결됐다"를 가정하지 않기 위한
# 상태 구분. 사용자 지시 그대로: ORDER_ACCEPTED != FILLED.
#
#   CREATED -> SUBMITTED -> ACCEPTED -> FILL_CHECK -> FILLED / PARTIAL_FILLED / FAILED / UNKNOWN
#
# [실측 확인 완료, README 참고] FILL_CHECK 단계에서 실제 체결수량/체결가를 판정하는
# kis_api.check_fill_status()가 실제 응답(output2의 tot_ord_qty/tot_ccld_qty/
# pchs_avg_pric)으로 검증 완료됐다. 단, output1이 비어있어 개별 주문(ODNO) 단위가
# 아니라 "그 종목의 당일 누적 체결" 기준이라는 한계는 남아있다 (WARNING).
ORDER_CREATED = "CREATED"
ORDER_SUBMITTED = "SUBMITTED"
ORDER_ACCEPTED = "ACCEPTED"
ORDER_FAILED = "FAILED"
ORDER_FILL_CHECK = "FILL_CHECK"
ORDER_FILLED = "FILLED"
ORDER_PARTIAL_FILLED = "PARTIAL_FILLED"
ORDER_UNKNOWN = "UNKNOWN"
ORDER_SKIPPED_CASH = "SKIPPED_CASH"  # 매도 미확인 상태에서 그 대금으로 매수하려다 현금부족으로 건너뜀
ORDER_NOT_SUBMITTED = "NOT_SUBMITTED"  # DRY_RUN이거나 EXECUTION_MODE!=auto - 애초에 안 보냄


@dataclass
class OrderPlan:
    ticker: str
    stock_code: str
    action: str          # "BUY" | "SELL" | "SKIP"
    qty: int
    price: float
    amount: float
    reason: str = ""
    status: str = ORDER_CREATED  # main.execute_orders()가 실제 API 응답을 보고 갱신
    order_id: str = None
    filled_qty: int = None
    filled_price: float = None


def _stock_code(ticker: str) -> str:
    """'005930.KS' / '005930.KQ' -> '005930' (KIS API는 6자리 코드만 받음)."""
    return ticker.split(".")[0]


def compute_order_qty(
    ticker: str,
    action: str,
    delta_weight: float,
    total_asset: float,
    current_price: float,
    cash_available: float,
    current_qty: int,
    full_liquidation: bool = False,
) -> OrderPlan:
    """
    단일 종목에 대해 목표비중 변화(delta_weight)를 실제 주문수량으로 변환한다.

    Parameters
    ----------
    delta_weight   : portfolio.compute_rebalance_orders()가 계산한 (target - current) 비중차
    total_asset    : 계좌 총평가금액 (kis_api.get_balance()의 output2 tot_evlu_amt)
    current_price  : 현재가 (kis_api.get_current_price())
    cash_available : 주문가능현금 (매수 한도로 사용)
    current_qty    : 현재 보유수량 (매도 한도로 사용)
    full_liquidation : [버그수정] target_weight==0인 완전청산 대상 여부.
        보유비중이 아주 작으면(예: 0.4%) target_amount(=delta_weight*total_asset)가
        주가보다 작아져서 raw_qty가 0으로 계산되고, "청산하라는 의도"인데도
        "계산수량 0주"로 스킵되는 문제가 실전에서 확인됐다 (삼성물산 1주 사례).
        완전청산은 애초에 금액 기준으로 수량을 "계산"할 필요가 없다 - 그냥
        보유수량 전부를 매도수량으로 쓰면 되므로, 이 플래그가 True면 금액 계산을
        건너뛰고 current_qty를 그대로 매도수량으로 확정한다.
    """
    stock_code = _stock_code(ticker)

    if full_liquidation and action == "SELL":
        if current_qty <= 0:
            return OrderPlan(ticker, stock_code, "SKIP", 0, current_price or 0, 0,
                              reason="완전청산 대상이나 보유수량 0 - 매도 불필요")
        return OrderPlan(ticker, stock_code, "SELL", current_qty, current_price or 0,
                          current_qty * (current_price or 0),
                          reason=f"목표비중 0%(완전청산) -> 보유 전량 {current_qty}주 매도")

    if not current_price or current_price <= 0:
        return OrderPlan(ticker, stock_code, "SKIP", 0, 0, 0,
                          reason="현재가 조회 실패/0원 - 수량 계산 불가")

    target_amount = abs(delta_weight) * total_asset
    raw_qty = int(target_amount // current_price)  # 소수점 이하 버림 - 초과 주문 방지

    if raw_qty <= 0:
        return OrderPlan(ticker, stock_code, "SKIP", 0, current_price, 0,
                          reason=f"delta_weight({delta_weight:.4f}) 기준 계산수량이 0주")

    if action == "BUY":
        max_affordable_qty = int(cash_available // current_price) if current_price else 0
        qty = min(raw_qty, max_affordable_qty)
        if qty <= 0:
            return OrderPlan(ticker, stock_code, "SKIP", 0, current_price, 0,
                              reason=f"주문가능현금 부족 (필요 {target_amount:,.0f}원, "
                                     f"가용 {cash_available:,.0f}원)")
        return OrderPlan(ticker, stock_code, "BUY", qty, current_price, qty * current_price,
                          reason=f"목표금액 {target_amount:,.0f}원 -> {qty}주 매수 "
                                 f"(현금한도로 {raw_qty - qty}주 축소)" if qty < raw_qty else
                                 f"목표금액 {target_amount:,.0f}원 -> {qty}주 매수")

    elif action == "SELL":
        qty = min(raw_qty, current_qty)
        if qty <= 0:
            return OrderPlan(ticker, stock_code, "SKIP", 0, current_price, 0,
                              reason=f"보유수량 없음/부족 (계산 {raw_qty}주, 보유 {current_qty}주)")
        return OrderPlan(ticker, stock_code, "SELL", qty, current_price, qty * current_price,
                          reason=f"목표금액 {target_amount:,.0f}원 -> {qty}주 매도"
                                 + (f" (보유수량 한도로 {raw_qty - qty}주 축소)" if raw_qty > current_qty else ""))

    return OrderPlan(ticker, stock_code, "SKIP", 0, current_price, 0,
                      reason=f"알 수 없는 action: {action}")


def build_order_plans(
    orders: list,
    total_asset: float,
    price_lookup: dict,
    cash_available: float,
    current_qty_lookup: dict,
) -> list:
    """
    portfolio.compute_rebalance_orders() 결과(list of dict) 전체를 OrderPlan 리스트로 변환.
    매도 주문을 먼저 처리해서 현금을 확보한 뒤 매수 가능현금을 갱신하는 순서를 지킨다
    (매도가 먼저, 매수가 나중 - portfolio.py에서도 이미 이 순서로 정렬해서 넘겨줌).

    [Stage 1 수정] 기존에는 매도 주문 계산 직후 `remaining_cash += plan.amount`로
    "매도가 즉시 체결됐다"고 가정하고 바로 다음 매수의 현금여력에 반영했다.
    실제로는 주문을 보낸 것과 체결된 것은 다르므로(주문거부/부분체결 가능),
    이번 배치 안에서는 매도대금을 미확정 상태로 두고 매수 가능현금에 더하지
    않는다 (보수적 baseline). 즉 이번 배치의 매수들은 "이 배치 시작 시점에
    이미 확보돼 있던 현금(cash_available)"만으로 계산되고, 그 한도를 넘는
    매수는 SKIP된다 - 실제 매도 체결이 확인된 뒤(다음 사이클의 잔고재조회)
    에야 그 자금으로 매수할 수 있다. 이건 "기회를 좀 놓치더라도 없는 돈으로
    사지는 않는다"는 안전 원칙이다.
    """
    plans = []
    remaining_cash = cash_available

    for o in orders:
        ticker = o["ticker"]
        price = price_lookup.get(ticker)
        current_qty = current_qty_lookup.get(ticker, 0)

        plan = compute_order_qty(
            ticker=ticker,
            action=o["action"],
            delta_weight=o["delta"],
            total_asset=total_asset,
            current_price=price,
            cash_available=remaining_cash,
            current_qty=current_qty,
            full_liquidation=o.get("full_liquidation", False),
        )
        plans.append(plan)

        if plan.action == "BUY":
            remaining_cash -= plan.amount
        # SELL: 체결 미확인 상태이므로 remaining_cash에 반영하지 않는다 (위 설명 참고)

    return plans
