"""
main.py
=======
전체 파이프라인을 하루 한 번(리밸런싱 시점) 실행하는 진입점.

흐름:
Universe -> Market Data -> Regime -> Factor -> Event -> ETF Overlay(변동성타겟팅)
-> Portfolio(목표비중) -> Order Engine(수량계산) -> KIS 주문 -> Notify

scheduler.py의 run_market_hours_loop()가 하루 중 REBALANCE_HOUR 시각에
이 run_daily_pipeline()을 한 번 호출해서 "전체" 팩터/이벤트/ETF오버레이
기반 목표비중을 다시 잡고, 그 외 매시간은 scheduler의 run_hourly_check()가
훨씬 가벼운 "이벤트 재스캔 + 이벤트 발생시 즉시 자금재배분" 만 수행한다
(둘 다 execute_orders()라는 같은 실행 함수를 공유해서 로직이 어긋나지 않는다).
"""

import pandas as pd
import config
import universe as universe_module
from config import MARKET_TICKERS, ETF_TICKERS, INITIAL_CAPITAL
from data_layer import download_universe
from factors import compute_factor_score, latest_ranking
from regime import classify_regime, latest_regime, get_strategy_weights
from events import scan_all_events
from portfolio import build_target_weights, compute_rebalance_orders, explain_reallocation
from etf_overlay import apply_etf_overlay
from order_engine import build_order_plans
from kis_api import KISMockClient
from notifier import TelegramNotifier

# [실행모드 버그수정] DRY_RUN/EXECUTION_MODE는 "from config import DRY_RUN"처럼
# 이름을 직접 복사해오지 않는다. 그렇게 하면 import 시점 값이 이 모듈 안에
# 그대로 박제되어서, 나중에 콜랩에서 `config.DRY_RUN = False`로 바꿔도 이
# 파일 안의 DRY_RUN은 여전히 예전 값을 들고 있는 문제가 생긴다 (실제 지적받은
# 버그). 그래서 아래처럼 항상 config.DRY_RUN / config.EXECUTION_MODE로
# "그때그때" 읽는다 - 이러면 콜랩에서 config.DRY_RUN만 바꿔도 즉시 반영된다.


def save_target_weights(target_weights: dict, source: str = "daily_pipeline"):
    """[Stage 5] Reconciliation이 비교할 '최근에 의도했던 목표비중' 스냅샷 저장.
    실제 보유상태(source of truth)는 항상 KIS 잔고조회로만 얻는다 - 이건 비교용 참고치일 뿐이다."""
    from config import TARGET_WEIGHTS_CACHE_PATH
    import json as _json
    payload = {"updated_at": str(pd.Timestamp.today()), "source": source, "target_weights": target_weights}
    with open(TARGET_WEIGHTS_CACHE_PATH, "w", encoding="utf-8") as f:
        _json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def ranking_to_score_dict(ranking) -> dict:
    """factors.latest_ranking() 결과(DataFrame)를 {ticker: factor_score} dict로."""
    if ranking is None or ranking.empty:
        return {}
    return dict(zip(ranking["ticker"], ranking["factor_score"]))


def latest_factor_scores_all(factor_score_df) -> dict:
    """factor_score_df의 가장 최근 행 전체를 {ticker: score}로. (상위 30개만이 아니라 유니버스 전체)
    이벤트 매수 자금조달 시 "보유종목 중 가장 약한 것"을 고르려면, 보유종목이 상위 30위
    밖이어도 점수가 있어야 서로 비교가 가능하다."""
    if factor_score_df is None or factor_score_df.empty:
        return {}
    return factor_score_df.iloc[-1].dropna().to_dict()


def compute_latest_factor_scores(tickers: dict, industry_map: dict) -> dict:
    """
    [버그수정] 매일 세트(include_rebalance=False)에서는 리밸런싱 블록이 안 돌아서
    factor_scores가 끝까지 빈 dict로 남았고, 그 결과 이벤트 매수 자금조달 시
    모든 보유종목이 동점(-999)이 되어 "팩터 점수가 가장 낮은 종목부터 판다"는
    설계가 전혀 작동하지 않았다(매도 순서가 사실상 무작위). 루프 시작 시와
    날짜가 바뀔 때 이 함수로 최근 400거래일 데이터 기준 팩터점수를 계산해 채운다.
    리밸런싱과 동일한 compute_factor_score/regime 가중치를 그대로 재사용한다(전략 변경 없음).
    """
    from data_layer import download_universe_recent
    market_df = download_universe_recent(MARKET_TICKERS)
    regime = latest_regime(classify_regime(market_df)) if market_df else "unknown"
    price_df = download_universe_recent(tickers)
    factor_score_df = compute_factor_score(price_df, industry_map, get_strategy_weights(regime))
    return latest_factor_scores_all(factor_score_df)


def submit_and_confirm_order(client: KISMockClient, plan, force_signal_only: bool = False) -> "OrderPlan":
    """
    단일 주문을 CREATED -> SUBMITTED -> ACCEPTED/FAILED -> FILL_CHECK ->
    FILLED/PARTIAL_FILLED/UNKNOWN 까지 처리한다.

    force_signal_only=True면 전역 config.DRY_RUN/EXECUTION_MODE 설정과 무관하게
    이번 주문 "이것만" 신호전용으로 강제한다 (실제 매수는 라이브인데 매도만
    잠시 신호전용으로 지켜보고 싶을 때 - scheduler.run_position_revalidation이
    씀). 전역 설정을 건드리지 않으므로 다른 경로(이벤트매수/리밸런싱)는 영향 없다.

    [실측 확인 + 보완 완료] FILL_CHECK 단계는 kis_api.check_fill_status()가
    실제 체결필드(output2의 tot_ord_qty/tot_ccld_qty/tot_ccld_amt)로 판정한다.
    단, 이 값들은 "오늘 그 종목의 누적치"라서 하루에 같은 종목을 두 번 이상
    거래하면 섞인다 (실측으로 확인됨). 그래서 주문을 보내기 "직전"에 baseline
    (당일 누적)을 먼저 찍어두고, 주문 후 값과의 차분으로 이번 주문분만 골라낸다.
    """
    from order_engine import (ORDER_SUBMITTED, ORDER_FAILED, ORDER_FILL_CHECK, ORDER_NOT_SUBMITTED)

    if force_signal_only or config.EXECUTION_MODE != "auto" or config.DRY_RUN:
        plan.status = ORDER_NOT_SUBMITTED
        return plan

    # 주문 전송 직전에 당일 누적 baseline을 찍어둔다 (체결판정 델타 계산용)
    try:
        baseline = client._get_daily_totals(plan.stock_code)
    except Exception as e:
        print(f"[WARN] baseline 조회 실패, baseline 없이 진행(다건거래시 부정확 가능): {e}")
        baseline = (0, 0, 0.0)

    plan.status = ORDER_SUBMITTED
    try:
        if plan.action == "BUY":
            result = client.buy(plan.stock_code, plan.qty)
        else:
            result = client.sell(plan.stock_code, plan.qty)
    except Exception as e:
        plan.status = ORDER_FAILED
        plan.reason += f" / 주문 전송 예외: {e}"
        return plan

    plan.status = client.order_status_from_response(result)
    plan.order_id = client.order_id_from_response(result)
    if plan.status == ORDER_FAILED:
        plan.reason += f" / 주문거부: {result.get('msg1', '')}"
        return plan

    plan.status = ORDER_FILL_CHECK
    fill_status, filled_qty, filled_price = client.check_fill_status(
        plan.order_id, plan.stock_code, baseline=baseline, expected_qty=plan.qty)
    plan.status = fill_status
    plan.filled_qty = filled_qty
    plan.filled_price = filled_price
    return plan


def execute_orders(
    client: KISMockClient,
    notifier: TelegramNotifier,
    orders: list,
    tickers_names: dict,
    regime: str,
    total_asset: float,
    cash_available: float,
    current_qty: dict,
    send_summary: bool = False,
    event_count: int = 0,
    force_signal_only: bool = False,
) -> list:
    """
    orders(portfolio.compute_rebalance_orders 형식)를 받아 실제 주문수량을
    계산하고(order_engine), EXECUTION_MODE=="auto"이고 DRY_RUN=False일 때만
    실제로 KIS에 주문을 낸다. 그 외에는 신호만 텔레그램으로 보낸다.
    daily pipeline과 scheduler의 이벤트 기반 재배분이 이 함수 하나를 공유하므로
    "하루 1번 리밸런싱"과 "이벤트 발생시 즉시 재배분"의 실행 규칙이 절대 어긋나지 않는다.

    force_signal_only=True면 이 호출 "전체"를 전역 설정과 무관하게 신호전용으로
    강제한다.

    [버그수정, 2026-09-22] 예전엔 SELL/BUY 전체를 "매도 전" 현금 하나로 한 번에
    계산해두고, 매도 체결 후 실제 잔고를 다시 조회해도 "이미 계산된 BUY 수량이
    그 돈을 넘는지"만 확인했다 - 매도로 새로 확보된 현금을 실제 BUY 수량 계산에
    반영하지 않아서, 매도대금만큼 현금이 계속 남는 문제가 실전에서 발생했다
    (KODEX200 목표 24.5%인데 실제 10%만 매수된 사례 등).

    이제 순서를 명확히 분리한다:
        SELL 계산 -> SELL 제출 -> (LIVE면) 실제 잔고 재조회 -> 그 "갱신된 현금"으로
        BUY 수량을 처음부터 다시 계산 -> BUY 제출
    build_order_plans가 이미 "cash_available 넘는 수량은 자동으로 깎는다"는
    로직을 갖고 있으므로, 매도 전 계획을 재사용하지 않고 매번 새로 계산하는
    것만으로 이 문제가 해결된다 (별도의 SKIPPED_CASH 사후검사가 필요 없어짐 -
    애초에 갱신된 현금 기준으로 정확한 수량이 나오기 때문).
    """
    live_mode = (config.EXECUTION_MODE == "auto" and not config.DRY_RUN and not force_signal_only)

    sell_orders = [o for o in orders if o["action"] == "SELL"]
    buy_orders = [o for o in orders if o["action"] == "BUY"]
    order_plans = []

    # ---- 1) SELL: 보유수량 기준이라 현금과 무관 - 먼저 계산하고 바로 제출 ----
    sell_plans = []
    if sell_orders:
        price_lookup = client.get_current_prices([o["ticker"].split(".")[0] for o in sell_orders])
        price_by_ticker = {o["ticker"]: price_lookup.get(o["ticker"].split(".")[0], 0.0) for o in sell_orders}
        sell_plans = build_order_plans(
            sell_orders, total_asset=total_asset, price_lookup=price_by_ticker,
            cash_available=cash_available,  # 매도 계산엔 실질적으로 안 쓰임 (수량한도만 적용)
            current_qty_lookup={o["ticker"]: current_qty.get(o["ticker"], 0) for o in sell_orders},
        )
        for plan in sell_plans:
            submit_and_confirm_order(client, plan, force_signal_only=force_signal_only)
        order_plans.extend(sell_plans)

    # ---- 2) 매도 후 현금 반영: LIVE면 실제 재조회, DRY-RUN/신호전용이면 "매도계획이
    # 그대로 체결됐다고 가정한" 가상현금으로 시뮬레이션한다.
    # [개선, 사용자 지시] 예전엔 DRY-RUN에서 매도대금을 전혀 반영 안 해서, 미리보기의
    # BUY 계산이 "매도금액 없이 원래 현금만으로" 계산돼 실제 실행 결과와 동떨어져
    # 보였다. 이제 DRY-RUN도 "이 매도계획들이 전부 그대로 체결됐다면"을 가정한
    # 가상현금(cash_available + sum(매도 목표금액))으로 BUY를 계산해서, 실전 실행
    # 결과에 훨씬 가까운 미리보기를 보여준다. 실제 체결이 아니므로 "예상"이라고
    # 명확히 표시한다 - 실제 체결가/체결여부와 다를 수 있음(부분체결/거부 가능성).
    refreshed_cash = cash_available
    refreshed_qty = dict(current_qty)
    sell_plan_amount_sum = sum(p.amount for p in sell_plans if p.action == "SELL")
    if live_mode and sell_plans:
        try:
            client.authenticate()
            refreshed = client.get_account_summary()
            refreshed_cash = refreshed.get("cash_available", cash_available)
            refreshed_qty = {h["ticker"]: h["qty"] for h in refreshed.get("holdings", [])}
        except Exception as e:
            print(f"[WARN] 매도 후 잔고 재조회 실패, 매도 전 현금한도로 진행: {e}")
    elif sell_plans:
        # DRY-RUN/신호전용: 매도계획이 전부 그대로 체결됐다고 가정한 가상현금
        refreshed_cash = cash_available + sell_plan_amount_sum
        print(f"[INFO] (DRY-RUN 미리보기) 매도예정 {len(sell_plans)}건 목표금액 합계 "
              f"{sell_plan_amount_sum:,.0f}원을 가정해 가상현금 {refreshed_cash:,.0f}원으로 "
              f"BUY 계산 (실제 체결 아님, 참고용)")

    # ---- 3) BUY: "갱신된(또는 DRY-RUN 가상) 현금"으로 지금 처음 계산한다 (매도 전 계획 재사용 안 함) ----
    if buy_orders:
        price_lookup2 = client.get_current_prices([o["ticker"].split(".")[0] for o in buy_orders])
        price_by_ticker2 = {o["ticker"]: price_lookup2.get(o["ticker"].split(".")[0], 0.0) for o in buy_orders}
        buy_plans = build_order_plans(
            buy_orders, total_asset=total_asset, price_lookup=price_by_ticker2,
            cash_available=refreshed_cash,
            current_qty_lookup={o["ticker"]: refreshed_qty.get(o["ticker"], 0) for o in buy_orders},
        )
        for plan in buy_plans:
            if not live_mode and sell_plans:
                plan.reason += " [DRY-RUN: 매도예정금액 가정 포함, 실제 체결 아님]"
            submit_and_confirm_order(client, plan, force_signal_only=force_signal_only)
        order_plans.extend(buy_plans)

    plan_by_ticker = {p.ticker: p for p in order_plans}
    for order in orders:
        plan = plan_by_ticker.get(order["ticker"])
        order_result = {"status": plan.status, "order_id": plan.order_id} if plan else None

        if plan:
            order["reason"] += f" / 수량계산: {plan.reason}"
            order["reason"] += f" / 주문상태: {plan.status}"
            order["order_status"] = plan.status
            order["order_id"] = plan.order_id
            order["fill_price"] = plan.filled_price
            order["fill_quantity"] = plan.filled_qty
        notifier.send_trade_signal(order, tickers_names, regime, order_result)

    if send_summary:
        notifier.send_daily_summary(orders, regime, event_count)

    return order_plans


def print_rebalance_final_check(client: KISMockClient, ticker_names: dict, target_weights: dict):
    """
    [사용자 지시 반영] 리밸런싱이 끝난 뒤, "왜 현금이 남았는지 바로 확인 가능하게"
    목표비중 vs 실제비중 vs 현금비중을 표로 출력한다. LIVE 모드에서 실제
    주문이 다 나간 뒤에만 의미가 있으므로 run_daily_pipeline에서만 호출한다.
    """
    try:
        account = get_account_state(client, universe=ticker_names)
    except Exception as e:
        print(f"[WARN] REBALANCE FINAL CHECK: 최종 잔고 재조회 실패: {e}")
        return

    actual_weights = {h["ticker"]: h["weight"] for h in account["holdings"]}
    total_asset = account["total_asset"] or 1.0
    cash_pct = account["cash_available"] / total_asset if total_asset else 0.0

    print("\n[REBALANCE FINAL CHECK]")
    print(f"Total Asset: {account['total_asset']:,.0f}")
    print(f"Cash: {account['cash_available']:,.0f} ({cash_pct*100:.2f}%)\n")
    print("Target / Actual")
    all_tickers = sorted(set(target_weights) | set(actual_weights))
    actual_sum = 0.0
    for t in all_tickers:
        tgt = target_weights.get(t, 0.0)
        act = actual_weights.get(t, 0.0)
        actual_sum += act
        name = ticker_names.get(t, t)
        print(f"  {t}({name})  Target {tgt*100:5.1f}% / Actual {act*100:5.1f}% / Diff {(act-tgt)*100:+5.1f}%p")

    print(f"\nTarget Weight Sum: {sum(target_weights.values())*100:.1f}%")
    print(f"Actual Invested: {actual_sum*100:.2f}%  (Cash {cash_pct*100:.2f}%)")


def resolve_ticker(pdno: str, universe: dict) -> str:
    """
    [버그수정 + 보완] KIS 잔고조회(get_balance)는 종목코드를 접미사 없이 순수
    6자리(pdno, 예: '001450')로 준다. 반면 시스템 나머지(universe/factor
    ranking/target_weights)는 전부 '001450.KS'처럼 .KS/.KQ 접미사가 붙은
    yfinance 스타일 코드를 쓴다. 이 불일치 때문에 "같은 종목"을 "서로 다른
    두 종목"으로 착각해서, 원래 보유종목마다 (bare code)를 팔고 (suffix code)를
    다시 사는 불필요한 이중주문이 실제로 발생했다 (2026-09-21 실전에서 확인).

    [추가 발견, 2026-09-21] 처음 수정 때는 종목 유니버스(tickers dict)에서만
    찾아서, ETF(예: KODEX200 069500)처럼 유니버스가 아니라 config.ETF_TICKERS에
    별도로 있는 코드는 여전히 매칭이 안 돼서 Reconciliation에서 "069500.KS는
    목표만 있고 069500은 실제만 있는" 것처럼 잘못된 POSITION_MISMATCH가 찍히는
    문제가 실전에서 확인됐다. 그래서 ETF_TICKERS도 함께 찾아보도록 보완했다.

    universe(그날의 유니버스 {yf_ticker: name}) + ETF_TICKERS에서 같은 6자리
    코드를 찾아 접미사를 붙여주고, 어디에도 없는 종목(추적 대상 밖)이면 원래
    pdno를 그대로 반환한다 - 그런 종목은 어차피 target_weights에도 없어서
    "전량 매도 후보"로 잡히는 게 맞는 동작이다.
    """
    if not pdno:
        return pdno
    from config import ETF_TICKERS
    combined = {**(universe or {}), **ETF_TICKERS}
    if any(pdno == t.split(".")[0] for t in combined):
        return next(t for t in combined if pdno == t.split(".")[0])
    return pdno


def get_account_state(client: KISMockClient, universe: dict = None) -> dict:
    """계좌 인증+조회를 한 번에, 실패해도 안전한 기본값으로 대체.
    universe가 주어지면 보유종목 코드를 yfinance 스타일(.KS/.KQ)로 정규화한다.

    [버그수정] 조회 실패 시 반환하던 {"total_asset": 0.0, "holdings": []}가
    호출부에서 "total_asset or INITIAL_CAPITAL" 같은 fallback과 만나면
    0.0이 falsy라서 초기자본(1억)으로 치환되고, holdings=[]과 합쳐져
    "보유종목 없음, 총평가금액 1억"이라는 - 실패 표시가 전혀 없는 - 그럴듯한
    가짜 스냅샷이 만들어져서 그대로 텔레그램에 나간 사고가 실전에서 발생했다.
    이제 실패 시 query_failed=True를 명시적으로 심어서, 호출부가 "진짜 빈 계좌"와
    "조회 실패"를 구분할 수 있게 한다.
    """
    try:
        client.authenticate()
        summary = client.get_account_summary()
    except Exception as e:
        print(f"[WARN] 계좌 조회 실패, 계좌정보 없이 진행: {e}")
        return {"total_asset": 0.0, "cash_available": 0.0, "holdings": [], "query_failed": True}

    if universe:
        for h in summary.get("holdings", []):
            h["ticker"] = resolve_ticker(h["ticker"], universe)
    summary.setdefault("query_failed", False)
    return summary


def run_daily_pipeline(
    kis_app_key: str,
    kis_app_secret: str,
    kis_account_no: str,
    telegram_token: str,
    telegram_chat_id: str,
    tickers: dict = None,
    industry_map: dict = None,
):
    notifier = TelegramNotifier(telegram_token, telegram_chat_id)
    client = KISMockClient(kis_app_key, kis_app_secret, kis_account_no)

    if tickers is None or industry_map is None:
        print("[0/7] 유니버스 구성...")
        tickers, industry_map = universe_module.get_universe()

    print(f"[1/7] 시장/종목 데이터 다운로드... ({len(tickers)}종목)")
    price_df = download_universe(tickers)
    market_df = download_universe(MARKET_TICKERS)
    kospi_df = market_df.get("^KS11")

    print("[2/7] Market Regime 판별...")
    regime_df = classify_regime(market_df)
    regime = latest_regime(regime_df)
    strategy_weights = get_strategy_weights(regime)
    print(f"    -> 현재 Regime: {regime}")

    print("[3/7] Factor Score 계산...")
    factor_score_df = compute_factor_score(price_df, industry_map, strategy_weights)
    ranking = latest_ranking(factor_score_df, tickers, top_n=30)

    print("[4/7] 이벤트 탐지/검증...")
    events = scan_all_events(price_df, kospi_df)
    print(f"    -> 감지된 이벤트 {len(events)}건")

    print("[5/7] 계좌조회 및 목표비중(팩터+이벤트+ETF변동성오버레이) 산출...")
    account = get_account_state(client, universe=tickers)

    # [버그수정, 긴급] 계좌조회가 실패했는데 "경고만 찍고 그대로 진행"하면, 실제로는
    # 보유종목이 있는데도 total_asset=0(빈 계좌 취급)으로 리밸런싱을 계산하게 된다.
    # 그러면 "지금 아무것도 없다"고 착각한 채 전체 목표포트폴리오를 처음부터 다시
    # 사려는 주문이 나갈 수 있다 - 이미 보유 중인 위에 중복으로 매수가 나가는
    # 실질적 사고로 이어질 수 있는 지점이라, 여기서는 예외적으로 "경고 후 진행"이
    # 아니라 이번 리밸런싱 자체를 건너뛴다 (핵심 잔고조회 실패시 주문 보류 원칙).
    if account.get("query_failed"):
        print("[ERROR] 계좌 조회 실패 - 실제 보유현황을 알 수 없어 이번 리밸런싱을 건너뜁니다 "
              "(잘못된 기준으로 중복매수하는 것을 막기 위함). 다음 실행 때 재시도하세요.")
        return {"skipped": True, "reason": "account_query_failed"}

    current_weights = {h["ticker"]: h["weight"] for h in account["holdings"]}
    current_qty = {h["ticker"]: h["qty"] for h in account["holdings"]}
    total_asset = account["total_asset"] or INITIAL_CAPITAL

    stock_target_weights = build_target_weights(ranking, current_weights, events, current_regime=regime)
    target_weights, overlay_info = apply_etf_overlay(stock_target_weights, regime, kospi_df)
    print(f"    -> ETF/현금 오버레이: {overlay_info}")
    orders = compute_rebalance_orders(target_weights, current_weights)
    orders = explain_reallocation(orders, events)
    save_target_weights(target_weights, source="daily_pipeline")

    print(f"[6/7] 주문 실행({config.EXECUTION_MODE}, DRY_RUN={config.DRY_RUN}) 및 알림 전송...")
    notify_names = {**tickers, **ETF_TICKERS}
    order_plans = execute_orders(
        client, notifier, orders, notify_names, regime,
        total_asset, account["cash_available"], current_qty,
        send_summary=True, event_count=len(events),
    )

    print("완료.")

    if config.EXECUTION_MODE == "auto" and not config.DRY_RUN:
        print_rebalance_final_check(client, tickers, target_weights)

    return {
        "regime": regime, "ranking": ranking, "events": events,
        "factor_scores_all": latest_factor_scores_all(factor_score_df),
        "orders": orders, "order_plans": order_plans, "overlay_info": overlay_info,
    }


if __name__ == "__main__":
    print("이 파일은 콜랩/노트북에서 run_daily_pipeline()을 호출하는 방식으로 쓴다.")
    print("직접 실행 시에는 API 키를 환경변수 등에서 읽어오도록 아래를 수정할 것.")
