"""
portfolio.py
============
Portfolio Engine: Factor Ranking + Event Overlay + Capital Reallocation
-> 최종 목표비중(Target Weight) 산출.

이 모듈이 하는 일은 "종목 선정"이 아니라 "자금배분 결정"이다.
현재 보유 비중과 목표 비중의 차이(delta)를 계산하는 것까지가 이 모듈의 역할이고,
그 delta를 실제 주문수량으로 바꾸는 것은 order_engine.py 가 담당한다.
"""

import pandas as pd
from config import MAX_WEIGHT_PER_STOCK, MAX_POSITIONS, MIN_DELTA


def build_target_weights(
    factor_ranking: pd.DataFrame,
    current_weights: dict,
    events: list,
    current_regime: str = "unknown",
    max_positions: int = None,
) -> dict:
    """
    factor_ranking: factors.latest_ranking() 결과 (ticker, name, factor_score)
    current_weights: {ticker: 현재 비중(0~1)} - 실제로는 kis_api.get_balance() 결과에서 계산
    events: events.scan_all_events() 결과

    [Stage 3 변경] 이벤트 가산점을 quality_label(Strong=+0.30/Medium=+0.15) 고정값에서
    실측 기대순알파 기반으로 교체 (compute_event_driven_reallocation과 동일한 근거 -
    Quality Score가 미래수익과 단조관계 없음이 확인됐기 때문). 과거 통계가 없거나
    기대순알파가 마이너스인 이벤트는 가산점 0 (즉 팩터 랭킹에 아무 영향 안 줌).

    반환: {ticker: target_weight} - 합계는 1.0을 넘지 않도록 정규화됨
    """
    if factor_ranking.empty:
        return current_weights

    max_positions = max_positions if max_positions is not None else MAX_POSITIONS
    scores = factor_ranking.set_index("ticker")["factor_score"].to_dict()

    from config import EVENT_ALPHA_TO_FULL_SIZE_PCT, EVENT_DAILY_BONUS_MAX
    for ev in events:
        ticker = ev["ticker"]
        net_alpha, _, _ = expected_net_alpha(ev["event_types"], current_regime)
        bonus = 0.0
        if net_alpha is not None and net_alpha > 0:
            bonus = min(net_alpha / EVENT_ALPHA_TO_FULL_SIZE_PCT, 1.0) * EVENT_DAILY_BONUS_MAX
        if ticker in scores:
            scores[ticker] += bonus
        elif bonus > 0:
            scores[ticker] = bonus  # factor ranking에는 없지만 이벤트로 새로 편입되는 경우

    # 상위 max_positions개만 남기고 나머지는 비중 0 (청산 후보)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:max_positions]
    total_score = sum(max(s, 0) for _, s in ranked)
    if total_score <= 0:
        return current_weights

    target = {}
    for ticker, score in ranked:
        w = max(score, 0) / total_score
        target[ticker] = min(w, MAX_WEIGHT_PER_STOCK)  # 종목당 최대비중 제약

    # [버그수정] 예전엔 상한에 걸려 남은 비중을 top_ticker 하나에만 몰아넣었는데,
    # top_ticker도 이미 상한이면 그 비중이 그냥 증발해서(target 합이 100% 미만으로
    # 영구히 고정) 현금이 의도치 않게 남는 원인이 됐다 (실전에서 확인됨). 대신
    # "아직 상한에 안 걸린 종목들에게 비례배분"을 반복(water-filling)해서, 종목수 x
    # 상한이 100% 이상인 한 실제로 100%까지 채워지도록 한다.
    for _ in range(len(target)):  # 최악의 경우 종목 수만큼 반복하면 반드시 수렴
        allocated = sum(target.values())
        remainder = 1.0 - allocated
        if remainder <= 1e-6:
            break
        not_capped = {t: w for t, w in target.items() if w < MAX_WEIGHT_PER_STOCK - 1e-9}
        if not not_capped:
            break  # 전원 상한 도달 - 종목수 x 상한 자체가 100% 미만인 구조적 한계
        weight_sum = sum(not_capped.values()) or 1.0
        for t, w in not_capped.items():
            share = remainder * (w / weight_sum)
            target[t] = min(target[t] + share, MAX_WEIGHT_PER_STOCK)

    return target


def compute_rebalance_orders(target_weights: dict, current_weights: dict, min_delta: float = None) -> list:
    """
    목표비중과 현재비중을 비교해서 실제로 실행할 매수/매도 delta 리스트를 만든다.
    min_delta보다 작은 변화는 무시한다 (불필요한 잦은 매매 방지, baseline TODO-검증,
    config.MIN_DELTA로 이관됨).

    [버그수정] target_weight==0(완전 청산 대상)인데 current_weight가 min_delta보다
    작으면(예: 0.4%) 예전엔 "변화가 작다"고 걸러져서 영구히 자투리로 남았다
    (실전에서 확인: 부분체결로 남은 1주가 계속 안 팔림). "0%가 목표면 min_delta와
    무관하게 완전 청산한다"는 예외를 추가한다 - 다른 delta 판단(min_delta)에는
    영향 없음, 이 케이스만 예외.
    """
    min_delta = min_delta if min_delta is not None else MIN_DELTA
    all_tickers = set(target_weights) | set(current_weights)
    orders = []
    for ticker in all_tickers:
        cur = current_weights.get(ticker, 0.0)
        tgt = target_weights.get(ticker, 0.0)
        delta = tgt - cur
        is_full_liquidation = (tgt == 0.0 and cur > 0.0)
        if abs(delta) < min_delta and not is_full_liquidation:
            continue
        orders.append({
            "ticker": ticker,
            "current_weight": round(cur, 4),
            "target_weight": round(tgt, 4),
            "delta": round(delta, 4),
            "action": "BUY" if delta > 0 else "SELL",
            "source": "factor_rebalance",
            "full_liquidation": is_full_liquidation,
        })
    # 매도를 먼저, 매수를 나중에 실행하도록 정렬 (현금 확보 우선)
    orders.sort(key=lambda o: o["delta"])
    return orders


def explain_reallocation(orders: list, events: list) -> list:
    """
    각 주문에 대해 "왜 이 판단을 했는지" 사람이 읽을 근거 문자열을 붙인다.
    notifier.py가 이 결과를 그대로 알림 메시지로 사용한다.
    """
    event_map = {ev["ticker"]: ev for ev in events}
    explained = []
    for o in orders:
        reason_parts = []
        ev = event_map.get(o["ticker"])
        if ev:
            reason_parts.append(
                f"이벤트 감지: {', '.join(ev['event_types'])} "
                f"(품질 {ev['quality_label']}, 점수 {ev['quality_score']})"
            )
        if o["action"] == "BUY":
            reason_parts.append(f"목표비중 {o['target_weight']*100:.1f}%로 확대 (+{o['delta']*100:.1f}%p)")
        else:
            reason_parts.append(f"목표비중 {o['target_weight']*100:.1f}%로 축소 ({o['delta']*100:.1f}%p)")
        o["reason"] = " / ".join(reason_parts)
        explained.append(o)
    return explained


def build_replacement_buys(exit_orders: list, factor_scores: dict, current_weights: dict) -> list:
    """
    [확장] Strategy/Risk Exit로 "전망이 안 좋아서" 판 자금을, 그날 팩터랭킹
    기준 아직 안 갖고 있는 최상위 종목에 재배치한다 ("매도한 다음 다른 거
    매수"). 새 판단로직을 만들지 않고 이미 있는 factor_scores(하루 1번
    리밸런싱에서 나온 순위)를 그대로 재사용한다.

    factor_scores가 비어있으면(예: 첫 리밸런싱 전) 억지로 아무거나 사지
    않고 그냥 현금으로 남긴다 - "판단할 데이터가 없으면 매매 안 함" 원칙 유지.
    """
    from config import MAX_WEIGHT_PER_STOCK
    freed = sum(-o["delta"] for o in exit_orders if o["action"] == "SELL")
    if freed < 0.005 or not factor_scores:
        return []

    just_sold = {o["ticker"] for o in exit_orders}
    held_or_sold = set(current_weights) | just_sold
    candidates = sorted(
        (t for t in factor_scores if t not in held_or_sold),
        key=lambda t: -factor_scores[t],
    )
    if not candidates:
        return []

    best = candidates[0]
    target_weight = min(freed, MAX_WEIGHT_PER_STOCK)
    if target_weight < 0.005:
        return []

    return [{
        "ticker": best,
        "current_weight": 0.0,
        "target_weight": round(target_weight, 4),
        "delta": round(target_weight, 4),
        "action": "BUY",
        "source": "risk_realloc",
        "reason": (f"Exit로 확보한 자금({freed*100:.1f}%p)을 그날 팩터랭킹 최상위 "
                   f"미보유종목({best})에 재배치"),
    }]


def build_exit_orders(decisions: list, current_weights: dict) -> list:
    """
    position_manager.revalidate_all_positions() 결과를 실제 주문 형식으로 변환한다.
    HOLD는 주문을 만들지 않지만(로그/알림에서는 여전히 노출됨), REDUCE/SELL만
    order 리스트에 담는다. reason에 "[STRATEGY_EXIT]"/"[RISK_EXIT]" 접두사를 붙여
    Factor Rebalance/Event Exit/Risk Exit을 서로 다른 사유로 구분해서 기록한다.
    """
    from config import REDUCE_CUT_FRACTION
    orders = []
    for d in decisions:
        if d["action"] == "HOLD":
            continue
        ticker = d["ticker"]
        current_weight = current_weights.get(ticker, 0.0)
        if current_weight <= 0:
            continue

        tag = f"[{d['reason_category']}]"
        checks = d["triggered_strategy_checks"] + d["triggered_risk_checks"]
        check_str = ", ".join(checks) if checks else "(세부조건 없음)"

        if d["action"] == "SELL":
            target_weight = 0.0
            reason = (f"{tag} 전량매도 - Strategy Exit Score {d['strategy_exit_score']}, "
                      f"Risk Exit Score {d['risk_exit_score']} (걸린 조건: {check_str})")
        else:  # REDUCE
            target_weight = current_weight * (1 - REDUCE_CUT_FRACTION)
            reason = (f"{tag} 비중축소 - Strategy Exit Score {d['strategy_exit_score']}, "
                      f"Risk Exit Score {d['risk_exit_score']} (걸린 조건: {check_str})")

        delta = target_weight - current_weight
        if abs(delta) < 0.005:
            continue
        orders.append({
            "ticker": ticker,
            "current_weight": round(current_weight, 4),
            "target_weight": round(target_weight, 4),
            "delta": round(delta, 4),
            "action": "SELL",  # order_engine 입장에서는 REDUCE도 방향은 SELL
            "reason": reason,
            "source": "event_exit" if d["reason_category"] == "STRATEGY_EXIT" else "risk_engine",
        })
    return orders


def _event_stats_key(event_types: list) -> str:
    return "+".join(sorted(event_types))


_EVENT_STATS_CACHE = None  # 프로세스 내 재사용 (매번 파일 재로딩 방지)


def load_event_stats(force_reload: bool = False) -> dict:
    """
    research_engine.export_operational_stats()가 저장한 (event_type x regime)
    실측 통계 캐시를 읽는다. 파일이 없으면 None을 반환하고, 호출부는 이 경우
    이벤트 매매를 비활성화해야 한다 (숫자를 지어내지 않는다는 원칙).
    """
    global _EVENT_STATS_CACHE
    if _EVENT_STATS_CACHE is not None and not force_reload:
        return _EVENT_STATS_CACHE
    import json
    import os
    from config import EVENT_STATS_CACHE_PATH
    if not os.path.exists(EVENT_STATS_CACHE_PATH):
        return None
    with open(EVENT_STATS_CACHE_PATH, "r", encoding="utf-8") as f:
        payload = json.load(f)
    lookup = {(e["event_type"], e["regime"]): e for e in payload["entries"]}
    _EVENT_STATS_CACHE = {"lookup": lookup, "meta": payload}
    return _EVENT_STATS_CACHE


def expected_net_alpha(event_types: list, regime: str) -> tuple:
    """
    이벤트유형(조합) x 현재regime에 대한 실측 기대순알파(=median_excess_5d - 거래비용)를
    조회한다. regime별 표본이 부족(reliable=False)하거나 없으면 event_type
    "overall"(전체 regime 통합) 통계로 fallback한다.

    반환: (net_alpha: float|None, source_entry: dict|None, note: str)
          net_alpha가 None이면 "판단할 데이터 자체가 없다"는 뜻 (캐시 없음/
          이 조합 기록 없음) - 이 경우 호출부는 반드시 매매를 하지 않는다.
    """
    cache = load_event_stats()
    if cache is None:
        return None, None, ("event_stats 캐시 없음 - research_engine.export_operational_stats() "
                             "먼저 실행 필요 (이벤트 매매 비활성화됨)")

    key = _event_stats_key(event_types)
    lookup = cache["lookup"]
    entry = lookup.get((key, regime))
    note = f"regime={regime} 실측 {entry['count']}건" if entry and entry.get("reliable") else None

    if entry is None or not entry.get("reliable"):
        fallback = lookup.get((key, "overall"))
        if fallback is not None:
            entry = fallback
            note = f"regime별 표본부족(또는 없음) -> overall 실측 {entry['count']}건으로 대체"

    if entry is None or entry.get("net_of_cost_5d") is None:
        return None, None, f"'{key}' 이벤트유형에 대한 과거 통계 없음"

    # [버그수정, 2026-09-24 실측 진단에서 발견] overall로 대체한 통계도 표본이 부족할 수
    # 있는데 그걸 다시 확인하지 않아서, 표본 10건짜리 조합(breakout+sharp_drop_rebound+
    # volume_spike, median +3.9%)이 "통과"로 판정되어 최대비중(8%) 베팅 대상이 되고
    # 있었다. "표본이 적은 조합의 수익률을 강한 신호로 쓰지 않는다"는 원칙대로,
    # 최종 채택된 통계가 신뢰기준(MIN_RELIABLE_SAMPLE) 미달이면 매매하지 않는다.
    if not entry.get("reliable"):
        return None, entry, (f"'{key}' 표본부족 ({entry['count']}건 < 신뢰기준) - "
                             f"국면별·전체 모두 신뢰기준 미달이라 판단 보류")

    return entry["net_of_cost_5d"], entry, note


def compute_event_driven_reallocation(
    event: dict,
    current_weights: dict,
    factor_scores: dict,
    current_regime: str = "unknown",
    max_buy_weight: float = None,
    min_score_for_action: int = None,
    available_cash_weight: float = 0.0,
) -> list:
    """
    "장중 이벤트 1건 발생 -> 그 즉시 얼마나 사고, 뭘 팔아서 자금을 마련할지"를
    결정한다 (하루 1번 하는 전체 리밸런싱과 별개로 scheduler.py가 매시간 호출).

    [Stage 3 변경] Quality Score 선형 스케일링을 버리고, Event Research Engine이
    실측한 (event_type x regime) median 초과수익 기반으로 바꿨다. Quality Score
    검증 결과 미래수익과 단조적 관계가 없다는 게 확인됐기 때문 (60-79점이
    40-59점보다 나빴음). 이제 Quality Score는 "최소 신호 品質 필터"로만 쓰고
    (min_score_for_action, baseline=EVENT_MIN_SCORE_FOR_ANY_ACTION=40),
    "얼마나 살지"는 아래 공식이 결정한다:

        expected_net_alpha = median_excess_return_5d(그 event_type, 그 regime) - 거래비용
                             (표본부족시 event_type 전체 통계로 자동 fallback)
        buy_weight = clip(expected_net_alpha / EVENT_ALPHA_TO_FULL_SIZE_PCT
                           * EVENT_TRIM_MAX_PCT, 0, EVENT_TRIM_MAX_PCT)

    expected_net_alpha가 0 이하로 나오면(과거 데이터상 이 조합이 손해였다는 뜻)
    buy_weight=0이 되어 실제로 아무 매매도 하지 않는다 - "breakout은 bear에서
    금지" 같은 규칙을 하드코딩한 게 아니라, 실측 median이 음수로 나오는 조합은
    이 공식이 자동으로 걸러내는 구조다 (하드코딩 금지 원칙 반영).

    이 함수는 "이 이벤트 하나"에 대한 자금재배분만 계산한다. 여러 이벤트가
    동시에 뜰 때 총 편입 한도(EVENT_TOTAL_EXPOSURE_CAP)를 넘지 않게 하는
    책임은 호출부(scheduler.py)에 있다.

    [Stage 5] available_cash_weight(전체자산 대비 여유현금 비중)가 있으면
    다른 종목을 팔기 전에 그 현금부터 쓴다. 원래는 항상 "다른 종목을 팔아서
    자금을 마련"하려고 해서, 보유종목이 없거나 현금이 남아있어도 이벤트
    매수가 전혀 안 나가는 버그가 있었다 (실제 테스트로 발견, 수정됨).

    매도 대상 선정 ("가장 비효율적인 종목"):
        factor_scores(팩터 랭킹 점수)를 기준으로 현재 보유종목 중 점수가 가장
        낮은 종목부터 순서대로 필요한 만큼만 덜어낸다. factor_scores에 없는
        보유종목(신규 상장 등)은 가장 먼저 매도 후보로 취급한다(TODO-검증).

    반환: portfolio.compute_rebalance_orders()와 같은 형식의 order list.
          매매하지 않기로 판단하면 빈 리스트를 반환한다 (Ignore).
    """
    from config import EVENT_TRIM_MAX_PCT, EVENT_MIN_SCORE_FOR_ANY_ACTION, EVENT_ALPHA_TO_FULL_SIZE_PCT
    max_buy_weight = max_buy_weight if max_buy_weight is not None else EVENT_TRIM_MAX_PCT
    min_score_for_action = min_score_for_action if min_score_for_action is not None else EVENT_MIN_SCORE_FOR_ANY_ACTION

    if event["quality_score"] < min_score_for_action:
        return []  # 최소 품질 필터 미달 - 노이즈로 취급, 매매 안 함

    net_alpha, stat_entry, note = expected_net_alpha(event["event_types"], current_regime)
    if net_alpha is None:
        return []  # 판단할 과거 데이터 자체가 없음 - 매매 안 함 (숫자 지어내지 않음)
    if net_alpha <= 0:
        return []  # 과거 실측상 이 조합은 거래비용 감안 시 기대값이 마이너스 - 매매 안 함

    buy_weight = min(max_buy_weight, (net_alpha / EVENT_ALPHA_TO_FULL_SIZE_PCT) * max_buy_weight)
    buy_weight = max(buy_weight, 0.0)

    target_ticker = event["ticker"]
    already_held_weight = current_weights.get(target_ticker, 0.0)

    # 이미 그만큼(또는 그 이상) 들고 있으면 추가 매수 불필요
    additional_needed = max(buy_weight - already_held_weight, 0.0)
    if additional_needed <= 0.005:  # 0.5%p 미만 차이는 무시 (불필요한 잦은 매매 방지)
        return []

    # [Stage 5 버그수정] 보유종목을 팔기 전에, 먼저 여유현금(available_cash_weight)부터
    # 쓴다. 기존에는 무조건 다른 종목을 팔아서 자금을 마련하려 했는데, 그 결과
    # "보유종목이 없거나 현금이 남아있어도" 이벤트 매수가 아예 안 나가는 문제가
    # 있었다 (실제 테스트로 발견). 현금으로 부족한 만큼만 그 다음 보유종목을 턴다.
    from_cash = min(additional_needed, max(available_cash_weight, 0.0))
    additional_needed -= from_cash

    orders = []
    if additional_needed <= 0.005:
        # 현금만으로 충분 - 다른 종목 매도 없이 바로 매수 주문 하나만 생성
        funded = from_cash
        orders.append({
            "ticker": target_ticker,
            "current_weight": round(already_held_weight, 4),
            "target_weight": round(already_held_weight + funded, 4),
            "delta": round(funded, 4),
            "action": "BUY",
            "source": "event_strategy",
            "reason": (
                f"이벤트 감지: {', '.join(event['event_types'])} (품질필터 통과, {event['quality_score']}점) "
                f"-> 실측 기대순알파 {net_alpha*100:.2f}% 기준 편입 {funded*100:.1f}%p ({note}, "
                f"여유현금으로 조달, 다른 종목 매도 불필요)"
            ),
        })
        return orders

    # 매도 후보: target_ticker 제외한 현재 보유종목을 factor_score 오름차순(약한 순) 정렬
    # [버그수정] ETF(KODEX200 등)는 제외한다. ETF 비중은 변동성 오버레이가 "리스크를
    # 줄이려고" 정한 방어 포지션인데, 팩터점수가 없어서(-999) 오히려 가장 먼저 매도
    # 후보가 되고 있었다 - 개별종목 이벤트를 사려고 방어용 ETF를 파는 것은 오버레이
    # 설계와 정반대로 리스크를 키우는 동작이다. ETF 조정은 주간 리밸런싱이 담당한다.
    from config import ETF_TICKERS
    holdings = [(t, w) for t, w in current_weights.items()
                if t != target_ticker and w > 0 and t not in ETF_TICKERS]
    holdings.sort(key=lambda tw: factor_scores.get(tw[0], -999))  # 점수 없으면 최하위 취급

    remaining_needed = additional_needed
    for ticker, weight in holdings:
        if remaining_needed <= 0:
            break
        trim = min(weight, remaining_needed)
        if trim < 0.005:
            continue
        orders.append({
            "ticker": ticker,
            "current_weight": round(weight, 4),
            "target_weight": round(weight - trim, 4),
            "delta": round(-trim, 4),
            "action": "SELL",
            "source": "event_strategy",
            "reason": (
                f"이벤트 매수자금 확보를 위한 축소 - 팩터 순위 최하위권 "
                f"(factor_score={factor_scores.get(ticker, 'N/A')}), "
                f"'{target_ticker}' 이벤트 편입에 자금 이동 (기대순알파 {net_alpha*100:.2f}%, {note})"
            ),
        })
        remaining_needed -= trim

    funded_from_holdings = additional_needed - remaining_needed
    funded = from_cash + funded_from_holdings
    if funded < 0.005:
        return []  # 팔 것도, 쓸 현금도 없어서 자금이 안 마련되면 이번엔 편입 보류

    orders.append({
        "ticker": target_ticker,
        "current_weight": round(already_held_weight, 4),
        "target_weight": round(already_held_weight + funded, 4),
        "delta": round(funded, 4),
        "action": "BUY",
        "source": "event_strategy",
        "reason": (
            f"이벤트 감지: {', '.join(event['event_types'])} (품질필터 통과, {event['quality_score']}점) "
            f"-> 실측 기대순알파 {net_alpha*100:.2f}% 기준 편입 {funded*100:.1f}%p ({note}, "
            f"현금 {from_cash*100:.1f}%p + 매도조달 {funded_from_holdings*100:.1f}%p로 마련)"
        ),
    })
    return orders
