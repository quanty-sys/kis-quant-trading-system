"""
event_diagnostics.py
=====================
이벤트 매수 전략이 "왜 사는지 / 왜 안 사는지"를 실제 데이터로 한 단계씩 보여주는 진단 도구.
주문은 절대 내지 않는다 (계산만). 장이 닫혀 있어도 실행 가능.

사용법 (콜랩):
    import event_diagnostics as ed
    ed.run_full_diagnosis(client, uni, imap)

출력:
    [1] 캐시 상태 - event_regime_stats.json이 있는지, 조합 몇 개인지
    [2] 관문 통과표 - 모든 (이벤트조합 x 국면)이 매수 관문을 통과하는지
    [3] 오늘 실제 이벤트 - 각 이벤트가 어느 관문에서 걸렸는지
    [4] 가상 매수 시뮬레이션 - "통과하는 이벤트가 떴다면" 실제 계좌에서 무엇을 얼마나 팔고 살지
"""

import os
import json

import pandas as pd


def _gate_check(net_alpha, reliable=True):
    """compute_event_driven_reallocation과 똑같은 규칙으로 관문 판정 (신규 편입 기준)."""
    from config import EVENT_TRIM_MAX_PCT, EVENT_ALPHA_TO_FULL_SIZE_PCT
    if not reliable:
        return 0.0, "탈락: 표본부족(신뢰기준 미달)"
    if net_alpha is None:
        return 0.0, "탈락: 과거 데이터 없음"
    if net_alpha <= 0:
        return 0.0, "탈락: 기대순알파 <= 0"
    buy_weight = min(EVENT_TRIM_MAX_PCT, net_alpha / EVENT_ALPHA_TO_FULL_SIZE_PCT * EVENT_TRIM_MAX_PCT)
    if buy_weight <= 0.005:
        return buy_weight, "탈락: 편입비중 0.5%p 이하(너무 작음)"
    return buy_weight, "통과"


def section1_cache_status():
    from config import EVENT_STATS_CACHE_PATH
    print("=" * 70)
    print("[1] 이벤트 통계 캐시 상태")
    print("=" * 70)
    if not os.path.exists(EVENT_STATS_CACHE_PATH):
        print("  !! event_regime_stats.json 없음 -> 모든 이벤트 매수가 '데이터 없음'으로 막힘")
        print("  -> research_engine.run_event_research(tickers=uni, industry_map=imap) 먼저 실행")
        return None
    payload = json.load(open(EVENT_STATS_CACHE_PATH, encoding="utf-8"))
    entries = payload["entries"]
    n_combo = sum(1 for e in entries if "+" in e["event_type"])
    print(f"  생성시각: {payload.get('generated_at')}")
    print(f"  전체 {len(entries)}개 항목 (복합조합 항목 {n_combo}개)")
    if n_combo == 0:
        print("  !! 복합조합이 0개 -> 예전 버전 캐시. 리서치를 다시 돌려야 복합이벤트 판단 가능")
    return payload


def section2_gate_table(payload, current_regime):
    from config import EVENT_TRIM_MAX_PCT, EVENT_ALPHA_TO_FULL_SIZE_PCT, MIN_RELIABLE_SAMPLE
    print()
    print("=" * 70)
    print(f"[2] 관문 통과표 (현재 국면: {current_regime})")
    print("=" * 70)
    min_alpha = 0.005 / EVENT_TRIM_MAX_PCT * EVENT_ALPHA_TO_FULL_SIZE_PCT
    cost = payload.get("round_trip_cost_pct", 0.003)
    print(f"  관문1: 기대순알파(median 5일 초과수익 - 거래비용 {cost*100:.2f}%) > 0")
    print(f"  관문2: 편입비중 > 0.5%p  <=>  기대순알파 > {min_alpha*100:.3f}%")
    print(f"  => 실질 통과선: median 5일 초과수익 > {(cost+min_alpha)*100:.3f}%")
    print(f"  (표본 {MIN_RELIABLE_SAMPLE}건 미만인 국면은 overall 통계로 대체됨)\n")

    rows = []
    for e in payload["entries"]:
        if e["regime"] not in (current_regime, "overall"):
            continue
        net = e.get("net_of_cost_5d")
        bw, verdict = _gate_check(net, e.get("reliable", False))
        rows.append({
            "조합": e["event_type"], "국면": e["regime"], "표본": e["count"],
            "신뢰": "O" if e["reliable"] else "X",
            "median5d": f"{e['median_excess_5d']*100:+.2f}%" if e.get("median_excess_5d") is not None else "-",
            "승률5d": f"{e['win_rate_5d']*100:.0f}%" if e.get("win_rate_5d") is not None else "-",
            "기대순알파": f"{net*100:+.2f}%" if net is not None else "-",
            "편입비중": f"{bw*100:.2f}%",
            "판정": verdict,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print("  (해당 국면 항목 없음)")
        return df
    df = df.sort_values(["국면", "조합"])
    with pd.option_context("display.max_rows", 200, "display.width", 200):
        print(df.to_string(index=False))
    n_pass = (df["판정"] == "통과").sum()
    print(f"\n  => 통과 {n_pass}개 / 전체 {len(df)}개")
    return df


def section2b_all_regimes_summary(payload):
    """국면별로 '통과하는 조합이 있는가'만 요약. 현재 국면이 바뀌면 이벤트 엔진이 켜지는지 확인용."""
    print()
    print("=" * 70)
    print("[2b] 모든 국면 요약 - 국면별로 매수 관문을 통과하는 조합")
    print("=" * 70)
    by_regime = {}
    for e in payload["entries"]:
        bw, verdict = _gate_check(e.get("net_of_cost_5d"), e.get("reliable", False))
        by_regime.setdefault(e["regime"], []).append((e, bw, verdict))
    for regime in ["bull", "neutral", "bear", "high_volatility", "overall"]:
        rows = by_regime.get(regime, [])
        passed = [(e, bw) for e, bw, v in rows if v == "통과"]
        reliable_rows = [e for e, _, _ in rows if e.get("reliable")]
        best = max(reliable_rows, key=lambda e: e.get("median_excess_5d") or -9, default=None)
        best_txt = (f"신뢰표본 중 최고 median: {best['event_type']} {best['median_excess_5d']*100:+.2f}% "
                    f"(승률 {best['win_rate_5d']*100:.0f}%, {best['count']}건)") if best else "신뢰표본 없음"
        print(f"  {regime:16s} 통과 {len(passed)}개 / {len(rows)}개  |  {best_txt}")
        for e, bw in passed:
            print(f"      -> 통과: {e['event_type']}  median {e['median_excess_5d']*100:+.2f}%, "
                  f"승률 {e['win_rate_5d']*100:.0f}%, {e['count']}건, 편입비중 {bw*100:.2f}%")


def section3_today_events(client, tickers, current_regime):
    from data_layer import download_universe_recent
    from config import MARKET_TICKERS
    from events import scan_all_events
    from portfolio import expected_net_alpha
    print()
    print("=" * 70)
    print("[3] 오늘(최근 일봉) 실제 감지된 이벤트의 관문 판정")
    print("=" * 70)
    market_df = download_universe_recent(MARKET_TICKERS)
    kospi_df = market_df.get("^KS11", pd.DataFrame())
    price_df = download_universe_recent(tickers)
    events = scan_all_events(price_df, kospi_df)
    if not events:
        print("  감지된 이벤트 없음")
        return events
    rows = []
    for ev in events:
        net, entry, note = expected_net_alpha(ev["event_types"], current_regime)
        bw, verdict = _gate_check(net)
        if net is None and note and "표본부족" in note:
            verdict = "탈락: 표본부족(신뢰기준 미달)"
        if ev["quality_score"] < 40:
            verdict = "탈락: 품질점수 40 미만(노이즈)"
        rows.append({
            "종목": f"{tickers.get(ev['ticker'], ev['ticker'])}({ev['ticker']})",
            "조합": "+".join(sorted(ev["event_types"])),
            "품질": ev["quality_score"],
            "기대순알파": f"{net*100:+.2f}%" if net is not None else "없음",
            "근거": note or "-",
            "판정": verdict,
        })
    df = pd.DataFrame(rows)
    with pd.option_context("display.max_rows", 200, "display.width", 250, "display.max_colwidth", 60):
        print(df.to_string(index=False))
    return events


def section4_hypothetical(client, tickers, imap, current_regime, hypothetical_alpha=0.01):
    """
    실제 계좌 보유현황 + 실제 팩터점수로, "기대순알파 +1%짜리 이벤트가 떴다면"
    무엇을 얼마나 팔고 무엇을 사는지 보여준다. (주문 없음 - 매매 로직 검증용)
    """
    import main
    import portfolio
    print()
    print("=" * 70)
    print(f"[4] 가상 매수 시뮬레이션 (기대순알파 {hypothetical_alpha*100:+.1f}%짜리 이벤트가 떴다고 가정)")
    print("=" * 70)
    account = main.get_account_state(client, universe=tickers)
    if account.get("query_failed"):
        print("  계좌 조회 실패 - 시뮬레이션 생략")
        return
    weights = {h["ticker"]: h["weight"] for h in account["holdings"]}
    total = account["total_asset"] or 1
    cash_w = account["cash_available"] / total
    print(f"  현재 현금비중: {cash_w*100:.2f}%  / 보유 {len(weights)}종목")

    print("  팩터점수 계산 중...")
    scores = main.compute_latest_factor_scores(tickers, imap)
    held_scores = sorted(((t, scores.get(t)) for t in weights), key=lambda x: (x[1] is None, x[1] or 0))
    print("  보유종목 팩터점수 (낮은 순 = 먼저 매도 후보, ETF는 제외됨):")
    for t, sc in held_scores:
        tag = " [ETF-매도제외]" if t in __import__("config").ETF_TICKERS else ""
        print(f"    {t:12s} 비중 {weights[t]*100:5.1f}%  점수 {sc if sc is not None else '없음'}{tag}")

    # 보유하지 않은 종목 중 하나를 가상 이벤트 대상으로
    target = next((t for t in tickers if t not in weights), None)
    fake_event = {"ticker": target, "event_types": ["__hypothetical__"], "quality_score": 100}

    original = portfolio.expected_net_alpha
    portfolio.expected_net_alpha = lambda types, regime: (hypothetical_alpha, None, "가상값")
    try:
        orders = portfolio.compute_event_driven_reallocation(
            fake_event, weights, scores, current_regime=current_regime,
            available_cash_weight=cash_w)
    finally:
        portfolio.expected_net_alpha = original

    print(f"\n  가상 이벤트 대상: {target}")
    if not orders:
        print("  -> 주문 없음")
        return
    for o in orders:
        print(f"  -> {o['action']:4s} {o['ticker']:12s} {o['delta']*100:+.2f}%p  "
              f"(약 {abs(o['delta'])*total:,.0f}원)")
    buy = sum(o["delta"] for o in orders if o["action"] == "BUY")
    sell = -sum(o["delta"] for o in orders if o["action"] == "SELL")
    print(f"\n  매수 {buy*100:.2f}%p = 현금 {max(buy-sell,0)*100:.2f}%p + 매도 {sell*100:.2f}%p")


def run_full_diagnosis(client, tickers, industry_map):
    from data_layer import download_universe_recent
    from config import MARKET_TICKERS
    from regime import classify_regime, latest_regime
    market_df = download_universe_recent(MARKET_TICKERS)
    current_regime = latest_regime(classify_regime(market_df))

    payload = section1_cache_status()
    if payload is None:
        return
    section2_gate_table(payload, current_regime)
    section2b_all_regimes_summary(payload)
    section3_today_events(client, tickers, current_regime)
    section4_hypothetical(client, tickers, industry_map, current_regime)
    print("\n[진단 완료] 위 전체 출력을 그대로 복사해서 보내주세요.")


# ======================================================================
# 이벤트 매수 발생빈도 측정 (주문 없음, 과거 10년 이벤트 기록 재생)
# ======================================================================
def event_frequency_report(outcome_df: pd.DataFrame):
    """
    research_engine.run_event_research()가 만든 outcome_df(과거 모든 이벤트 기록)에
    실전 코드와 똑같은 매수 관문을 적용해서 "이 규칙이면 한 달에 몇 번 매수가 나오는지"를 잰다.

    관문 (실전 compute_event_driven_reallocation과 동일 순서):
      1) 품질점수 >= EVENT_MIN_SCORE_FOR_ANY_ACTION(40)
      2) 과거통계 신뢰가능 (portfolio.expected_net_alpha가 None이 아님 - 표본부족이면 탈락)
      3) 기대순알파 > 0
      4) 편입비중 > 0.5%p  (실제 매수 발생)
      5) 하루 누적 편입한도(EVENT_TOTAL_EXPOSURE_CAP 30%) 반영 - 넘치는 건은 건너뜀(실전과 동일)

    중복 처리: 실전은 (종목, 조합, 날짜)가 같으면 하루에 한 번만 처리(seen_events).
    outcome_df도 (종목, 날짜)당 1행이므로 같은 기준이다.

    주의(정직하게): 판단에 쓰는 통계(event_regime_stats.json)가 이 기간 전체로 만든 것이라
    "과거 시점엔 몰랐던 정보"가 섞여 있다(in-sample). 그래서 이 결과는 수익률 백테스트가 아니라
    "지금 규칙이 얼마나 자주 발동하는지"의 빈도 추정으로만 봐야 한다.
    또 이미 보유 중인 종목은 추가매수가 안 되는 조건, 장중 미완성 일봉 차이는 반영하지 못한다.
    """
    from config import (EVENT_MIN_SCORE_FOR_ANY_ACTION, EVENT_TRIM_MAX_PCT,
                        EVENT_ALPHA_TO_FULL_SIZE_PCT, EVENT_TOTAL_EXPOSURE_CAP)
    from portfolio import expected_net_alpha, load_event_stats

    print("=" * 70)
    print("[F] 이벤트 매수 발생빈도 측정 (과거 전체 이벤트에 현재 규칙 적용, 주문 없음)")
    print("=" * 70)
    if load_event_stats() is None:
        print("  event_regime_stats.json 없음 - 리서치를 먼저 실행하세요")
        return None
    if outcome_df is None or outcome_df.empty:
        print("  outcome_df 비어있음")
        return None

    df = outcome_df[["ticker", "event_date", "event_types", "regime", "quality_score"]].copy()
    df["event_date"] = pd.to_datetime(df["event_date"])
    df = df.sort_values(["event_date", "ticker"]).reset_index(drop=True)

    # 조합x국면별 판단은 반복되므로 한 번만 계산
    memo = {}
    def judge(combo, regime):
        k = (combo, regime)
        if k not in memo:
            net, _, _ = expected_net_alpha(combo.split("+"), regime)
            memo[k] = net
        return memo[k]

    df["net_alpha"] = [judge(c, r) for c, r in zip(df["event_types"], df["regime"])]
    df["g1_quality"] = df["quality_score"] >= EVENT_MIN_SCORE_FOR_ANY_ACTION
    df["g2_reliable"] = df["g1_quality"] & df["net_alpha"].notna()
    df["g3_positive"] = df["g2_reliable"] & (df["net_alpha"].fillna(-1) > 0)
    df["buy_weight"] = (df["net_alpha"].fillna(0).clip(lower=0)
                        / EVENT_ALPHA_TO_FULL_SIZE_PCT * EVENT_TRIM_MAX_PCT).clip(upper=EVENT_TRIM_MAX_PCT)
    df["g4_buy"] = df["g3_positive"] & (df["buy_weight"] > 0.005)
    df["g4_max"] = df["g4_buy"] & (df["buy_weight"] >= EVENT_TRIM_MAX_PCT - 1e-9)

    # 하루 누적한도 30%: 실전처럼 순서대로 처리하다 남은 한도를 넘는 건은 건너뜀
    df["g5_after_cap"] = False
    for d, idx in df[df["g4_buy"]].groupby("event_date").groups.items():
        used = 0.0
        for i in idx:
            w = df.at[i, "buy_weight"]
            if used + w <= EVENT_TOTAL_EXPOSURE_CAP + 1e-9:
                df.at[i, "g5_after_cap"] = True
                used += w

    # 월 단위 집계 (이벤트가 하나도 없던 달도 0으로 포함)
    df["month"] = df["event_date"].dt.to_period("M")
    all_months = pd.period_range(df["month"].min(), df["month"].max(), freq="M")
    n_months = len(all_months)
    print(f"  기간: {df['event_date'].min().date()} ~ {df['event_date'].max().date()} ({n_months}개월)")
    print(f"  전체 이벤트 {len(df):,}건 (종목x날짜당 1건 - 실전 중복처리 기준과 동일)\n")

    stages = [
        ("전체 이벤트", None),
        ("① 품질점수 >= 40", "g1_quality"),
        ("② 과거통계 신뢰가능", "g2_reliable"),
        ("③ 기대순알파 > 0", "g3_positive"),
        ("④ 실제 매수 (편입 > 0.5%p)", "g4_buy"),
        ("   └ 그중 최대비중(8%)급", "g4_max"),
        ("⑤ 하루한도 30% 반영 후 매수", "g5_after_cap"),
    ]
    rows = []
    for label, col in stages:
        sub = df if col is None else df[df[col]]
        per_month = sub.groupby("month").size().reindex(all_months, fill_value=0)
        rows.append({
            "단계": label, "총건수": len(sub),
            "월평균": round(per_month.mean(), 2),
            "월중앙값": per_month.median(),
            "최대(월)": per_month.max(),
            "1건이상인 달": f"{(per_month > 0).mean()*100:.0f}%",
        })
    with pd.option_context("display.width", 200):
        print(pd.DataFrame(rows).to_string(index=False))

    # 국면별: 그 국면에 있던 기간 기준 월평균
    print("\n  [국면별] (그 국면이었던 기간 1개월당 매수 건수)")
    days_by_regime = df.groupby("regime")["event_date"].nunique()
    reg_rows = []
    for regime, days in days_by_regime.items():
        sub = df[df["regime"] == regime]
        months_in = days / 21  # 이벤트가 있던 거래일 수로 근사 (186종목이라 거의 매일 이벤트 있음)
        buys = int(sub["g5_after_cap"].sum())
        reg_rows.append({
            "국면": regime, "해당기간(개월,근사)": round(months_in, 1),
            "이벤트": len(sub), "매수": buys,
            "국면1개월당 매수": round(buys / months_in, 2) if months_in else 0,
        })
    print(pd.DataFrame(reg_rows).sort_values("국면").to_string(index=False))

    # 어떤 조합이 매수로 이어지는지
    bought = df[df["g5_after_cap"]]
    print("\n  [매수로 이어지는 조합 x 국면] (상위 15)")
    if bought.empty:
        print("  (없음 - 현재 규칙으로는 과거 전체 기간에 매수가 한 번도 발생하지 않음)")
    else:
        top = (bought.groupby(["event_types", "regime"])
               .agg(건수=("ticker", "size"), 평균편입비중=("buy_weight", "mean"), 기대순알파=("net_alpha", "mean"))
               .sort_values("건수", ascending=False).head(15))
        top["평균편입비중"] = (top["평균편입비중"] * 100).round(2).astype(str) + "%"
        top["기대순알파"] = (top["기대순알파"] * 100).round(2).astype(str) + "%"
        print(top.to_string())

    print("\n  ※ 이 수치는 '현재 규칙의 발동 빈도' 추정이지 수익률 백테스트가 아님 (판단 통계가 같은 기간으로 만들어짐)")
    return df
