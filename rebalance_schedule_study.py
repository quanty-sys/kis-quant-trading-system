"""
rebalance_schedule_study.py  -  [연구 전용] 리밸런싱 횟수/시점 연구 + 팩터 전략 백테스트

질문
  "오늘(9/30) 리밸런싱 했고 대회 끝(10/23)까지, 추가로 몇 번 / 언제 리밸런싱해야
   비용 빼고 가장 나은가?"

방법 (실전 로직을 그대로 재현해서 과거에 적용)
  - 점수: factors.py의 4개 팩터(모멘텀/단기반전/저변동성/업종모멘텀) -> 백분위 순위
          -> 그날 국면(regime.py)의 가중치로 합산.  (실전 compute_factor_score와 동일)
  - 비중: 상위 10종목, 점수 비례, 종목당 12% 상한 + 남는 비중 재분배 (실전 build_target_weights와 동일,
          단 이벤트 가점은 제외 - 실전도 지금 이벤트는 알림만이고, neutral에선 가점이 거의 0)
  - ETF:  1 - 25%/코스피20일변동성, 최대 40%, bull/neutral=KODEX200, bear/고변동성=인버스 (실전과 동일)
  - 매매: 목표와 1%p 미만 차이는 안 건드림, 목표 0%는 전량 매도 (실전과 동일)
  - 비용: 매수 0.05%, 매도 0.25% (세금 0.20% + 수수료/슬리피지) = 왕복 0.30% (research_engine과 동일)
  - look-ahead 방지: t일 종가까지의 데이터로 점수 계산 -> t+1일 종가에 매매.

연구 A (핵심) - "대회 남은 기간과 같은 길이"의 과거 구간 수천 개로 스케줄 비교
  과거의 모든 날짜를 "오늘"로 가정하고: 그날 막 리밸런싱한 상태에서 출발 ->
  L 거래일(기본 15일, 9/30~10/23 근사) 동안 아래 스케줄대로 리밸런싱 -> 코스피 대비 순초과수익.
  스케줄 (오늘 이후 몇 번째 거래일에 리밸런싱하는지):
      0회           : []
      1회@5일       : [5]
      1회@8일       : [8]
      1회@10일      : [10]
      2회@5·10일    : [5, 10]
      3회@4·8·12일  : [4, 8, 12]

  판정 규칙 (결과 보기 전에 고정):
    기본은 "적게 거래하는 쪽(0회)". 더 많이 거래하는 스케줄은 0회 대비 차이가
      ① 겹치지 않는 구간들(L일 간격)에서 부호검정 p < 0.05 로 유의하게 좋고
      ② 기간 앞/뒤 반기 모두 평균 차이 > 0
    일 때만 채택. 여러 개가 통과하면 그중 중앙값 차이가 가장 큰 것.
    (근거: 차이가 없으면 비용과 실행 위험이 적은 쪽이 낫다)

연구 B (참고) - 전체 기간 백테스트: 리밸런싱 간격 5/8/10/15/20 거래일
  연 수익률, 코스피 대비 초과, 1회당 회전율, 연간 비용.  = "우리 팩터 전략이 과거에 코스피를 이겼나"

한계 (정직하게)
  - 유니버스가 "지금 살아남은 186종목" -> 생존편향으로 절대 수익률은 과대평가됨.
    다만 스케줄끼리 "비교"는 같은 편향을 공유하므로 상대 비교는 상대적으로 공정.
  - 정수 주식수, 체결 실패, 장중 가격 차이는 반영 안 함. 현금 이자 0.
  - 국면 가중치/팩터 파라미터 자체는 검증 대상이 아니라 "지금 실전 설정 그대로" 고정.
  - in-sample: 과거 전체를 본 결과.
이 파일은 주문/계좌/캐시를 건드리지 않는다.
"""

import math
import numpy as np
import pandas as pd

from config import (MAX_POSITIONS, MAX_WEIGHT_PER_STOCK, MIN_DELTA,
                    VOL_TARGET_ANNUAL, VOL_LOOKBACK_DAYS, MAX_ETF_OVERLAY_WEIGHT,
                    ETF_OVERLAY_TICKER_BY_REGIME)
from research_engine import SELL_TAX_PCT, ASSUMED_COMMISSION_ROUNDTRIP_PCT, ASSUMED_SLIPPAGE_ROUNDTRIP_PCT

BUY_COST = (ASSUMED_COMMISSION_ROUNDTRIP_PCT + ASSUMED_SLIPPAGE_ROUNDTRIP_PCT) / 2           # 0.05%
SELL_COST = SELL_TAX_PCT + (ASSUMED_COMMISSION_ROUNDTRIP_PCT + ASSUMED_SLIPPAGE_ROUNDTRIP_PCT) / 2  # 0.25%

SCHEDULES = {
    "0회": [],
    "1회@5일": [5],
    "1회@8일": [8],
    "1회@10일": [10],
    "2회@5·10일": [5, 10],
    "3회@4·8·12일": [4, 8, 12],
}
FULL_INTERVALS = [5, 8, 10, 15, 20]
SIGN_ALPHA = 0.05


# ---------------------------------------------------------------------------
# 1) 매일의 목표비중 (실전 로직 재현)
# ---------------------------------------------------------------------------
def _water_fill(ranked):
    """portfolio.build_target_weights와 같은 방식: 점수비례 -> 12% 상한 -> 남는 비중 재분배."""
    total = sum(max(s, 0) for _, s in ranked)
    if total <= 0:
        return {}
    target = {t: min(max(s, 0) / total, MAX_WEIGHT_PER_STOCK) for t, s in ranked}
    for _ in range(len(target)):
        remainder = 1.0 - sum(target.values())
        if remainder <= 1e-6:
            break
        free = {t: w for t, w in target.items() if w < MAX_WEIGHT_PER_STOCK - 1e-9}
        if not free:
            break
        ws = sum(free.values()) or 1.0
        for t, w in free.items():
            target[t] = min(target[t] + remainder * (w / ws), MAX_WEIGHT_PER_STOCK)
    return target


def build_daily_targets(price_df, market_df, industry_map, etf_df):
    """
    반환: (dates, assets, T)  T[i] = i일 종가까지의 정보로 만든 목표비중 벡터 (합 <= 1, 나머지는 현금)
          + 가격행렬 P (dates x assets), KOSPI 종가, 국면 시리즈
    """
    from factors import (compute_momentum, compute_reversal, compute_low_vol,
                         compute_industry_momentum, percentile_rank)
    from regime import classify_regime, REGIME_STRATEGY_WEIGHTS

    kospi = market_df["^KS11"]["Close"].dropna()
    dates = kospi.index
    stocks = [t for t, d in price_df.items() if d is not None and not d.empty and "Close" in d.columns]
    etfs = [t for t in etf_df if etf_df[t] is not None and not etf_df[t].empty]
    assets = stocks + [e for e in etfs if e not in stocks]

    ranks = {
        "momentum": percentile_rank(compute_momentum(price_df)),
        "reversal": percentile_rank(compute_reversal(price_df)),
        "low_vol": percentile_rank(compute_low_vol(price_df)),
        "industry_momentum": percentile_rank(compute_industry_momentum(price_df, industry_map)),
    }
    ranks = {k: v.reindex(index=dates, columns=stocks) for k, v in ranks.items()}

    reg = classify_regime(market_df)
    regime = reg["regime"].reindex(dates).ffill().fillna("unknown") if not reg.empty \
        else pd.Series("unknown", index=dates)

    ret = kospi.pct_change()
    vol = ret.rolling(VOL_LOOKBACK_DAYS).std() * np.sqrt(252)

    P = pd.DataFrame({a: (price_df[a]["Close"] if a in price_df else etf_df[a]["Close"]) for a in assets})
    P = P[~P.index.duplicated()].reindex(dates)

    a_idx = {a: j for j, a in enumerate(assets)}
    T = np.full((len(dates), len(assets)), np.nan)
    for i, d in enumerate(dates):
        rg = regime.iloc[i]
        w = REGIME_STRATEGY_WEIGHTS.get(rg, REGIME_STRATEGY_WEIGHTS["unknown"])
        score = (ranks["momentum"].iloc[i] * w["momentum"] + ranks["reversal"].iloc[i] * w["reversal"]
                 + ranks["low_vol"].iloc[i] * w["low_vol"]
                 + ranks["industry_momentum"].iloc[i] * w["industry_momentum"]).dropna()
        # 그날 가격이 있는 종목만 (거래정지/상장 전 제외)
        score = score[[t for t in score.index if pd.notna(P.iat[i, a_idx[t]])]]
        if len(score) < MAX_POSITIONS:
            continue
        ranked = list(score.sort_values(ascending=False).head(MAX_POSITIONS).items())
        tgt = _water_fill(ranked)
        v = vol.iloc[i]
        ov = MAX_ETF_OVERLAY_WEIGHT / 2 if (pd.isna(v) or v <= 0) else \
            float(np.clip(1 - VOL_TARGET_ANNUAL / v, 0.0, MAX_ETF_OVERLAY_WEIGHT))
        etf_t = ETF_OVERLAY_TICKER_BY_REGIME.get(rg, ETF_OVERLAY_TICKER_BY_REGIME["unknown"])
        row = np.zeros(len(assets))
        for t, wt in tgt.items():
            row[a_idx[t]] = wt * (1 - ov)
        if ov > 0 and etf_t in a_idx and pd.notna(P.iat[i, a_idx[etf_t]]):
            row[a_idx[etf_t]] += ov
        T[i] = row
    return dates, assets, T, P, kospi, regime


# ---------------------------------------------------------------------------
# 2) 시뮬레이터
# ---------------------------------------------------------------------------
def _trade(w_cur, w_tgt):
    """실전 규칙: |차이|<MIN_DELTA는 유지, 단 목표 0 & 보유>0은 전량매도. 반환 (새 비중, 비용, 회전율)."""
    new = w_cur.copy()
    diff = w_tgt - w_cur
    full_liq = (w_tgt <= 0) & (w_cur > 0)
    act = (np.abs(diff) >= MIN_DELTA) | full_liq
    new[act] = w_tgt[act]
    # 실전처럼 현금 한도를 넘는 매수는 불가 (1%p 유지 규칙 때문에 합계가 100%를 넘을 수 있음)
    # -> 매수분만 비례 축소해서 합계 100%로 맞춘다 (실전의 "현금한도로 축소"와 같은 효과)
    if new.sum() > 1.0 + 1e-12:
        buy_part = np.clip(new - w_cur, 0, None)
        excess = new.sum() - 1.0
        if buy_part.sum() > 0:
            new = new - buy_part * min(1.0, excess / buy_part.sum())
    buys = np.clip(new - w_cur, 0, None).sum()
    sells = np.clip(w_cur - new, 0, None).sum()
    cost = buys * BUY_COST + sells * SELL_COST
    return new, cost, sells  # 회전율 = 매도(편도) 비중


def simulate(R, T, start, n_days, rebal_offsets):
    """
    R: 일별 수익률 행렬 (dates x assets, NaN=0),  T: 목표비중 행렬
    start일 종가에 T[start-1] (전날 신호)로 막 리밸런싱된 상태에서 출발.
    rebal_offsets: start 이후 k번째 거래일 종가에 T[start+k-1]로 리밸런싱.
    반환: (총수익률(비용 차감), 총비용, 총회전율)  - 현금은 수익 0.
    """
    w = np.nan_to_num(T[start - 1]).copy()
    value, total_cost, total_turn = 1.0, 0.0, 0.0
    offs = set(rebal_offsets)
    for k in range(1, n_days + 1):
        r = R[start + k]
        port_r = float((w * r).sum())
        value *= (1 + port_r)
        # 비중 드리프트
        grown = w * (1 + r)
        w = grown / (1 + port_r) if (1 + port_r) != 0 else grown
        if k in offs:
            tgt = T[start + k - 1]
            if not np.isnan(tgt).any():
                w, cost, turn = _trade(w, tgt)
                value *= (1 - cost)
                total_cost += cost
                total_turn += turn
    return value - 1, total_cost, total_turn


def _sign_p(succ, n):
    if n == 0:
        return np.nan
    try:
        from scipy.stats import binomtest
        return float(binomtest(succ, n, 0.5, alternative="greater").pvalue)
    except Exception:
        z = (succ - 0.5 * n - 0.5) / math.sqrt(0.25 * n)
        return 0.5 * math.erfc(z / math.sqrt(2))


# ---------------------------------------------------------------------------
# 3) 연구 A: 대회 길이 구간 비교
# ---------------------------------------------------------------------------
def study_windows(dates, T, P, kospi, regime, window=15):
    R = P.pct_change().fillna(0.0).to_numpy()
    R = np.where(np.isfinite(R), R, 0.0)
    kr = kospi.reindex(dates).pct_change().fillna(0.0).to_numpy()
    valid = [i for i in range(1, len(dates) - window - 1)
             if not np.isnan(T[i - 1]).any() and not np.isnan(T[i - 1 + window]).any()]
    rows = []
    for s in valid:
        k_ret = float(np.prod(1 + kr[s + 1: s + window + 1]) - 1)
        row = {"start": dates[s], "regime": regime.iloc[s], "kospi_%": k_ret * 100}
        for name, offs in SCHEDULES.items():
            ret, cost, turn = simulate(R, T, s, window, offs)
            row[f"{name}|excess_%"] = (ret - k_ret) * 100
            row[f"{name}|cost_%"] = cost * 100
            row[f"{name}|turn_%"] = turn * 100
        rows.append(row)
    W = pd.DataFrame(rows)
    if W.empty:
        return W, pd.DataFrame(), None

    split = W["start"].iloc[0] + (W["start"].iloc[-1] - W["start"].iloc[0]) / 2
    non_ov = W.iloc[::window]           # 겹치지 않는 구간 (유의성 검정용)
    base = "0회"
    out = []
    for name in SCHEDULES:
        ex = W[f"{name}|excess_%"]
        d = ex - W[f"{base}|excess_%"]
        d_no = non_ov[f"{name}|excess_%"] - non_ov[f"{base}|excess_%"]
        d1 = d[W["start"] < split]
        d2 = d[W["start"] >= split]
        p = _sign_p(int((d_no > 0).sum()), int((d_no != 0).sum())) if name != base else np.nan
        passed = (name != base) and pd.notna(p) and p < SIGN_ALPHA and d1.mean() > 0 and d2.mean() > 0
        out.append({
            "스케줄": name, "추가 리밸런싱 수": len(SCHEDULES[name]),
            "초과수익 평균_%": round(ex.mean(), 3), "초과수익 중앙값_%": round(ex.median(), 3),
            "코스피 이긴 비율_%": round((ex > 0).mean() * 100, 1),
            "비용 평균_%": round(W[f"{name}|cost_%"].mean(), 3),
            "0회 대비 평균차_%p": round(d.mean(), 3) if name != base else 0.0,
            "0회 대비 중앙차_%p": round(d.median(), 3) if name != base else 0.0,
            "0회보다 나은 비율_%": round((d > 0).mean() * 100, 1) if name != base else np.nan,
            "앞반기 평균차": round(d1.mean(), 3) if name != base else np.nan,
            "뒤반기 평균차": round(d2.mean(), 3) if name != base else np.nan,
            "부호검정 p(비중첩)": round(p, 4) if pd.notna(p) else np.nan,
            "채택조건 통과": "PASS" if passed else "-",
        })
    summary = pd.DataFrame(out)
    cands = summary[summary["채택조건 통과"] == "PASS"]
    choice = base if cands.empty else cands.sort_values("0회 대비 중앙차_%p", ascending=False).iloc[0]["스케줄"]
    return W, summary, choice


def study_windows_by_regime(W):
    rows = []
    for rg, g in W.groupby("regime"):
        r = {"국면": rg, "구간 수": len(g)}
        for name in SCHEDULES:
            r[name] = round(g[f"{name}|excess_%"].median(), 3)
        rows.append(r)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4) 연구 B: 전체 기간 백테스트
# ---------------------------------------------------------------------------
def study_full_period(dates, T, P, kospi):
    R = P.pct_change().fillna(0.0).to_numpy()
    R = np.where(np.isfinite(R), R, 0.0)
    first = next(i for i in range(1, len(dates)) if not np.isnan(T[i - 1]).any())
    n = len(dates) - first - 1
    k = kospi.reindex(dates).iloc[first:].to_numpy()
    k_total = k[-1] / k[0] - 1
    years = n / 252
    rows = []
    for H in FULL_INTERVALS:
        offs = list(range(H, n + 1, H))
        ret, cost, turn = simulate(R, T, first, n, offs)
        cagr = (1 + ret) ** (1 / years) - 1
        k_cagr = (1 + k_total) ** (1 / years) - 1
        n_reb = len(offs)
        rows.append({"간격(거래일)": H, "리밸런싱 횟수": n_reb,
                     "연수익률_%": round(cagr * 100, 2), "코스피 연수익률_%": round(k_cagr * 100, 2),
                     "연 초과_%p": round((cagr - k_cagr) * 100, 2),
                     "1회당 회전율(편도)_%": round(turn / max(n_reb, 1) * 100, 1),
                     "연간 비용_%": round(cost / years * 100, 2)})
    info = f"{dates[first].date()} ~ {dates[-1].date()} ({years:.1f}년)"
    return pd.DataFrame(rows), info


# ---------------------------------------------------------------------------
# 5) 실행 진입점
# ---------------------------------------------------------------------------
def _print(title, df):
    print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110)
    with pd.option_context("display.width", 260, "display.max_columns", 40):
        print(df.to_string(index=False) if df is not None and not df.empty else "  (없음)")


def run(price_df=None, market_df=None, tickers=None, industry_map=None, etf_df=None, window=15):
    from config import MARKET_TICKERS, ETF_TICKERS
    if tickers is None or industry_map is None:
        import universe as universe_module
        tickers, industry_map = universe_module.get_universe()
    if price_df is None or market_df is None or etf_df is None:
        from data_layer import download_universe
        if price_df is None:
            print(f"[INFO] {len(tickers)}종목 히스토리 다운로드 중 (몇 분)...")
            price_df = download_universe(tickers)
        if market_df is None:
            market_df = download_universe(MARKET_TICKERS)
        if etf_df is None:
            etf_df = download_universe(ETF_TICKERS)

    print("[INFO] 매일의 목표비중 계산 중 (실전 로직 재현)...")
    dates, assets, T, P, kospi, regime = build_daily_targets(price_df, market_df, industry_map, etf_df)

    print("#" * 110)
    print(f"[리밸런싱 스케줄 연구]  구간 길이 {window}거래일 (9/30 리밸런싱 직후 ~ 10/23 근사)")
    print(f"  비용: 매수 {BUY_COST*100:.2f}% / 매도 {SELL_COST*100:.2f}% | 신호 t일 종가 -> 매매 t+1일 종가")
    print("  판정: 기본 0회. 더 자주 하는 스케줄은 0회 대비 (비중첩 부호검정 p<0.05) AND (앞·뒤 반기 모두 평균차>0)일 때만 채택")
    print("#" * 110)

    W, summary, choice = study_windows(dates, T, P, kospi, regime, window)
    if W.empty:
        print("구간 데이터 부족")
        return {}
    print(f"\n  비교 구간: {len(W):,}개 ({W['start'].iloc[0].date()} ~ {W['start'].iloc[-1].date()} 시작), "
          f"겹치지 않는 구간 {len(W.iloc[::window])}개")
    _print("[표A] 스케줄별 성과 (코스피 대비 순초과수익, 비용 차감)", summary)
    _print("[표A-2] 국면별 초과수익 중앙값(%) - 시작일 국면 기준 (참고)", study_windows_by_regime(W))

    full, info = study_full_period(dates, T, P, kospi)
    _print(f"[표B] 전체 기간 백테스트 {info} - 우리 팩터 전략 vs 코스피 (생존편향 있음, 참고)", full)

    print("\n" + "=" * 110)
    print(f"[결론 - 미리 정한 규칙 적용] 추천 스케줄: {choice}")
    if choice == "0회":
        print("  -> 더 자주 리밸런싱한 스케줄 중 '유의하게·일관되게' 나은 게 없음 -> 비용·실행위험이 적은 0회")
    print("  [주의] 생존편향·in-sample·정수주식수/체결 미반영. 채택은 사용자 결정.")
    return {"windows": W, "summary": summary, "choice": choice, "full_period": full}
