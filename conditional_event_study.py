"""
conditional_event_study.py  -  [연구 전용] 조건부 이벤트 분석 (실전 코드와 완전히 분리)

질문 3단계:
  1) 이벤트가 충분히 발생하나?
  2) 그중 "실제로 반응이 유지된" 이벤트가 충분히 있나?
  3) 그걸 확인한 뒤에 사도, 거래비용 빼고 의미 있는 수익이 남나?  (5D / 10D / 20D 중 어디서?)

기존 방식 vs 이번 방식
  - 기존(k=0): 이벤트 당일 종가 매수 -> H일 뒤 성과
  - 이번(k=1,3): 이벤트 후 k일 동안 시장 대비 초과수익이 유지됐는지 확인
                 -> 통과한 것만 "확인이 끝난 날(t+k) 종가"에 매수 -> 그로부터 H일 보유

[look-ahead 방지]
  "반등이 유지된 이벤트만 골라 이벤트일부터 5일 수익"을 재면 확인 구간(이미 오른 부분)이
  수익에 섞여 무조건 좋아 보인다(착시). 그래서 진입을 t+k로 옮기고 t+k -> t+k+H 구간만 잰다.

확인 조건 (하나로 미리 고정):
  confirm_k = (주가수익률[t->t+k] - KOSPI수익률[t->t+k]) > 0   ("시장 대비 반응 유지")

[중요 - 가짜 신호 방지 장치 3개]  (순수 랜덤 데이터로 테스트했을 때 이것 없이는 PASS가 나왔음)
  (a) 겹침 제거: 같은 종목에서 보유기간(k+H일)이 겹치는 이벤트는 첫 건만 인정.
      실전에서도 보유 중엔 또 못 사므로 이게 "실제로 가능한 거래 수"다.
      연속일 이벤트가 같은 상승을 여러 번 세는 문제를 막는다.
  (b) 플라시보(아무 날이나 산 경우) 대비: 유니버스가 "지금 살아남은 186종목"이라
      과거 아무 날에 사도 시장보다 잘 나왔을 수 있다(생존편향). 그래서 같은 국면·같은 보유기간에
      "아무 날이나 샀을 때" 초과수익 중앙값을 기준선으로 두고, 이벤트가 그보다 나아야 한다.
  (c) 부호검정: 비용+기준선을 넘긴 거래 비율이 우연(50%)보다 유의하게 높은지 (p < 0.05).
      칸을 수백 개 검사하므로 우연히 PASS 나는 칸이 약 5% 생긴다 -> 검사 칸 수와 함께 표시.

판정 PASS (미리 고정, 결과 보고 바꾸지 않음) = 겹침제거 표본 기준으로
  ① 표본 >= 30
  ② 중앙값 - 비용(0.30%) > 0
  ③ 중앙값 > 플라시보 중앙값 (아무 날이나 산 것보다 나음)
  ④ 기간 앞/뒤 반기 모두 ②를 만족
  ⑤ 부호검정 p < 0.05

이 파일은 주문/계좌/캐시(event_regime_stats.json)를 전혀 건드리지 않는다.
결과는 conditional_event_study.csv 로만 저장된다.

한계:
  - 일봉 기준. 장중 1~2시간 반응 확인은 검증 불가.
  - 진입을 t+k 종가로 가정.
  - in-sample(과거 전체를 보고 판단). 앞/뒤 반기 체크는 일부 보완일 뿐.
"""

import math
import numpy as np
import pandas as pd

from config import MIN_RELIABLE_SAMPLE, EVENT_MIN_SCORE_FOR_ANY_ACTION
from research_engine import ROUND_TRIP_COST_PCT

CONFIRM_DAYS = [0, 1, 3]      # 0 = 기존 방식(바로 매수, 비교 기준)
HOLD_DAYS = [5, 10, 20]
COST = ROUND_TRIP_COST_PCT    # 0.30% 왕복 (세금 공식 + 수수료/슬리피지 가정)
SIGN_TEST_ALPHA = 0.05


# ---------------------------------------------------------------------------
# 1) 이벤트별 조건부 수익 계산
# ---------------------------------------------------------------------------
def _kospi(market_df):
    k = market_df.get("^KS11", pd.DataFrame())
    if k.empty or "Close" not in k.columns:
        raise ValueError("market_df에 ^KS11 종가가 없음")
    return k["Close"]


def compute_conditional_returns(outcome_df: pd.DataFrame, price_df: dict, market_df: dict) -> pd.DataFrame:
    """
    각 이벤트(종목, 날짜) x k(확인일수) x H(보유일수):
      - confirm_k{k}   : t->t+k 시장대비 초과수익 > 0 (k=0이면 항상 1)
      - xret_k{k}_h{H} : t+k 종가 매수 -> t+k+H 종가 매도, 시장대비 초과수익
      - t_pos          : 그 종목 가격데이터 안에서의 거래일 위치 (겹침 제거용)
    """
    kospi_close = _kospi(market_df)
    out = outcome_df.copy()
    out["event_date"] = pd.to_datetime(out["event_date"])

    cols = {"t_pos": np.full(len(out), np.nan)}
    for k in CONFIRM_DAYS:
        cols[f"confirm_k{k}"] = np.full(len(out), np.nan)
        for H in HOLD_DAYS:
            cols[f"xret_k{k}_h{H}"] = np.full(len(out), np.nan)

    for ticker, g_idx in out.groupby("ticker").indices.items():
        df = price_df.get(ticker)
        if df is None or df.empty or "Close" not in df.columns:
            continue
        s = df["Close"].to_numpy(dtype=float)
        m = kospi_close.reindex(df.index).ffill().to_numpy(dtype=float)
        loc = df.index.get_indexer(out["event_date"].iloc[g_idx])
        for row_i, t in zip(g_idx, loc):
            if t < 0:
                continue
            cols["t_pos"][row_i] = t
            for k in CONFIRM_DAYS:
                e = t + k
                if e >= len(s):
                    continue
                if k == 0:
                    ok = True
                else:
                    if not (s[t] > 0 and m[t] > 0) or np.isnan(s[e]) or np.isnan(m[e]):
                        continue
                    ok = (s[e] / s[t] - 1) - (m[e] / m[t] - 1) > 0
                cols[f"confirm_k{k}"][row_i] = 1.0 if ok else 0.0
                for H in HOLD_DAYS:
                    x = e + H
                    if x >= len(s) or not (s[e] > 0 and m[e] > 0) or np.isnan(s[x]) or np.isnan(m[x]):
                        continue
                    cols[f"xret_k{k}_h{H}"][row_i] = (s[x] / s[e] - 1) - (m[x] / m[e] - 1)

    for c, v in cols.items():
        out[c] = v
    return out


def compute_placebo(price_df: dict, market_df: dict, regime_series: pd.Series) -> pd.DataFrame:
    """
    기준선: 이벤트와 상관없이 "아무 거래일에나 종가 매수 -> H일 보유" 했을 때의 시장대비 초과수익 중앙값.
    국면별(진입일 국면) + 전체(ALL). 생존편향/유니버스 자체의 드리프트를 걸러내기 위함.
    """
    kospi_close = _kospi(market_df)
    reg = regime_series.copy()
    reg.index = pd.to_datetime(reg.index)
    buckets = {H: {} for H in HOLD_DAYS}
    for ticker, df in price_df.items():
        if df is None or df.empty or "Close" not in df.columns or len(df) < 70:
            continue
        s = df["Close"].to_numpy(dtype=float)
        m = kospi_close.reindex(df.index).ffill().to_numpy(dtype=float)
        r = reg.reindex(df.index).ffill().to_numpy(dtype=object)
        valid_from = 60   # 이벤트 테이블과 동일하게 초반 60일 제외
        for H in HOLD_DAYS:
            if len(s) <= valid_from + H:
                continue
            e = np.arange(valid_from, len(s) - H)
            x = e + H
            with np.errstate(divide="ignore", invalid="ignore"):
                xr = (s[x] / s[e] - 1) - (m[x] / m[e] - 1)
            ok = np.isfinite(xr)
            for rg in pd.unique(r[e][ok]):
                if rg is None or (isinstance(rg, float) and np.isnan(rg)):
                    continue
                buckets[H].setdefault(rg, []).append(xr[ok][r[e][ok] == rg])
            buckets[H].setdefault("ALL", []).append(xr[ok])
    rows = []
    for H, d in buckets.items():
        for rg, parts in d.items():
            v = np.concatenate(parts)
            rows.append({"regime": rg, "H": H, "placebo_median": float(np.median(v)), "placebo_n": len(v)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2) 집계 도우미
# ---------------------------------------------------------------------------
def _non_overlap(sub: pd.DataFrame, k: int, H: int) -> pd.DataFrame:
    """같은 종목에서 이전 거래(진입~청산 = t ~ t+k+H)가 끝나기 전에 난 이벤트는 버린다."""
    sub = sub.dropna(subset=["t_pos"]).sort_values(["ticker", "t_pos"])
    keep = np.zeros(len(sub), dtype=bool)
    tick = sub["ticker"].to_numpy()
    tp = sub["t_pos"].to_numpy()
    last_t, busy_until = None, -1
    for i in range(len(sub)):
        if tick[i] != last_t:
            last_t, busy_until = tick[i], -1
        if tp[i] > busy_until:
            keep[i] = True
            busy_until = tp[i] + k + H
    return sub[keep]


def _sign_test_p(successes: int, n: int) -> float:
    """단측 부호검정 P(X >= successes | p=0.5)."""
    if n == 0:
        return np.nan
    try:
        from scipy.stats import binomtest
        return float(binomtest(successes, n, 0.5, alternative="greater").pvalue)
    except Exception:
        z = (successes - 0.5 * n - 0.5) / math.sqrt(0.25 * n)
        return 0.5 * math.erfc(z / math.sqrt(2))


def _stats(sub, k, H, n_months, split_date, placebo_med):
    col = f"xret_k{k}_h{H}"
    raw = sub[col].dropna()
    if raw.empty:
        return {"count_raw": 0}
    no = _non_overlap(sub[sub[col].notna()], k, H)
    v = no[col]
    n = len(v)
    med = v.median() if n else np.nan
    net = med - COST
    first = no.loc[no["event_date"] < split_date, col]
    second = no.loc[no["event_date"] >= split_date, col]
    net1 = first.median() - COST if len(first) else np.nan
    net2 = second.median() - COST if len(second) else np.nan
    hurdle = COST + (placebo_med if pd.notna(placebo_med) else 0.0)
    succ = int((v > hurdle).sum())
    p = _sign_test_p(succ, n)
    checks = {
        "c1_n": n >= MIN_RELIABLE_SAMPLE,
        "c2_net": bool(pd.notna(net) and net > 0),
        "c3_placebo": bool(pd.notna(med) and pd.notna(placebo_med) and med > placebo_med),
        "c4_halves": bool(pd.notna(net1) and pd.notna(net2) and net1 > 0 and net2 > 0),
        "c5_sign": bool(pd.notna(p) and p < SIGN_TEST_ALPHA),
    }
    pct = lambda x: round(x * 100, 3) if pd.notna(x) else np.nan
    return {
        "count_raw": len(raw),                 # 겹침 포함 원래 이벤트 수
        "trades": n,                           # 겹침 제거 = 실제로 가능한 거래 수
        "trades_per_month": round(n / n_months, 2),
        "median_%": pct(med),
        "mean_%": pct(v.mean() if n else np.nan),
        "net_median_%": pct(net),
        "placebo_%": pct(placebo_med),
        "vs_placebo_%p": pct(med - placebo_med) if pd.notna(placebo_med) else np.nan,
        "net_1st_%": pct(net1),
        "net_2nd_%": pct(net2),
        "beat_hurdle_%": round(succ / n * 100, 1) if n else np.nan,
        "sign_p": round(p, 4) if pd.notna(p) else np.nan,
        "fails": ",".join(c[:2] for c, ok in checks.items() if not ok),
        "verdict": "PASS" if all(checks.values()) else "-",
    }


def _print(title, df, max_rows=60):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)
    if df is None or df.empty:
        print("  (해당 없음)")
        return
    with pd.option_context("display.width", 260, "display.max_columns", 40, "display.max_rows", max_rows):
        print(df.head(max_rows).to_string(index=False))
    if len(df) > max_rows:
        print(f"  ... (총 {len(df)}행 중 {max_rows}행 표시, 전체는 CSV)")


# ---------------------------------------------------------------------------
# 3) 전체 리포트
# ---------------------------------------------------------------------------
def run_report(cond_df: pd.DataFrame, placebo_df: pd.DataFrame,
               min_quality: int = EVENT_MIN_SCORE_FOR_ANY_ACTION,
               save_csv: str = "conditional_event_study.csv") -> dict:
    df = cond_df[cond_df["quality_score"] >= min_quality].copy()
    all_months = pd.period_range(df["event_date"].min().to_period("M"),
                                 df["event_date"].max().to_period("M"), freq="M")
    n_months = len(all_months)
    split_date = df["event_date"].min() + (df["event_date"].max() - df["event_date"].min()) / 2
    pl = {(r.regime, r.H): r.placebo_median for r in placebo_df.itertuples()}

    print("#" * 110)
    print("[조건부 이벤트 분석]  기존(k=0 바로매수) vs 확인 후 매수(k=1, k=3)  |  보유 H = 5/10/20일")
    print(f"  기간 {df['event_date'].min().date()} ~ {df['event_date'].max().date()} ({n_months}개월), "
          f"품질점수>={min_quality} 이벤트 {len(df):,}건")
    print(f"  왕복비용 {COST*100:.2f}% | 신뢰표본 {MIN_RELIABLE_SAMPLE} | 앞/뒤 분할일 {split_date.date()}")
    print("  PASS = (겹침제거 기준) c1 거래>=30 · c2 순수익중앙값>0 · c3 플라시보보다 나음 · "
          "c4 앞뒤반기 모두 순수익>0 · c5 부호검정 p<0.05")
    print("  fails 열 = 통과 못한 조건 (예: 'c2,c5')")
    print("#" * 110)

    print("\n[플라시보 기준선] 아무 날이나 사서 H일 보유했을 때 시장대비 초과수익 중앙값(%)")
    pv = placebo_df.pivot_table(index="regime", columns="H", values="placebo_median") * 100
    print(pv.round(3).to_string())

    # 표1: 전체 (조합/국면 무관)
    rows = []
    for k in CONFIRM_DAYS:
        conf = df[f"confirm_k{k}"]
        passed = df[conf == 1]
        for H in HOLD_DAYS:
            st = _stats(passed, k, H, n_months, split_date, pl.get(("ALL", H)))
            rows.append({"k": k, "H": H,
                         "확인통과율_%": round(len(passed) / conf.notna().sum() * 100, 1), **st})
    funnel = pd.DataFrame(rows)
    _print("[표1] 전체 이벤트 (조합·국면 구분 없음) - 확인하면 좋아지는가? 어떤 H가 나은가?", funnel)

    # 표2: 통과 vs 탈락
    rows = []
    for k in [c for c in CONFIRM_DAYS if c > 0]:
        for label, val in [("통과", 1), ("탈락", 0)]:
            sub = df[df[f"confirm_k{k}"] == val]
            for H in HOLD_DAYS:
                st = _stats(sub, k, H, n_months, split_date, pl.get(("ALL", H)))
                rows.append({"k": k, "그룹": label, "H": H, "trades": st.get("trades", 0),
                             "median_%": st.get("median_%"), "net_median_%": st.get("net_median_%"),
                             "vs_placebo_%p": st.get("vs_placebo_%p"), "beat_hurdle_%": st.get("beat_hurdle_%")})
    pass_fail = pd.DataFrame(rows)
    _print("[표2] 확인 통과 vs 탈락 (같은 진입시점) - 통과 쪽이 확실히 나아야 '확인'이 의미 있음", pass_fail)

    # 표3: 조합 x 국면 x k x H
    rows = []
    groups = [((c, "ALL"), g) for c, g in df.groupby("event_types")] + \
             [((c, r), g) for (c, r), g in df.groupby(["event_types", "regime"])]
    for (combo, regime), g in groups:
        for k in CONFIRM_DAYS:
            passed = g[g[f"confirm_k{k}"] == 1]
            if passed.empty:
                continue
            for H in HOLD_DAYS:
                st = _stats(passed, k, H, n_months, split_date, pl.get((regime, H)))
                if st.get("count_raw", 0) == 0:
                    continue
                rows.append({"조합": combo, "국면": regime, "k": k, "H": H, **st})
    detail = pd.DataFrame(rows)
    n_tested = int((detail["trades"] >= MIN_RELIABLE_SAMPLE).sum()) if not detail.empty else 0
    passes = detail[detail["verdict"] == "PASS"].sort_values(["국면", "조합", "k", "H"]) \
        if not detail.empty else detail
    _print(f"[표3] PASS 칸 전부 (거래>=30인 검사 칸 {n_tested}개 중 {len(passes)}개 PASS, "
           f"우연히 PASS 기대치 ~{n_tested*SIGN_TEST_ALPHA:.0f}개 이하)", passes, max_rows=80)

    near = detail[(detail["verdict"] != "PASS") & (detail["trades"] >= MIN_RELIABLE_SAMPLE)
                  & (detail["net_median_%"] > 0)].sort_values("net_median_%", ascending=False) \
        if not detail.empty else detail
    _print("[표3-b] 아깝게 탈락 (거래>=30, 순수익>0 이지만 다른 조건 실패) 상위 20 - 참고용, 채택 근거 아님",
           near.head(20))

    # 표4: 기존(k=0) 대비 변화
    comp = pd.DataFrame()
    if not detail.empty:
        piv = detail.pivot_table(index=["조합", "국면", "H"], columns="k", values="net_median_%", aggfunc="first")
        cnt = detail.pivot_table(index=["조합", "국면", "H"], columns="k", values="trades", aggfunc="first")
        comp = piv.copy()
        comp.columns = [f"net_k{c}_%" for c in comp.columns]
        for c in cnt.columns:
            comp[f"n_k{c}"] = cnt[c]
        comp = comp.reset_index()
        if "n_k0" in comp.columns:
            comp = comp[comp["n_k0"] >= MIN_RELIABLE_SAMPLE]
        for k in [c for c in CONFIRM_DAYS if c > 0]:
            if f"net_k{k}_%" in comp.columns and "net_k0_%" in comp.columns:
                comp[f"k{k}-k0_%p"] = (comp[f"net_k{k}_%"] - comp["net_k0_%"]).round(3)
        comp = comp.sort_values(["국면", "조합", "H"])
    _print("[표4] 기존(k=0) 대비 확인 후 매수의 순수익 변화 (겹침제거, 기존 거래>=30 칸)", comp, max_rows=80)

    # 표5: 빈도 깔때기 (국면별 PASS 칸 기준, 겹침제거 = 실제 가능한 거래)
    rows = []
    for k in CONFIRM_DAYS:
        conf = df[df[f"confirm_k{k}"] == 1]
        for H in HOLD_DAYS:
            cells = set()
            if not passes.empty:
                sel = passes[(passes["k"] == k) & (passes["H"] == H) & (passes["국면"] != "ALL")]
                cells = set(zip(sel["조합"], sel["국면"]))
            hit = conf[[(c, r) in cells for c, r in zip(conf["event_types"], conf["regime"])]]
            hit = _non_overlap(hit[hit[f"xret_k{k}_h{H}"].notna()], k, H) if len(hit) else hit
            per_m = hit.groupby(hit["event_date"].dt.to_period("M")).size().reindex(all_months, fill_value=0) \
                if len(hit) else pd.Series(0, index=all_months)
            rows.append({"k": k, "H": H,
                         "① 이벤트/월": round(len(df) / n_months, 1),
                         "② 확인통과/월": round(len(conf) / n_months, 1),
                         "③ PASS칸 거래/월": round(per_m.mean(), 2),
                         "③ 월중앙값": per_m.median(),
                         "③ 1건이상 달_%": round((per_m > 0).mean() * 100),
                         "PASS칸 수": len(cells)})
    freq = pd.DataFrame(rows)
    _print("[표5] 발생빈도 깔때기 ① 이벤트 → ② 반응확인 통과 → ③ 비용 빼고도 남는 칸(PASS)의 실제 거래", freq)

    # 요약
    print("\n" + "=" * 110)
    print("[자동 요약 - 판단은 사람이]")
    for r in funnel.itertuples():
        print(f"  전체 k={r.k} H={r.H:>2}: 거래 {r.trades}건(월 {r.trades_per_month}) · 순수익중앙값 "
              f"{funnel.loc[r.Index, 'net_median_%']}% · "
              f"플라시보대비 {funnel.loc[r.Index, 'vs_placebo_%p']}%p -> {r.verdict}"
              + ("" if r.verdict == "PASS" else f" (실패: {r.fails})"))
    print(f"  국면별/조합별 PASS: {len(passes)}칸 (검사 {n_tested}칸, 우연 기대 ~{n_tested*SIGN_TEST_ALPHA:.0f})")
    if not passes.empty:
        print("   ", passes.groupby(["국면", "k", "H"]).size().to_dict())
    print("  [주의] in-sample · 일봉 · t+k 종가 진입 가정. 채택/기준 변경은 사용자 결정.")

    if save_csv:
        detail.to_csv(save_csv, index=False, encoding="utf-8-sig")
        print(f"\n[INFO] 상세 결과 전체 -> {save_csv}")

    return {"funnel": funnel, "pass_fail": pass_fail, "detail": detail, "passes": passes,
            "near_miss": near, "compare": comp, "frequency": freq, "placebo": placebo_df,
            "n_tested": n_tested}


# ---------------------------------------------------------------------------
# 4) 콜랩 한 줄 실행 진입점
# ---------------------------------------------------------------------------
def run(price_df: dict = None, market_df: dict = None, tickers: dict = None, industry_map: dict = None):
    """
    데이터 다운로드 -> 이벤트 테이블(research_engine의 기존 함수 그대로) -> 조건부 분석.
    research_engine.run_event_research()는 부르지 않는다
    (그 함수는 실전 캐시 event_regime_stats.json을 다시 쓰기 때문 - 이번엔 실전 파일 무변경).
    """
    from config import MARKET_TICKERS
    from research_engine import build_event_outcome_table
    from regime import classify_regime

    if tickers is None or industry_map is None:
        import universe as universe_module
        tickers, industry_map = universe_module.get_universe()
    if price_df is None:
        from data_layer import download_universe
        print(f"[INFO] {len(tickers)}종목 히스토리 다운로드 중 (2015~현재, 몇 분 걸림)...")
        price_df = download_universe(tickers)
    if market_df is None:
        from data_layer import download_universe
        market_df = download_universe(MARKET_TICKERS)

    print("[INFO] 이벤트 테이블 생성 중 (기존 연구와 동일한 탐지/품질점수 로직)...")
    outcome_df = build_event_outcome_table(price_df, market_df, industry_map)
    print(f"[INFO] 이벤트 {len(outcome_df):,}건 -> 조건부 수익 계산 중...")
    cond_df = compute_conditional_returns(outcome_df, price_df, market_df)
    print("[INFO] 플라시보(아무 날이나 매수) 기준선 계산 중...")
    reg = classify_regime(market_df)
    placebo_df = compute_placebo(price_df, market_df, reg["regime"] if not reg.empty else pd.Series(dtype=object))
    result = run_report(cond_df, placebo_df)
    result["cond_df"] = cond_df
    return result
