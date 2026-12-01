"""
research_engine.py
===================
Event Research Engine (Stage 2).

목적: "이벤트가 떴으니 산다"가 아니라 "이 이벤트 유형이 과거에 실제로
얼마나 가치있었는가"를 데이터로 확인하기 위한 일회성 연구 스크립트.

이 파일은 실행 -> 결과 확인 -> baseline 교체가 끝나면 삭제해도 되는
"연구용" 코드다 (운영 파이프라인인 main.py/scheduler.py는 이 파일에
의존하지 않는다). 실행 결과(콘솔 출력)만 복사해서 전달하면 된다.

Look-ahead bias 방지 원칙:
    - Event Detection/Validation은 반드시 t 시점까지의 정보만 사용한다
      (events.py의 detect_*/validate_event를 그대로 재사용 - 이미
      점진적(rolling) 계산이라 미래 데이터가 안 섞인다).
    - 미래 수익률(return_1d~20d, MFE, MAE)은 "결과를 사후 기록"하는
      별도 단계에서만 계산하고, 이 값들은 quality_score 계산에 절대
      들어가지 않는다 (지금 config의 quality_score 계산 로직도 그대로).

표본수가 적은 조합은 신뢰하지 않는다:
    - 그룹별 요약에 sample_count와 reliable(count>=MIN_RELIABLE_SAMPLE)
      플래그를 같이 출력한다. 정교한 Bayesian shrinkage는 이번 단계에서
      만들지 않는다(계획서 20번 "만들지 말아야 할 것" 반영) - 대신
      표본이 적으면 "전체(overall) 통계로 참고할 것"이라고 명시한다.
"""

import numpy as np
import pandas as pd

from config import EVENT_QUALITY_BANDS, MIN_RELIABLE_SAMPLE
from events import (
    detect_volume_spike, detect_price_shock, detect_breakout, detect_sharp_drop_rebound,
    validate_event, compute_event_quality_score, classify_quality,
)
from regime import classify_regime

HORIZONS = [1, 3, 5, 10, 20, 40]

# [문헌/공식자료 근거] 거래비용 가정 (2026년 기준, 공식 세제개편안 등 복수 출처로 교차확인)
#   - 매도 시 증권거래세+농특세: 코스피/코스닥 공통 0.20% (2026년 인상분 반영, 매도 1회만 부과)
#   - 위탁수수료: 온라인 기준 통상 왕복 0.03% 내외로 가정 (KIS 실제 수수료율은 확인 전 - TODO-검증)
#   - 슬리피지: 0.05~0.10% 가정 (실측 안 됨, 가장 불확실한 부분 - TODO-검증)
# 위 셋을 더한 "왕복(매수+매도) 총비용" baseline. 이 중 세율(0.20%)만 공식 근거가 있고
# 나머지는 baseline 가정이므로, 이 상수 전체를 확정값으로 쓰지 말 것.
SELL_TAX_PCT = 0.0020            # [공식자료] 2026년 증권거래세+농특세 (매도 1회)
ASSUMED_COMMISSION_ROUNDTRIP_PCT = 0.0003   # [TODO-검증] 온라인 위탁수수료 왕복 가정
ASSUMED_SLIPPAGE_ROUNDTRIP_PCT = 0.0007     # [TODO-검증] 슬리피지 왕복 가정
ROUND_TRIP_COST_PCT = SELL_TAX_PCT + ASSUMED_COMMISSION_ROUNDTRIP_PCT + ASSUMED_SLIPPAGE_ROUNDTRIP_PCT
# = 0.20% + 0.03% + 0.07% = 0.30% 왕복 (baseline)


def _forward_return(close: pd.Series, idx: int, h: int):
    if idx + h >= len(close):
        return np.nan
    base = close.iloc[idx]
    if base == 0 or pd.isna(base):
        return np.nan
    return close.iloc[idx + h] / base - 1


def _mfe_mae(df: pd.DataFrame, idx: int, window: int):
    """Maximum Favorable/Adverse Excursion: 이벤트 이후 window일 동안의 최대상승/최대하락."""
    end = min(idx + window, len(df) - 1)
    if end <= idx:
        return np.nan, np.nan
    entry = df["Close"].iloc[idx]
    if entry == 0 or pd.isna(entry):
        return np.nan, np.nan
    future_high = df["High"].iloc[idx + 1: end + 1].max() if "High" in df.columns else df["Close"].iloc[idx+1:end+1].max()
    future_low = df["Low"].iloc[idx + 1: end + 1].min() if "Low" in df.columns else df["Close"].iloc[idx+1:end+1].min()
    mfe = future_high / entry - 1
    mae = future_low / entry - 1
    return mfe, mae


def build_event_outcome_table(price_df: dict, market_df: dict, industry_map: dict) -> pd.DataFrame:
    """전체 유니버스, 전체 기간에 대해 이벤트를 스캔하고 결과를 기록한다."""
    kospi_df = market_df.get("^KS11", pd.DataFrame())
    regime_df = classify_regime(market_df)
    regime_series = regime_df["regime"] if not regime_df.empty else pd.Series(dtype=object)
    kospi_close = kospi_df["Close"] if not kospi_df.empty and "Close" in kospi_df.columns else pd.Series(dtype=float)

    rows = []
    ticker_list = list(price_df.items())
    for t_i, (ticker, df) in enumerate(ticker_list):
        if df.empty or len(df) < 70 or "Close" not in df.columns:
            continue
        if (t_i + 1) % 30 == 0:
            print(f"    ... {t_i+1}/{len(ticker_list)} 종목 처리 중")

        triggers = pd.DataFrame({
            "volume_spike": detect_volume_spike(df),
            "price_shock": detect_price_shock(df),
            "breakout": detect_breakout(df),
            "sharp_drop_rebound": detect_sharp_drop_rebound(df),
        })
        triggers = triggers.fillna(False)
        event_dates = triggers.index[triggers.any(axis=1)]

        close = df["Close"]
        kospi_aligned = kospi_close.reindex(df.index).ffill()

        for date in event_dates:
            idx = df.index.get_loc(date)
            if idx < 60:  # 최소 이력 확보 (rolling 계산 신뢰 구간)
                continue
            event_types = list(triggers.columns[triggers.loc[date]])

            flags = validate_event(df, kospi_df, idx, event_types)
            score = compute_event_quality_score(flags)
            label = classify_quality(score)

            regime_at_t = regime_series.reindex(df.index).ffill().iloc[idx] if not regime_series.empty else "unknown"
            avg_vol = df["Volume"].rolling(20).mean().iloc[idx] if "Volume" in df.columns else np.nan
            vol_ratio = (df["Volume"].iloc[idx] / avg_vol) if avg_vol and avg_vol > 0 else np.nan

            row = {
                "ticker": ticker,
                "event_date": date,
                "event_types": "+".join(sorted(event_types)),
                "n_event_types": len(event_types),
                "regime": regime_at_t,
                "sector": industry_map.get(ticker, "기타"),
                "volume_ratio": vol_ratio,
                "quality_score": score,
                "quality_label": label,
            }
            for h in HORIZONS:
                stock_ret = _forward_return(close, idx, h)
                mkt_ret = _forward_return(kospi_aligned, idx, h) if not kospi_aligned.empty else np.nan
                row[f"return_{h}d"] = stock_ret
                row[f"market_return_{h}d"] = mkt_ret
                row[f"excess_return_{h}d"] = (stock_ret - mkt_ret) if pd.notna(stock_ret) and pd.notna(mkt_ret) else np.nan
                mfe_h, mae_h = _mfe_mae(df, idx, window=h)
                row[f"MFE_{h}d"] = mfe_h
                row[f"MAE_{h}d"] = mae_h
            rows.append(row)

    return pd.DataFrame(rows)


def _agg_stats(group: pd.DataFrame, horizon_col: str = "excess_return_5d") -> dict:
    n = len(group)
    valid = group[horizon_col].dropna()
    hit_rate = (valid > 0).mean() if len(valid) else np.nan
    return {
        "count": n,
        "reliable": n >= MIN_RELIABLE_SAMPLE,
        "mean_excess_5d": valid.mean() if len(valid) else np.nan,
        "median_excess_5d": valid.median() if len(valid) else np.nan,
        "hit_rate_5d": hit_rate,
        "mean_MFE_20d": group["MFE_20d"].mean() if "MFE_20d" in group.columns else np.nan,
        "mean_MAE_20d": group["MAE_20d"].mean() if "MAE_20d" in group.columns else np.nan,
    }


def summarize_by_event_type(outcome_df: pd.DataFrame) -> pd.DataFrame:
    """이벤트 유형별(단독 발생만 기준. cluster는 summarize_by_cluster에서 별도) 통계."""
    if outcome_df.empty or "n_event_types" not in outcome_df.columns:
        return pd.DataFrame()
    single = outcome_df[outcome_df["n_event_types"] == 1]
    rows = []
    for etype, g in single.groupby("event_types"):
        stats = _agg_stats(g)
        stats["event_type"] = etype
        for h in HORIZONS:
            stats[f"mean_excess_{h}d"] = g[f"excess_return_{h}d"].mean()
        rows.append(stats)
    cols = ["event_type", "count", "reliable"] + [f"mean_excess_{h}d" for h in HORIZONS] + \
           ["hit_rate_5d", "mean_MFE_20d", "mean_MAE_20d"]
    return pd.DataFrame(rows)[cols].sort_values("count", ascending=False) if rows else pd.DataFrame()


def summarize_by_quality_bucket(outcome_df: pd.DataFrame) -> pd.DataFrame:
    """
    Quality Score 구간별 통계 - 점수가 높을수록 실제 성과가 좋아지는지 확인하는 핵심 표.

    [버그수정] 기존 bins=[0,20,40,60,80,100], right=False였던 탓에 마지막 구간이
    [80,100) 즉 100 미만까지만 포함해서, 정확히 100점(만점) 이벤트가 모든
    구간에서 빠지고 통계에서 조용히 사라지는 문제가 있었다 (실제로 74,149건
    중 80-100 구간이 0건으로 나온 원인). include_lowest=True + 마지막 구간만
    right=True로 100을 포함하도록 각 구간의 경계 처리를 맞춰 수정.
    """
    if outcome_df.empty or "quality_score" not in outcome_df.columns:
        return pd.DataFrame()
    bins = [-0.1, 19.5, 39.5, 59.5, 79.5, 100.1]  # 정수 점수 기준 경계를 소수로 잡아 양끝 포함 문제 원천 차단
    labels = ["0-19", "20-39", "40-59", "60-79", "80-100"]
    outcome_df = outcome_df.copy()
    outcome_df["quality_bucket"] = pd.cut(outcome_df["quality_score"], bins=bins, labels=labels)
    rows = []
    for bucket, g in outcome_df.groupby("quality_bucket", observed=True):
        stats = _agg_stats(g)
        stats["quality_bucket"] = bucket
        rows.append(stats)
    cols = ["quality_bucket", "count", "reliable", "mean_excess_5d", "median_excess_5d", "hit_rate_5d", "mean_MFE_20d", "mean_MAE_20d"]
    df = pd.DataFrame(rows)
    return df[cols].sort_values("quality_bucket") if not df.empty else df


def summarize_by_regime_event(outcome_df: pd.DataFrame) -> pd.DataFrame:
    """Regime x Event 유형 조건부 성과. 표본 부족하면 reliable=False로 표시(별도 shrinkage 없음)."""
    if outcome_df.empty or "n_event_types" not in outcome_df.columns:
        return pd.DataFrame()
    single = outcome_df[outcome_df["n_event_types"] == 1]
    rows = []
    for (regime, etype), g in single.groupby(["regime", "event_types"]):
        stats = _agg_stats(g)
        stats["regime"] = regime
        stats["event_type"] = etype
        rows.append(stats)
    cols = ["regime", "event_type", "count", "reliable", "mean_excess_5d", "hit_rate_5d", "mean_MFE_20d", "mean_MAE_20d"]
    df = pd.DataFrame(rows)
    return df[cols].sort_values(["event_type", "regime"]) if not df.empty else df


def summarize_by_cluster(outcome_df: pd.DataFrame) -> pd.DataFrame:
    """이벤트 조합(cluster)별 성과 - 단독발생 대비 복합발생이 실제로 더 가치있는지."""
    if outcome_df.empty or "event_types" not in outcome_df.columns:
        return pd.DataFrame()
    rows = []
    for combo, g in outcome_df.groupby("event_types"):
        stats = _agg_stats(g)
        stats["combo"] = combo
        stats["n_types"] = g["n_event_types"].iloc[0]
        rows.append(stats)
    cols = ["combo", "n_types", "count", "reliable", "mean_excess_5d", "hit_rate_5d", "mean_MFE_20d", "mean_MAE_20d"]
    df = pd.DataFrame(rows)
    return df[cols].sort_values("count", ascending=False) if not df.empty else df


def summarize_horizon_decay(outcome_df: pd.DataFrame, event_type: str) -> pd.DataFrame:
    """
    특정 이벤트 유형(단독발생) 하나에 대해, horizon(1/3/5/10/20/40일)별로
    count/mean/median/std/win_rate/MFE/MAE/incremental/거래비용반영순수익을
    한 표로 정리한다. "알파가 언제 실현되고 언제부터 꺾이는지"를 보기 위한 표.

    incremental_return: 이전 horizon 대비 "추가로" 쌓인 평균초과수익
        (예: incremental_10d = mean_excess_10d - mean_excess_5d)
        이 값이 0 근처거나 음수로 바뀌는 지점이 "알파가 더 안 붙고 decay가
        시작되는 구간"이라고 해석할 수 있다.
    net_of_cost_return: mean_excess_Xd - ROUND_TRIP_COST_PCT
        (거래비용은 보유기간과 무관하게 매수+매도 1회씩 고정으로 발생하므로
        horizon마다 매번 같은 비용을 뺀다 - 며칠을 들고 있든 비용은 동일)
    """
    if outcome_df.empty or "n_event_types" not in outcome_df.columns:
        return pd.DataFrame()
    g = outcome_df[(outcome_df["n_event_types"] == 1) & (outcome_df["event_types"] == event_type)]
    if g.empty:
        return pd.DataFrame()

    rows = []
    prev_mean = None
    for h in HORIZONS:
        col = f"excess_return_{h}d"
        valid = g[col].dropna()
        mean_ret = valid.mean() if len(valid) else np.nan
        incremental = (mean_ret - prev_mean) if (prev_mean is not None and pd.notna(mean_ret) and pd.notna(prev_mean)) else np.nan
        prev_mean = mean_ret if pd.notna(mean_ret) else prev_mean
        rows.append({
            "horizon": f"{h}d",
            "count": len(valid),
            "reliable": len(valid) >= MIN_RELIABLE_SAMPLE,
            "mean_excess": mean_ret,
            "median_excess": valid.median() if len(valid) else np.nan,
            "std_excess": valid.std() if len(valid) else np.nan,
            "win_rate": (valid > 0).mean() if len(valid) else np.nan,
            "mean_MFE": g[f"MFE_{h}d"].mean(),
            "mean_MAE": g[f"MAE_{h}d"].mean(),
            "incremental_return": incremental,
            "net_of_cost_return": (mean_ret - ROUND_TRIP_COST_PCT) if pd.notna(mean_ret) else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_percentiles(outcome_df: pd.DataFrame, event_type: str, horizon: int = 5) -> pd.DataFrame:
    """특정 이벤트 유형의 초과수익 분포(percentile) - 평균/중앙값만으로는 안 보이는 꼬리 위험 확인용."""
    if outcome_df.empty or "n_event_types" not in outcome_df.columns:
        return pd.DataFrame()
    g = outcome_df[(outcome_df["n_event_types"] == 1) & (outcome_df["event_types"] == event_type)]
    col = f"excess_return_{horizon}d"
    valid = g[col].dropna()
    if valid.empty:
        return pd.DataFrame()
    qs = [5, 10, 25, 50, 75, 90, 95]
    return pd.DataFrame([{
        "event_type": event_type, "horizon": f"{horizon}d", "count": len(valid),
        **{f"p{q}": valid.quantile(q / 100) for q in qs},
    }])


def summarize_cluster_by_regime(outcome_df: pd.DataFrame, min_n_types: int = 2) -> pd.DataFrame:
    """
    Event Cluster(복합 이벤트, n_types>=2) x Regime 조건부 성과.
    "복합 이벤트가 나쁜 게 특정 regime(bear/high_vol)에서만인지"를 확인하기 위한 표.
    """
    if outcome_df.empty or "n_event_types" not in outcome_df.columns:
        return pd.DataFrame()
    clustered = outcome_df[outcome_df["n_event_types"] >= min_n_types]
    if clustered.empty:
        return pd.DataFrame()
    rows = []
    for (combo, regime), g in clustered.groupby(["event_types", "regime"]):
        stats = _agg_stats(g)
        stats["combo"] = combo
        stats["regime"] = regime
        rows.append(stats)
    cols = ["combo", "regime", "count", "reliable", "mean_excess_5d", "hit_rate_5d", "mean_MFE_20d", "mean_MAE_20d"]
    df = pd.DataFrame(rows)
    return df[cols].sort_values(["combo", "regime"]) if not df.empty else df


def export_operational_stats(outcome_df: pd.DataFrame, path: str = None) -> dict:
    """
    [Stage 3] Event Research 결과를 운영 코드(portfolio.py)가 읽을 수 있는
    캐시 파일로 저장한다. "숫자를 코드에 하드코딩하지 않는다"는 원칙을 지키는
    지점 - 이 함수가 만든 파일이 없으면 portfolio.py는 이벤트 매매를
    비활성화한다(알림만), 절대 숫자를 지어내지 않는다.

    [버그수정, 2026-09-23] 원래 n_event_types==1(단독발생)만 필터링해서 캐시에
    담았는데, Stage 2에서 복합이벤트(예: sharp_drop_rebound+volume_spike가
    +1.23%로 단독보다 더 좋았던 사례)가 단독과 성과가 다르다는 걸 이미
    확인해놓고, 정작 실거래 판단(portfolio.expected_net_alpha)은 event_types를
    "+"로 정렬조합한 키로 조회하기 때문에 복합이벤트가 뜨면 캐시에 그 키 자체가
    없어서 항상 "판단할 데이터 없음"으로 막혔었다 (실전에서 확인됨). event_types
    컬럼 자체가 이미 이 조회키와 동일한 형식(정렬+"+"조합)으로 저장돼 있으므로,
    단독발생 필터를 빼기만 하면 복합조합도 자동으로 캐시에 포함된다.

    각 (event_type 또는 조합, regime) 조합과 "overall"(전체 regime 통합) 항목까지
    함께 저장해서, 표본이 부족한 조합은 운영 코드가 overall로 자동 fallback할 수
    있게 한다.
    """
    from config import EVENT_STATS_CACHE_PATH
    _RTC = ROUND_TRIP_COST_PCT  # research_engine.py 자체 상수 (config에 없음 - 여기서 정의됨)
    path = path or EVENT_STATS_CACHE_PATH

    base = outcome_df  # [버그수정] 단독발생 필터 제거 - 복합조합도 포함
    entries = []

    def _row(etype, regime, g):
        valid5 = g["excess_return_5d"].dropna()
        return {
            "event_type": etype, "regime": regime, "count": int(len(g)),
            "reliable": bool(len(g) >= MIN_RELIABLE_SAMPLE),
            "median_excess_5d": float(valid5.median()) if len(valid5) else None,
            "mean_excess_5d": float(valid5.mean()) if len(valid5) else None,
            "win_rate_5d": float((valid5 > 0).mean()) if len(valid5) else None,
            "mean_MAE_20d": float(g["MAE_20d"].mean()) if "MAE_20d" in g.columns and len(g) else None,
            "mean_MFE_20d": float(g["MFE_20d"].mean()) if "MFE_20d" in g.columns and len(g) else None,
            "net_of_cost_5d": float(valid5.median() - _RTC) if len(valid5) else None,
        }

    if not base.empty:
        for etype, g in base.groupby("event_types"):
            entries.append(_row(etype, "overall", g))
        for (etype, regime), g in base.groupby(["event_types", "regime"]):
            entries.append(_row(etype, regime, g))

    payload = {
        "generated_at": pd.Timestamp.today().isoformat(),
        "round_trip_cost_pct": _RTC,
        "min_reliable_sample": MIN_RELIABLE_SAMPLE,
        "entries": entries,
    }
    with open(path, "w", encoding="utf-8") as f:
        import json
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"[INFO] 운영용 이벤트 통계 캐시 저장 완료: {path} ({len(entries)}개 조합)")
    return payload


def _print_table(title: str, df: pd.DataFrame):
    print(f"\n===== {title} =====")
    if df.empty:
        print("(데이터 없음)")
        return
    fmt_df = df.copy()
    for col in fmt_df.columns:
        if fmt_df[col].dtype == float:
            fmt_df[col] = fmt_df[col].map(lambda x: f"{x*100:.2f}%" if pd.notna(x) and abs(x) < 5 else x)
    print(fmt_df.to_string(index=False))


def run_event_research(tickers: dict = None, industry_map: dict = None,
                        price_df: dict = None, market_df: dict = None):
    """
    전체 실행 진입점. 콜랩에서:
        import research_engine
        research_engine.run_event_research()
    결과는 콘솔에 출력되고(그대로 복사해서 전달), event_outcomes.csv로도 저장된다.

    이미 다운로드해둔 데이터가 있으면 price_df/market_df로 직접 넘겨서
    재다운로드를 건너뛸 수 있다 (예: 앞서 main.run_daily_pipeline() 실행 중
    받은 결과를 재사용하고 싶을 때).
    """
    import universe as universe_module
    from data_layer import download_universe
    from config import MARKET_TICKERS

    if tickers is None or industry_map is None:
        print("[INFO] 유니버스 로드 중...")
        tickers, industry_map = universe_module.get_universe()

    if price_df is None:
        print(f"[INFO] {len(tickers)}종목 전체 히스토리 다운로드 중 (2015~현재, 시간이 걸릴 수 있음)...")
        price_df = download_universe(tickers)
    else:
        print(f"[INFO] 전달받은 종목 데이터 재사용 ({len(price_df)}종목, 재다운로드 생략)")

    if market_df is None:
        print("[INFO] 시장지수 다운로드 중...")
        market_df = download_universe(MARKET_TICKERS)
    else:
        print("[INFO] 전달받은 시장지수 데이터 재사용 (재다운로드 생략)")

    print("[INFO] 이벤트 스캔 및 Outcome 기록 중...")
    outcome_df = build_event_outcome_table(price_df, market_df, industry_map)
    print(f"[INFO] 전체 이벤트 발생 {len(outcome_df)}건 기록 완료")

    outcome_df.to_csv("event_outcomes.csv", index=False)
    print("[INFO] 원본 데이터는 event_outcomes.csv로 저장됨 (안 보내줘도 됨, 아래 요약표만 전달하면 충분)")

    by_type = summarize_by_event_type(outcome_df)
    by_quality = summarize_by_quality_bucket(outcome_df)
    by_regime = summarize_by_regime_event(outcome_df)
    by_cluster = summarize_by_cluster(outcome_df)

    _print_table("A. 이벤트 유형별 성과 (단독 발생 기준, 5일 기준 요약)", by_type)
    _print_table("B. Quality Score 구간별 성과 (점수가 높을수록 좋아지는지 확인)", by_quality)
    _print_table("C. Regime x Event 조건부 성과", by_regime)
    _print_table("D. Event Cluster(복합 이벤트) 성과", by_cluster)

    print(f"\n[참고] reliable=False인 행은 표본수 {MIN_RELIABLE_SAMPLE}건 미만이라 "
          f"그 조합만의 결론으로 쓰지 말고 전체(overall) 통계를 참고할 것.")
    print(f"[참고] 거래비용 가정(왕복): 세금(공식) {SELL_TAX_PCT*100:.2f}% + 수수료(가정) "
          f"{ASSUMED_COMMISSION_ROUNDTRIP_PCT*100:.2f}% + 슬리피지(가정) "
          f"{ASSUMED_SLIPPAGE_ROUNDTRIP_PCT*100:.2f}% = 총 {ROUND_TRIP_COST_PCT*100:.2f}%")

    # E. 이벤트 유형별 Horizon Decay 표 (알파가 언제 쌓이고 언제 꺾이는지 - 이번 요청의 핵심)
    horizon_tables = {}
    for etype in outcome_df.loc[outcome_df["n_event_types"] == 1, "event_types"].unique():
        decay_df = summarize_horizon_decay(outcome_df, etype)
        horizon_tables[etype] = decay_df
        _print_table(f"E. Horizon Decay - {etype} (단독발생, incremental_return이 0/음수로 바뀌는 지점 확인)", decay_df)

    # F. 이벤트 유형별 초과수익 분포 (percentile, 5일 기준)
    percentile_tables = {}
    for etype in outcome_df.loc[outcome_df["n_event_types"] == 1, "event_types"].unique():
        pct_df = summarize_percentiles(outcome_df, etype, horizon=5)
        percentile_tables[etype] = pct_df
    all_percentiles = pd.concat(percentile_tables.values(), ignore_index=True) if percentile_tables else pd.DataFrame()
    _print_table("F. 이벤트 유형별 초과수익 분포 (5일 기준, percentile)", all_percentiles)

    # G. Event Cluster x Regime (복합이벤트가 나쁜 게 특정 regime 때문인지 확인)
    cluster_regime = summarize_cluster_by_regime(outcome_df)
    _print_table("G. Event Cluster x Regime (복합이벤트 성과가 regime별로 다른지)", cluster_regime)

    # [Stage 3] 운영 코드가 쓸 실측 통계 캐시 저장
    export_operational_stats(outcome_df)

    return {
        "outcome_df": outcome_df,
        "by_type": by_type,
        "by_quality": by_quality,
        "by_regime": by_regime,
        "by_cluster": by_cluster,
        "horizon_tables": horizon_tables,
        "percentile_tables": percentile_tables,
        "cluster_regime": cluster_regime,
    }


if __name__ == "__main__":
    run_event_research()
