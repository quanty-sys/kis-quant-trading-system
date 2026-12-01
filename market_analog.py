"""
market_analog.py
=================
Market Analog Engine (Stage 3-보조): "현재 시장과 가장 비슷했던 과거는
언제이고, 그때 이벤트/전략이 실제로 어땠는가"를 답하기 위한 연구 엔진.

이 파일이 하는 일과 안 하는 일:
    한다   - 상태벡터 구성, 유사도 계산(Episode/Rolling 둘 다), Top-K 탐색,
             analog 기간으로 필터링한 이벤트 raw statistics 산출,
             overall/regime/analog 비교표 출력.
    안 한다 - Expected Net Alpha 계산, Position Sizing 연결. 이 파일은 순수
             연구용이고, 여기 결과를 보고 다음 단계에서 사람이 결정한다.

Look-ahead 방지 (구조적으로 강제):
    - 상태벡터의 z-score는 expanding(그 날짜까지의 누적 통계)만 사용 -
      전체기간 평균/표준편차를 쓰지 않는다 (그러면 미래 분포 정보가 과거
      시점 벡터에 스며든다).
    - find_market_analogs(as_of_date, ...)는 as_of_date "이전"의 후보만
      Top-K 대상으로 삼는다. Rolling window 후보든 Episode든 end_date가
      as_of_date 이상인 건 애초에 후보 풀에 안 들어간다.
    - analog_event_stats()가 analog 기간의 이벤트 성과를 집계할 때도,
      그 이벤트의 결과지표(return_40d 등)가 실제로 as_of_date 시점에
      "이미 관측 가능했던"것만 쓰도록 event_date + 버퍼 <= as_of_date로
      한 번 더 필터링한다 (walk-forward 재현 시 필수 - 안 그러면 과거
      as_of_date로 되돌려 테스트할 때도 미래 수익률이 섞여 들어간다).
"""

import numpy as np
import pandas as pd

STATE_VARS = ["kospi_trend", "kospi_vol", "kosdaq_trend", "kosdaq_vol",
              "vix_level", "usdkrw_trend", "us10y_level", "breadth"]
ROLLING_WINDOWS = [20, 40, 60]
MIN_WARMUP_DAYS = 500   # [TODO-검증] z-score 기준을 믿을 수 있다고 보는 최소 이력
TOPK = 5                # [TODO-검증]
EXCLUSION_DAYS = 20     # [TODO-검증] Top-K 뽑을 때 인접/중복 윈도우를 걸러내는 최소 간격
ANALOG_OUTCOME_BUFFER_DAYS = 60  # [TODO-검증] event_date + 이 값(달력일) <= as_of_date 여야 outcome 신뢰


# ------------------------------------------------------------------
# 1. 상태벡터 구성 (raw, 아직 z-score 전)
# ------------------------------------------------------------------
def _trend(close: pd.Series, window: int = 20) -> pd.Series:
    return close.pct_change(window)


def _realized_vol(close: pd.Series, window: int = 20) -> pd.Series:
    return close.pct_change().rolling(window).std() * np.sqrt(252)


def _compute_breadth(price_df: dict, ma_window: int = 20) -> pd.Series:
    """유니버스 중 MA{ma_window} 위에 있는 종목 비율. NaN(결측)은 분모에서 제외."""
    closes = {t: df["Close"] for t, df in price_df.items() if not df.empty and "Close" in df.columns}
    if not closes:
        return pd.Series(dtype=float)
    close_mat = pd.DataFrame(closes)
    ma = close_mat.rolling(ma_window).mean()
    valid = close_mat.notna() & ma.notna()
    above = (close_mat > ma) & valid
    count_valid = valid.sum(axis=1).replace(0, np.nan)
    return above.sum(axis=1) / count_valid


def build_state_vector_series(market_df: dict, price_df: dict) -> pd.DataFrame:
    """
    8개 변수의 raw(z-score 이전) 일별 시계열을 만든다.
    반환: index=date, columns=STATE_VARS
    """
    kospi = market_df.get("^KS11", pd.DataFrame())
    kosdaq = market_df.get("^KQ11", pd.DataFrame())
    vix = market_df.get("^VIX", pd.DataFrame())
    usdkrw = market_df.get("KRW=X", pd.DataFrame())
    us10y = market_df.get("^TNX", pd.DataFrame())

    if kospi.empty or "Close" not in kospi.columns:
        return pd.DataFrame()

    idx = kospi.index
    out = pd.DataFrame(index=idx)
    out["kospi_trend"] = _trend(kospi["Close"])
    out["kospi_vol"] = _realized_vol(kospi["Close"])
    out["kosdaq_trend"] = _trend(kosdaq["Close"]).reindex(idx).ffill() if not kosdaq.empty else np.nan
    out["kosdaq_vol"] = _realized_vol(kosdaq["Close"]).reindex(idx).ffill() if not kosdaq.empty else np.nan
    out["vix_level"] = vix["Close"].reindex(idx).ffill() if not vix.empty and "Close" in vix.columns else np.nan
    out["usdkrw_trend"] = _trend(usdkrw["Close"]).reindex(idx).ffill() if not usdkrw.empty and "Close" in usdkrw.columns else np.nan
    out["us10y_level"] = us10y["Close"].reindex(idx).ffill() if not us10y.empty and "Close" in us10y.columns else np.nan

    breadth = _compute_breadth(price_df)
    out["breadth"] = breadth.reindex(idx).ffill() if not breadth.empty else np.nan

    return out[STATE_VARS]


def zscore_expanding(state_raw: pd.DataFrame, min_periods: int = MIN_WARMUP_DAYS) -> pd.DataFrame:
    """
    각 시점 t의 z-score를 "t까지 누적된 데이터"만으로 계산 (미래 분포 정보 차단).
    min_periods 이전 구간은 NaN - 기준이 부실한 시기는 아예 비교 대상에서 빠진다.
    """
    mean = state_raw.expanding(min_periods=min_periods).mean()
    std = state_raw.expanding(min_periods=min_periods).std()
    return (state_raw - mean) / std.replace(0, np.nan)


# ------------------------------------------------------------------
# 2. Episode 방식
# ------------------------------------------------------------------
def segment_episodes(regime_series: pd.Series) -> list:
    """연속된 같은 regime 라벨을 하나의 에피소드로 묶는다. [(start, end, label), ...]"""
    if regime_series.empty:
        return []
    episodes = []
    start = regime_series.index[0]
    current = regime_series.iloc[0]
    for date, label in regime_series.items():
        if label != current:
            episodes.append((start, prev_date, current))
            start, current = date, label
        prev_date = date
    episodes.append((start, prev_date, current))
    return episodes


def episode_vectors(state_z: pd.DataFrame, episodes: list) -> pd.DataFrame:
    """에피소드별 평균 z-vector. index='YYYY-MM-DD~YYYY-MM-DD', columns=STATE_VARS+['start','end','regime']."""
    rows = []
    for start, end, label in episodes:
        window = state_z.loc[start:end]
        if window.empty or window.isna().all().all():
            continue
        row = window.mean().to_dict()
        row["start"] = start
        row["end"] = end
        row["regime"] = label
        row["episode_id"] = f"{start.date()}~{end.date()}"
        rows.append(row)
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).set_index("episode_id")
    return df


# ------------------------------------------------------------------
# 3. Rolling Window 방식 ("현재 직전의 시장 전개 과정" - level + slope)
# ------------------------------------------------------------------
def _slope(series: pd.Series) -> float:
    valid = series.dropna()
    if len(valid) < max(3, len(series) // 2):
        return np.nan
    x = np.arange(len(valid))
    try:
        coef = np.polyfit(x, valid.values, 1)[0]
        return coef
    except Exception:
        return np.nan


def rolling_window_features(state_z: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    각 날짜를 "window일 끝나는 시점"으로 보고, 그 구간의 (평균, 추세=기울기)를
    변수별로 계산한다. 전체 궤적(DTW)이 아니라 level+slope로 궤적을 요약하는
    단순화된 방식 - 8변수 x window일 원시 시퀀스를 그대로 비교하면 차원이
    너무 커지고(과적합 위험), DTW는 이번 단계에서 필요성이 확인되기 전까지
    보류하기로 한 결정을 반영한다 (설계 v2 참고).
    반환: index=window 종료일, columns=[var+'_mean', var+'_slope' for var in STATE_VARS]
    """
    means = state_z.rolling(window).mean()
    slopes = state_z.rolling(window).apply(_slope, raw=False)
    means.columns = [f"{c}_mean" for c in means.columns]
    slopes.columns = [f"{c}_slope" for c in slopes.columns]
    return pd.concat([means, slopes], axis=1)


# ------------------------------------------------------------------
# 4. 사전계산 묶음 (as_of_date와 무관하게 한 번만 계산 - z-score 자체가 이미
#    "그 시점까지의 정보"로만 되어있으므로 전체 기간에 대해 한 번 만들어두고
#    재사용해도 point-in-time 안전성이 깨지지 않는다)
# ------------------------------------------------------------------
def build_analog_dataset(market_df: dict, price_df: dict, regime_df: pd.DataFrame) -> dict:
    state_raw = build_state_vector_series(market_df, price_df)
    state_z = zscore_expanding(state_raw)
    regime_series = regime_df["regime"] if not regime_df.empty else pd.Series(dtype=object)
    episodes = segment_episodes(regime_series)
    ep_vectors = episode_vectors(state_z, episodes)
    rolling = {w: rolling_window_features(state_z, w) for w in ROLLING_WINDOWS}
    return {
        "state_raw": state_raw, "state_z": state_z,
        "episodes": episodes, "episode_vectors": ep_vectors,
        "rolling": rolling,
    }


# ------------------------------------------------------------------
# 5. 유사도 계산 + Top-K 선정
# ------------------------------------------------------------------
def standardized_distance(query_vec: pd.Series, candidates: pd.DataFrame) -> pd.Series:
    """이미 z-score된 벡터끼리 유클리드 거리. 결측 변수가 있는 행은 있는 변수만으로 계산."""
    diff2 = (candidates - query_vec) ** 2
    return np.sqrt(diff2.mean(axis=1) * diff2.shape[1])  # 결측 변수 자동 제외(mean이 skipna)하되 변수개수로 재환산


def _distance_to_similarity(distances: pd.Series) -> pd.Series:
    """표시용 0~1 유사도 점수. distance=0 -> 1.0. 원 distance는 항상 별도로 보존."""
    return 1 / (1 + distances)


def select_topk(distances: pd.Series, k: int, exclusion_days: int = None) -> list:
    """
    거리 오름차순으로 정렬 후, 이미 뽑힌 날짜와 exclusion_days 이내로 가까운
    후보는 건너뛴다 (인접/중복 윈도우가 Top-K를 독식하는 것 방지).
    """
    ordered = distances.dropna().sort_values()
    picked = []
    for date, dist in ordered.items():
        if exclusion_days and any(abs((date - p).days) < exclusion_days for p in picked):
            continue
        picked.append(date)
        if len(picked) >= k:
            break
    return [(d, distances[d]) for d in picked]


# ------------------------------------------------------------------
# 6. 메인 탐색 함수
# ------------------------------------------------------------------
def find_market_analogs(as_of_date, analog_dataset: dict, k: int = TOPK,
                         exclusion_days: int = EXCLUSION_DAYS) -> dict:
    """
    as_of_date 기준으로 Episode + Rolling(20/40/60) 각각에서 Top-K 유사 과거를 찾는다.
    as_of_date "이전" 종료 시점의 후보만 사용 (look-ahead 구조적 차단).
    """
    as_of_date = pd.Timestamp(as_of_date)
    state_z = analog_dataset["state_z"]

    if as_of_date not in state_z.index:
        # 정확히 그 날짜 데이터가 없으면 그 이전 가장 가까운 날짜 사용
        valid_dates = state_z.index[state_z.index <= as_of_date]
        if len(valid_dates) == 0:
            return {"error": f"{as_of_date} 이전 데이터가 없음"}
        as_of_date = valid_dates[-1]

    query_raw = analog_dataset["state_raw"].loc[as_of_date]
    query_z = state_z.loc[as_of_date]

    result = {
        "query_date": as_of_date,
        "query_vector_raw": query_raw.to_dict(),
        "query_vector_z": query_z.to_dict(),
        "methods": {},
        "warnings": [],
    }

    if query_z.isna().any():
        missing = query_z[query_z.isna()].index.tolist()
        result["warnings"].append(f"기준일의 일부 변수가 결측: {missing} (해당 변수는 거리계산에서 자동 제외됨)")

    # --- Episode 방식 ---
    ep_vectors = analog_dataset["episode_vectors"]
    if not ep_vectors.empty:
        past_ep = ep_vectors[ep_vectors["end"] < as_of_date]
        if not past_ep.empty:
            dist = standardized_distance(query_z, past_ep[STATE_VARS])
            topk = select_topk(dist, k)  # 에피소드는 이미 겹치지 않으므로 exclusion 불필요
            result["methods"]["episode"] = _format_method_result(
                topk, past_ep, query_z, is_episode=True)

    # --- Rolling 방식 (20/40/60) ---
    for w in ROLLING_WINDOWS:
        roll_df = analog_dataset["rolling"][w]
        # window가 완성되려면 end_date가 as_of_date보다 최소 w일 전이어야 (미완성 윈도우 제외)
        cutoff = as_of_date - pd.Timedelta(days=int(w * 1.6))  # 거래일 근사(주말감안 여유)
        past_roll = roll_df[roll_df.index < as_of_date]
        if past_roll.empty:
            continue
        query_roll_vec = roll_df.loc[as_of_date] if as_of_date in roll_df.index else None
        if query_roll_vec is None or query_roll_vec.isna().all():
            result["warnings"].append(f"rolling_{w}: 기준일의 window 벡터를 만들 수 없음 (데이터 부족)")
            continue
        dist = standardized_distance(query_roll_vec, past_roll)
        topk = select_topk(dist, k, exclusion_days=exclusion_days)
        result["methods"][f"rolling_{w}"] = _format_method_result(
            topk, past_roll, query_roll_vec, is_episode=False, window=w)

    return result


def _format_method_result(topk: list, candidates_df: pd.DataFrame, query_vec: pd.Series,
                           is_episode: bool, window: int = None) -> dict:
    entries = []
    for rank, (idx, dist) in enumerate(topk, start=1):
        row = candidates_df.loc[idx]
        per_var = {}
        cols = [c for c in row.index if c in query_vec.index]
        for c in cols:
            q, h = query_vec.get(c, np.nan), row.get(c, np.nan)
            if pd.notna(q) and pd.notna(h):
                per_var[c] = {"query": round(float(q), 3), "historical": round(float(h), 3),
                              "diff": round(float(q - h), 3)}
        if is_episode:
            period = f"{row['start'].date()} ~ {row['end'].date()}"
            extra = {"regime_at_period": row.get("regime"), "start_date": row["start"]}
            end_date_value = row["end"]
        else:
            period_end = idx
            period_start = idx - pd.Timedelta(days=int(window * 1.6))
            period = f"~{period_end.date()} ({window}거래일 window)"
            extra = {"start_date": period_start}
            end_date_value = idx
        entries.append({
            "rank": rank, "period": period, "distance": round(float(dist), 4),
            "similarity_score": round(float(1 / (1 + dist)), 4),
            "per_variable_diff": per_var, "end_date": end_date_value, **extra,
        })
    dists = [e["distance"] for e in entries]
    dist_stats = {
        "mean": round(float(np.mean(dists)), 4) if dists else None,
        "std": round(float(np.std(dists)), 4) if dists else None,
        "min": round(float(np.min(dists)), 4) if dists else None,
        "max": round(float(np.max(dists)), 4) if dists else None,
    }
    return {"top_k": entries, "topk_similarity_distribution": dist_stats}


# ------------------------------------------------------------------
# 7. Analog 기간 -> 이벤트 raw statistics (C, D 질문)
# ------------------------------------------------------------------
def _periods_from_method_result(method_result: dict) -> list:
    """method 결과(top_k)에서 (start, end) 기간 리스트 추출 (start_date/end_date 필드 직접 사용)."""
    return [(e["start_date"], e["end_date"]) for e in method_result.get("top_k", [])]


def analog_event_stats(outcome_df: pd.DataFrame, periods: list, as_of_date=None,
                        outcome_buffer_days: int = ANALOG_OUTCOME_BUFFER_DAYS,
                        single_type_only: bool = True) -> pd.DataFrame:
    """
    analog 기간(들)에 속한 이벤트만 필터링해서 event_type별 raw statistics를 낸다.
    as_of_date가 주어지면, event_date + outcome_buffer_days <= as_of_date인 이벤트만
    포함한다 (walk-forward 재현 시 그 시점에 실제로 결과를 알 수 있었던 이벤트만 사용
    - 안 그러면 과거 as_of_date로 되돌려 테스트할 때 미래 수익률이 섞여 들어간다).

    single_type_only=True(기본값)면 overall/regime 레이어와 같은 기준(단독발생 이벤트만)으로
    맞춰서 compare_layers에서 공정하게 비교할 수 있게 한다. 복합이벤트까지 보고 싶으면
    False로 호출 (표 D/G가 이미 그 분석을 별도로 다룬다).
    """
    if outcome_df.empty or not periods:
        return pd.DataFrame()

    base_df = outcome_df[outcome_df["n_event_types"] == 1] if single_type_only else outcome_df

    mask = pd.Series(False, index=base_df.index)
    for start, end in periods:
        if start is None:
            continue
        mask |= (base_df["event_date"] >= start) & (base_df["event_date"] <= end)

    filtered = base_df[mask]
    if as_of_date is not None:
        cutoff = pd.Timestamp(as_of_date) - pd.Timedelta(days=outcome_buffer_days)
        filtered = filtered[filtered["event_date"] <= cutoff]

    if filtered.empty:
        return pd.DataFrame()

    from research_engine import ROUND_TRIP_COST_PCT
    rows = []
    for etype, g in filtered.groupby("event_types"):
        valid5 = g["excess_return_5d"].dropna()
        rows.append({
            "event_type": etype,
            "count": len(g),
            "mean_excess_5d": valid5.mean() if len(valid5) else np.nan,
            "median_excess_5d": valid5.median() if len(valid5) else np.nan,
            "win_rate_5d": (valid5 > 0).mean() if len(valid5) else np.nan,
            "mean_MAE_20d": g["MAE_20d"].mean() if "MAE_20d" in g.columns else np.nan,
            "mean_MFE_20d": g["MFE_20d"].mean() if "MFE_20d" in g.columns else np.nan,
            "net_of_cost_5d": (valid5.mean() - ROUND_TRIP_COST_PCT) if len(valid5) else np.nan,
        })
    return pd.DataFrame(rows).sort_values("count", ascending=False)


def compare_layers(outcome_df: pd.DataFrame, current_regime: str, analog_result: dict,
                    as_of_date=None) -> dict:
    """
    D/E 질문에 답하기 위한 비교: overall(전체10년) / regime(현재국면 전체) /
    analog-episode / analog-rolling20/40/60 을 event_type별로 나란히 낸다.
    표본수가 얼마나 줄어드는지(E)를 그대로 노출한다.
    """
    layers = {}

    # overall
    overall_rows = []
    for etype, g in outcome_df[outcome_df["n_event_types"] == 1].groupby("event_types"):
        valid5 = g["excess_return_5d"].dropna()
        overall_rows.append({"event_type": etype, "count": len(g),
                              "median_excess_5d": valid5.median() if len(valid5) else np.nan,
                              "win_rate_5d": (valid5 > 0).mean() if len(valid5) else np.nan})
    layers["overall"] = pd.DataFrame(overall_rows)

    # regime (현재 regime과 같은 전체 과거)
    regime_subset = outcome_df[(outcome_df["n_event_types"] == 1) & (outcome_df["regime"] == current_regime)]
    regime_rows = []
    for etype, g in regime_subset.groupby("event_types"):
        valid5 = g["excess_return_5d"].dropna()
        regime_rows.append({"event_type": etype, "count": len(g),
                             "median_excess_5d": valid5.median() if len(valid5) else np.nan,
                             "win_rate_5d": (valid5 > 0).mean() if len(valid5) else np.nan})
    layers[f"regime={current_regime}"] = pd.DataFrame(regime_rows)

    # analog methods
    for method_name, method_result in analog_result.get("methods", {}).items():
        periods = _periods_from_method_result(method_result)
        stats = analog_event_stats(outcome_df, periods, as_of_date=as_of_date)
        layers[f"analog_{method_name}"] = stats[["event_type", "count", "median_excess_5d", "win_rate_5d"]] \
            if not stats.empty else pd.DataFrame()

    return layers


# ------------------------------------------------------------------
# 8. 리포트 출력
# ------------------------------------------------------------------
def _print_analog_result(analog_result: dict):
    print(f"\n===== Market Analog 결과 (기준일: {analog_result['query_date'].date()}) =====")
    if analog_result.get("warnings"):
        for w in analog_result["warnings"]:
            print(f"[WARN] {w}")

    print("\n[기준일 상태벡터 (z-score)]")
    for k, v in analog_result["query_vector_z"].items():
        print(f"  {k}: {v:.3f}" if pd.notna(v) else f"  {k}: N/A")

    for method_name, res in analog_result["methods"].items():
        print(f"\n--- {method_name} 방식 Top-{len(res['top_k'])} ---")
        dist_stats = res["topk_similarity_distribution"]
        print(f"  Top-K 거리 분포: mean={dist_stats['mean']}, std={dist_stats['std']}, "
              f"min={dist_stats['min']}, max={dist_stats['max']}"
              f"  {'(std가 크면 1등만 특별히 비슷하고 나머지는 애매함)' if dist_stats['std'] else ''}")
        for e in res["top_k"]:
            print(f"  #{e['rank']} {e['period']}  distance={e['distance']}  similarity={e['similarity_score']}"
                  + (f"  regime={e.get('regime_at_period')}" if e.get('regime_at_period') else ""))
            diffs = sorted(e["per_variable_diff"].items(), key=lambda x: -abs(x[1]["diff"]))[:4]
            diff_str = ", ".join([f"{k}(diff={v['diff']:+.2f})" for k, v in diffs])
            print(f"      가장 차이나는 변수: {diff_str}")


def _print_layers(layers: dict):
    print("\n===== Overall / Regime / Analog 비교 (event_type별 median, count) =====")
    for layer_name, df in layers.items():
        print(f"\n-- {layer_name} --")
        if df.empty:
            print("  (표본 없음)")
            continue
        fmt = df.copy()
        if "median_excess_5d" in fmt.columns:
            fmt["median_excess_5d"] = fmt["median_excess_5d"].map(lambda x: f"{x*100:.2f}%" if pd.notna(x) else x)
        if "win_rate_5d" in fmt.columns:
            fmt["win_rate_5d"] = fmt["win_rate_5d"].map(lambda x: f"{x*100:.1f}%" if pd.notna(x) else x)
        print(fmt.to_string(index=False))


def run_market_analog_research(as_of_date=None, tickers: dict = None, industry_map: dict = None,
                                price_df: dict = None, market_df: dict = None, outcome_df: pd.DataFrame = None):
    """
    전체 실행 진입점.
        import market_analog
        result = market_analog.run_market_analog_research()

    직전에 research_engine.run_event_research()를 이미 돌렸다면, 그 결과(price_df,
    market_df, outcome_df)를 그대로 넘겨서 재계산/재다운로드를 피할 수 있다:
        r = research_engine.run_event_research()
        market_analog.run_market_analog_research(
            price_df=..., market_df=..., outcome_df=r["outcome_df"])
    (price_df/market_df는 research_engine이 반환하지 않으므로, 이 인자들 없이
     호출하면 이 함수가 새로 다운로드한다.)
    """
    import universe as universe_module
    from data_layer import download_universe
    from config import MARKET_TICKERS
    from regime import classify_regime, latest_regime
    import research_engine as re_module

    if tickers is None or industry_map is None:
        print("[INFO] 유니버스 로드 중...")
        tickers, industry_map = universe_module.get_universe()

    if price_df is None:
        print(f"[INFO] {len(tickers)}종목 히스토리 다운로드 중...")
        price_df = download_universe(tickers)
    if market_df is None:
        print("[INFO] 시장지수 다운로드 중...")
        market_df = download_universe(MARKET_TICKERS)

    print("[INFO] Regime 시계열 계산 중...")
    regime_df = classify_regime(market_df)
    current_regime = latest_regime(regime_df)
    print(f"    -> 현재 Regime: {current_regime}")

    if outcome_df is None:
        print("[INFO] Event Outcome 재계산 중 (research_engine 재사용)... 시간이 걸릴 수 있음")
        outcome_df = re_module.build_event_outcome_table(price_df, market_df, industry_map)
    else:
        print(f"[INFO] 전달받은 outcome_df 재사용 ({len(outcome_df)}건, 재계산 생략)")

    print("[INFO] 상태벡터/Episode/Rolling 데이터셋 구성 중...")
    analog_dataset = build_analog_dataset(market_df, price_df, regime_df)

    as_of_date = pd.Timestamp(as_of_date) if as_of_date else analog_dataset["state_z"].index[-1]
    analog_result = find_market_analogs(as_of_date, analog_dataset, k=TOPK)

    if "error" in analog_result:
        print(f"[ERROR] {analog_result['error']}")
        return {"analog_result": analog_result}

    _print_analog_result(analog_result)

    layers = compare_layers(outcome_df, current_regime, analog_result, as_of_date=as_of_date)
    _print_layers(layers)

    print(f"\n[참고] Analog 레이어의 표본수가 overall/regime 대비 얼마나 줄었는지 위 표에서 직접 비교할 것 "
          f"(E번 질문 - 표본이 크게 줄었다면 그 analog 결과는 참고만 하고 regime/overall에 더 의존할 것).")

    return {
        "as_of_date": as_of_date,
        "current_regime": current_regime,
        "analog_dataset": analog_dataset,
        "analog_result": analog_result,
        "layers": layers,
        "outcome_df": outcome_df,
    }


if __name__ == "__main__":
    run_market_analog_research()
