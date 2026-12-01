"""
factors.py
==========
Momentum / Reversal / Low Volatility / Industry Momentum Factor 계산.

Momentum은 Jegadeesh & Titman (1993) 방식: 최근 MOMENTUM_SKIP_DAYS(~1개월)를
제외한 뒤 MOMENTUM_FORMATION_WINDOWS(3/6/9/12개월) 각각의 누적수익률을 평균한다.
최근 1개월을 포함하면 단기반전 효과가 섞여 모멘텀 신호가 오염된다는 것이
후속연구들의 공통된 결론이라 skip은 필수로 넣는다 (config.py 주석 참고).

각 Factor는 종목 간 percentile ranking으로 스케일을 통일한 뒤,
config.FACTOR_WEIGHTS_BASELINE 으로 합산한다.
"""

import pandas as pd
import numpy as np
from config import (
    MOMENTUM_SKIP_DAYS, MOMENTUM_FORMATION_WINDOWS, REVERSAL_WINDOW,
    LOWVOL_WINDOW, FACTOR_WEIGHTS_BASELINE,
)


def compute_momentum(price_df: dict) -> pd.DataFrame:
    """
    price_df: {ticker: OHLCV DataFrame}
    반환: index=date, columns=ticker, value=momentum raw score.

    각 formation window(J개월, 거래일 환산)에 대해 "skip일 전 시점 기준으로"
    누적수익률을 계산한다: ret_J = Close.shift(skip) / Close.shift(skip+J) - 1
    (= t-skip-J 시점부터 t-skip 시점까지의 수익률. 가장 최근 skip일은 제외됨)
    """
    scores = {}
    for ticker, df in price_df.items():
        if df.empty or "Close" not in df.columns:
            continue
        close = df["Close"]
        window_returns = []
        for j in MOMENTUM_FORMATION_WINDOWS:
            shifted_now = close.shift(MOMENTUM_SKIP_DAYS)
            shifted_past = close.shift(MOMENTUM_SKIP_DAYS + j)
            window_returns.append(shifted_now / shifted_past - 1)
        scores[ticker] = pd.concat(window_returns, axis=1).mean(axis=1)
    return pd.DataFrame(scores)


def compute_reversal(price_df: dict) -> pd.DataFrame:
    """최근 REVERSAL_WINDOW일 수익률의 반대 부호를 reversal raw score로 사용."""
    scores = {}
    for ticker, df in price_df.items():
        if df.empty or "Close" not in df.columns:
            continue
        scores[ticker] = -df["Close"].pct_change(REVERSAL_WINDOW)
    return pd.DataFrame(scores)


def compute_low_vol(price_df: dict) -> pd.DataFrame:
    """LOWVOL_WINDOW일 변동성의 역수를 low-vol raw score로 사용 (변동성 낮을수록 높은 점수)."""
    scores = {}
    for ticker, df in price_df.items():
        if df.empty or "Close" not in df.columns:
            continue
        vol = df["Close"].pct_change().rolling(LOWVOL_WINDOW).std()
        scores[ticker] = -vol  # 변동성이 낮을수록 score가 높도록 부호 반전
    return pd.DataFrame(scores)


def compute_industry_momentum(price_df: dict, industry_map: dict) -> pd.DataFrame:
    """
    industry_map: {ticker: industry_name}
    산업 평균 momentum을 계산해서 같은 산업 내 종목에 동일하게 부여한다.
    (개별 종목 momentum과는 별개의 factor)
    """
    momentum = compute_momentum(price_df)
    if momentum.empty:
        return momentum

    industries = pd.Series(industry_map)
    industry_avg = {}
    for industry in industries.unique():
        tickers_in_industry = industries[industries == industry].index
        cols = [t for t in tickers_in_industry if t in momentum.columns]
        if cols:
            industry_avg[industry] = momentum[cols].mean(axis=1)

    columns = {}
    for ticker, industry in industry_map.items():
        if industry in industry_avg:
            columns[ticker] = industry_avg[industry]
    result = pd.DataFrame(columns, index=momentum.index)
    return result


def percentile_rank(raw_score_df: pd.DataFrame) -> pd.DataFrame:
    """일자별로 종목 간 percentile rank (0~1)로 변환. 단위가 다른 factor를 비교 가능하게 만든다."""
    return raw_score_df.rank(axis=1, pct=True)


def compute_factor_score(price_df: dict, industry_map: dict, weights: dict = None) -> pd.DataFrame:
    """
    4개 factor를 각각 percentile rank로 변환한 뒤 weights로 합산.
    weights=None이면 config.FACTOR_WEIGHTS_BASELINE(현재는 equal weight) 사용.

    반환: index=date, columns=ticker, value=종합 factor score (0~1에 가까울수록 상위)
    """
    weights = weights or FACTOR_WEIGHTS_BASELINE

    momentum_rank = percentile_rank(compute_momentum(price_df))
    reversal_rank = percentile_rank(compute_reversal(price_df))
    lowvol_rank = percentile_rank(compute_low_vol(price_df))
    industry_rank = percentile_rank(compute_industry_momentum(price_df, industry_map))

    combined = (
        momentum_rank.reindex_like(momentum_rank) * weights["momentum"]
        + reversal_rank.reindex_like(momentum_rank) * weights["reversal"]
        + lowvol_rank.reindex_like(momentum_rank) * weights["low_vol"]
        + industry_rank.reindex_like(momentum_rank) * weights["industry_momentum"]
    )
    return combined


def latest_ranking(factor_score_df: pd.DataFrame, ticker_names: dict, top_n: int = 10) -> pd.DataFrame:
    """가장 최근 날짜 기준 factor score 상위 top_n 종목 랭킹표."""
    if factor_score_df.empty:
        return pd.DataFrame()
    latest = factor_score_df.iloc[-1].dropna().sort_values(ascending=False).head(top_n)
    return pd.DataFrame({
        "ticker": latest.index,
        "name": [ticker_names.get(t, t) for t in latest.index],
        "factor_score": latest.values,
    })
