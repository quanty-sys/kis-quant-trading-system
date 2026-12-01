"""
etf_overlay.py
==============
ETF / 현금 Overlay - 변동성 타겟팅(Volatility Targeting) 공식 기반.

핵심 아이디어 (config.py 설명 참고):
    overlay_weight = clip(1 - VOL_TARGET_ANNUAL / realized_vol_annual, 0, MAX_ETF_OVERLAY_WEIGHT)

    최근 실현변동성이 목표보다 낮으면(잔잔한 장) overlay=0 -> 종목에 100% 집중.
    실현변동성이 목표의 2배면 overlay=50% -> 절반을 ETF/현금으로 방어.
    이건 "국면표"가 아니라 매번 실제 시장 데이터(KOSPI 최근 변동성)로 다시
    계산되는 공식이라, "ETF 비중을 시장 상황과 무관하게 고정하지 않는다"는
    요구사항을 구조적으로 만족한다.

    티커 선택(정방향 KODEX200 vs 인버스)만 regime(추세 방향)을 따르고,
    "얼마나"는 항상 이 변동성 공식이 결정한다.
"""

import numpy as np
import pandas as pd

from config import VOL_TARGET_ANNUAL, VOL_LOOKBACK_DAYS, MAX_ETF_OVERLAY_WEIGHT, ETF_OVERLAY_TICKER_BY_REGIME


def compute_realized_vol_annual(price_df: pd.DataFrame, lookback: int = None) -> float:
    """price_df(단일 종목/지수 OHLCV)의 최근 lookback일 일별수익률 변동성을 연환산."""
    lookback = lookback or VOL_LOOKBACK_DAYS
    if price_df is None or price_df.empty or "Close" not in price_df.columns or len(price_df) < lookback + 1:
        return np.nan
    daily_ret = price_df["Close"].pct_change().dropna().tail(lookback)
    if len(daily_ret) < 5:
        return np.nan
    return float(daily_ret.std() * np.sqrt(252))


def compute_etf_overlay_weight(regime: str, realized_vol_annual: float) -> dict:
    """
    반환: {"ticker": ETF코드(또는 None=현금), "weight": 0~MAX_ETF_OVERLAY_WEIGHT, "realized_vol": ...}
    realized_vol_annual이 계산 불가(NaN)면 안전하게 "TODO-검증 fallback"으로
    MAX_ETF_OVERLAY_WEIGHT의 절반을 방어적으로 잡는다 (데이터 부족 시 과신하지 않기 위함).
    """
    ticker = ETF_OVERLAY_TICKER_BY_REGIME.get(regime, ETF_OVERLAY_TICKER_BY_REGIME["unknown"])

    if realized_vol_annual is None or np.isnan(realized_vol_annual) or realized_vol_annual <= 0:
        return {"ticker": ticker, "weight": MAX_ETF_OVERLAY_WEIGHT / 2, "realized_vol": None}

    raw_weight = 1 - (VOL_TARGET_ANNUAL / realized_vol_annual)
    weight = float(np.clip(raw_weight, 0.0, MAX_ETF_OVERLAY_WEIGHT))
    return {"ticker": ticker, "weight": weight, "realized_vol": realized_vol_annual}


def apply_etf_overlay(stock_target_weights: dict, regime: str, kospi_df: pd.DataFrame) -> dict:
    """
    factors/portfolio가 만든 "종목만의" 목표비중(합계 1.0)에 변동성타겟팅
    ETF/현금 오버레이를 얹어서 최종 목표비중을 만든다.

    overlay_weight 만큼을 떼어내서 ETF(또는 현금)에 배정하고, 나머지를
    기존 종목 비중에 비례 배분한다. ticker가 None이면 현금 - order_engine이
    "매수하지 않고 남겨둘 금액"으로 자동 해석한다 (target_weights 합이 1.0
    미만이 되는 것이 정상).
    """
    realized_vol = compute_realized_vol_annual(kospi_df)
    overlay = compute_etf_overlay_weight(regime, realized_vol)
    overlay_weight = overlay["weight"]
    overlay_ticker = overlay["ticker"]

    if overlay_weight <= 0 or not stock_target_weights:
        return dict(stock_target_weights), overlay

    scaled = {t: w * (1 - overlay_weight) for t, w in stock_target_weights.items()}
    if overlay_ticker:
        scaled[overlay_ticker] = scaled.get(overlay_ticker, 0.0) + overlay_weight
    return scaled, overlay


# ------------------------------------------------------------------
# 검증용: 이 공식의 target_vol/lookback이 실제로 나았는지 사후 확인
# ------------------------------------------------------------------
def _max_drawdown(cum_returns: pd.Series) -> float:
    running_max = cum_returns.cummax()
    return (cum_returns / running_max - 1).min()


def validate_vol_targeting_historically(
    stock_portfolio_returns: pd.Series,
    etf_returns: pd.Series,
    realized_vol_series: pd.Series,
    candidate_targets: list = None,
) -> pd.DataFrame:
    """
    VOL_TARGET_ANNUAL 후보값별로, 실제로 과거에 이 공식을 적용했다면
    (연환산수익률/변동성/MDD/Sharpe근사)가 어땠을지 비교한다.

    stock_portfolio_returns/etf_returns: 일별 수익률 시계열 (같은 index)
    realized_vol_series: 같은 index의 "그 시점까지의" 실현변동성 시계열
                         (look-ahead bias 방지를 위해 반드시 과거 데이터로만 계산된 값이어야 함)
    """
    if candidate_targets is None:
        candidate_targets = [0.15, 0.20, 0.25, 0.30, 0.35]

    rows = []
    idx = stock_portfolio_returns.index.intersection(etf_returns.index).intersection(realized_vol_series.index)
    stock_ret = stock_portfolio_returns.loc[idx]
    etf_ret = etf_returns.loc[idx]
    rvol = realized_vol_series.loc[idx]

    for target in candidate_targets:
        overlay_w = (1 - target / rvol).clip(lower=0, upper=MAX_ETF_OVERLAY_WEIGHT)
        blended = stock_ret * (1 - overlay_w) + etf_ret * overlay_w
        cum = (1 + blended).cumprod()
        ann_return = cum.iloc[-1] ** (252 / len(blended)) - 1 if len(blended) > 0 else np.nan
        ann_vol = blended.std() * np.sqrt(252)
        mdd = _max_drawdown(cum)
        sharpe = ann_return / ann_vol if ann_vol else np.nan
        rows.append({
            "vol_target": target,
            "ann_return": round(ann_return, 4) if pd.notna(ann_return) else None,
            "ann_vol": round(ann_vol, 4) if pd.notna(ann_vol) else None,
            "mdd": round(mdd, 4) if pd.notna(mdd) else None,
            "sharpe_approx": round(sharpe, 3) if pd.notna(sharpe) else None,
            "avg_overlay_weight": round(overlay_w.mean(), 3),
        })
    return pd.DataFrame(rows)
