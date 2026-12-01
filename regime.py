"""
regime.py
=========
Market Regime 판별 (Bull / Neutral / Bear / High Volatility).

주의: 아래 규칙은 "시작점"으로 삼을 수 있는 단순 rule-based 분류다.
      문서의 Phase 5~6 (regime별 전략 성과분석, 과거 유사구간 비교)은
      여기에 없다. 이 모듈은 그 분석을 하기 전 뼈대일 뿐이며,
      실제 regime 정의(임계값)는 반드시 과거 데이터로 검증 후 확정할 것.
"""

import pandas as pd


def classify_regime(market_df: dict) -> pd.DataFrame:
    """
    market_df: {"^KS11": df, "^VIX": df, ...} 형태 (config.MARKET_TICKERS 기준)
    반환: index=date, columns=["trend", "volatility", "regime"]
    """
    kospi = market_df.get("^KS11", pd.DataFrame())
    vix = market_df.get("^VIX", pd.DataFrame())

    if kospi.empty or "Close" not in kospi.columns:
        return pd.DataFrame()

    close = kospi["Close"]
    ma60 = close.rolling(60).mean()
    ma200 = close.rolling(200).mean()
    ret20 = close.pct_change(20)

    result = pd.DataFrame(index=close.index)
    # 추세: 종가가 60/200일선 위인지 (baseline 규칙, TODO-검증)
    result["trend"] = "neutral"
    result.loc[(close > ma60) & (close > ma200) & (ret20 > 0), "trend"] = "bull"
    result.loc[(close < ma60) & (close < ma200) & (ret20 < 0), "trend"] = "bear"

    # 변동성: VIX 절대 수준 기준 (baseline, TODO-검증 - 국내 변동성 지수로 대체 검토 필요)
    if not vix.empty and "Close" in vix.columns:
        vix_close = vix["Close"].reindex(result.index).ffill()
        result["volatility"] = "normal"
        result.loc[vix_close > 25, "volatility"] = "high"   # TODO-검증
        result.loc[vix_close < 15, "volatility"] = "low"    # TODO-검증
    else:
        result["volatility"] = "unknown"

    # 최종 regime 라벨
    def label(row):
        if row["volatility"] == "high":
            return "high_volatility"
        return row["trend"]

    result["regime"] = result.apply(label, axis=1)
    return result


def latest_regime(regime_df: pd.DataFrame) -> str:
    if regime_df.empty:
        return "unknown"
    return regime_df["regime"].iloc[-1]


# baseline 전략 비중 매핑 (TODO-검증: Phase 5~7 분석 결과로 교체)
REGIME_STRATEGY_WEIGHTS = {
    "bull": {"momentum": 0.40, "reversal": 0.10, "low_vol": 0.15, "industry_momentum": 0.35},
    "neutral": {"momentum": 0.25, "reversal": 0.25, "low_vol": 0.25, "industry_momentum": 0.25},
    "bear": {"momentum": 0.10, "reversal": 0.15, "low_vol": 0.50, "industry_momentum": 0.25},
    "high_volatility": {"momentum": 0.10, "reversal": 0.10, "low_vol": 0.60, "industry_momentum": 0.20},
    "unknown": {"momentum": 0.25, "reversal": 0.25, "low_vol": 0.25, "industry_momentum": 0.25},
}


def get_strategy_weights(regime: str) -> dict:
    return REGIME_STRATEGY_WEIGHTS.get(regime, REGIME_STRATEGY_WEIGHTS["unknown"])
