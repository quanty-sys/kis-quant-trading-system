"""
events.py
=========
Event Detection -> Validation -> Quality Score -> Cluster.

핵심 원칙: "이벤트 발생 = 매수 신호가 아니다."
탐지된 이벤트는 반드시 검증 레이어를 통과해야 Quality Score가 매겨지고,
그 점수에 따라 Strong/Medium/Watch/Ignore로 분류된다.

[Stage 1 버그 수정 내역]
1) Quality Score: 기존 `100 // 3`(정수나눗셈) 때문에 3개 조건을 다 만족해도
   99점, 게다가 이벤트 유형에 따라 breakout_confirmation이 아예 적용 안 되는
   경우도 있어 사실상 최대 66점에 갇혀 EVENT_QUALITY_BANDS["strong"]=80에
   영원히 도달 못 하는 구조였다. -> "적용 가능한 항목 중 몇 개를 통과했는가"의
   백분율로 재계산 (100 * true_count / applicable_count). 항목별 가중치는
   여전히 동일배점 baseline이다 (Stage 3에서 Event Research 결과로 교체 예정 -
   지금 단계에서 가중치 재설계까지 하지 않는다, 사용자 지시사항 반영).
2) price_confirmation: 기존 `ret_today > 0`은 이벤트 방향(상승형/하락형)을
   무시했다. -> 이벤트 유형별 기대 방향에 맞춰 확인하도록 수정.
3) breakout_confirmation: 기존 `"breakout" in triggered`는 "돌파가 감지되면
   돌파가 확인된다"는 항진명제(버그)였다. -> 돌파 당일 거래량이 평소보다
   높았는가(거래량 동반 여부)라는, 독립적이고 단일한 신호로 교체했다.
   여러 조건을 한꺼번에 AND로 묶어 "이래야 진짜 돌파다"라고 지금 확정하지
   않는다 (사용자 지시사항 1번) - 이건 Stage 2 Event Research Engine이
   "거래량 동반 여부가 실제로 돌파의 조건부 성과를 개선하는가"를 검증한
   뒤에 결정할 문제다.
"""

import pandas as pd
import numpy as np
from config import EVENT_PARAMS, EVENT_QUALITY_BANDS

# 이벤트 유형별 "기대 방향". positive=상승 확인, negative=하락 확인,
# rebound는 급락 이후 반등 자체가 정의이므로 별도 취급.
EVENT_DIRECTION = {
    "volume_spike": None,          # 방향성이 없는 이벤트 - price_confirmation 적용 안 함
    "breakout": "positive",
    "price_shock": None,           # 상승/하락 어느 쪽이든 "충격"이므로 실제 부호로 판단 (아래 참고)
    "sharp_drop_rebound": "positive",  # 반등 자체가 상승이므로 positive와 동일 취급
}


def detect_volume_spike(df: pd.DataFrame, ratio: float = None) -> pd.Series:
    """거래량이 20일 평균 대비 ratio배 이상인 날을 True로 표시."""
    ratio = ratio or EVENT_PARAMS["volume_spike_ratio"]
    if df.empty or "Volume" not in df.columns:
        return pd.Series(dtype=bool)
    avg_vol = df["Volume"].rolling(20).mean()
    return df["Volume"] > (avg_vol * ratio)


def detect_price_shock(df: pd.DataFrame, z_threshold: float = None) -> pd.Series:
    """평소 변동성(20일) 대비 오늘 수익률이 비정상적으로 큰 날 (volatility-adjusted).
    상승/하락 방향 무관하게 |z|로 탐지 - 방향은 validate_event에서 실제 부호로 판단."""
    z_threshold = z_threshold or EVENT_PARAMS["price_shock_z"]
    if df.empty or "Close" not in df.columns:
        return pd.Series(dtype=bool)
    ret = df["Close"].pct_change()
    vol = ret.rolling(20).std()
    z = ret / vol
    return z.abs() > z_threshold


def detect_breakout(df: pd.DataFrame, lookback: int = None) -> pd.Series:
    """lookback일(기본 252, 52주) 신고가를 종가로 돌파한 날."""
    lookback = lookback or EVENT_PARAMS["breakout_lookback"]
    if df.empty or "Close" not in df.columns:
        return pd.Series(dtype=bool)
    rolling_high = df["Close"].rolling(lookback).max().shift(1)
    return df["Close"] > rolling_high


def breakout_reference_price(df: pd.DataFrame, idx: int, lookback: int = None) -> float:
    """
    idx 시점에 돌파 이벤트가 발생했다면, 그 "돌파 기준가"(직전 lookback일 신고가)를 반환.
    포지션 진입 시 저장해뒀다가, 나중에 재검증 시점에 "이 가격 밑으로 다시 떨어졌는가"
    (breakout failure)를 판단하는 데 쓴다 (position_manager.py).
    """
    lookback = lookback or EVENT_PARAMS["breakout_lookback"]
    if df.empty or "Close" not in df.columns or idx < 1:
        return None
    window = df["Close"].iloc[max(0, idx - lookback):idx]
    if window.empty:
        return None
    return float(window.max())


def detect_sharp_drop_rebound(df: pd.DataFrame) -> pd.Series:
    """최근 급락 후 반등: (t-1 수익률 < drop 임계) and (t 수익률 > rebound 임계)."""
    if df.empty or "Close" not in df.columns:
        return pd.Series(dtype=bool)
    ret = df["Close"].pct_change()
    drop = ret.shift(1) < EVENT_PARAMS["sharp_drop_pct"]
    rebound = ret > EVENT_PARAMS["rebound_pct"]
    return drop & rebound


def validate_event(df: pd.DataFrame, market_df: pd.DataFrame, event_date_idx: int, triggered: list) -> dict:
    """
    Event Validation Layer. 단일 이벤트 발생 시점(event_date_idx)에 대해
    Persistence / Price Confirmation(방향인지) / Relative Strength /
    Volume Confirmation(돌파 시 거래량 동반) 을 점검한다.

    각 항목은 "그 항목이 이 이벤트 유형에 적용 가능한가"를 별도로 표시해서
    (`_applicable` 접미사) compute_event_quality_score가 적용 가능한 항목
    중에서만 점수를 계산하게 한다 - 이벤트 유형마다 검증 가능한 항목 수가
    다르기 때문 (예: volume_spike 단독 발생 시엔 breakout 관련 검증이 적용
    불가능).

    반환: 각 항목의 통과 여부(bool)를 담은 dict. persistence는 진입 후
          사후평가용으로만 쓰고 진입 시점 신호(quality_score)에는 넣지 않는다.
    """
    result = {
        "price_confirmation": None, "price_confirmation_applicable": False,
        "relative_strength": None, "relative_strength_applicable": True,
        "volume_confirmation": None, "volume_confirmation_applicable": False,
        "persistence": None,  # 진입 후 평가용, 신호 생성에는 미사용
    }
    if df.empty or event_date_idx >= len(df) or event_date_idx < 1:
        return result

    close = df["Close"]
    ret_today = close.pct_change().iloc[event_date_idx]

    # ① Price Confirmation - 이벤트 방향에 맞춰 확인 (버그 수정 지점)
    #    volume_spike처럼 방향이 없는 이벤트는 price_confirmation을 아예 적용하지 않는다.
    directions = [EVENT_DIRECTION.get(t) for t in triggered]
    if "price_shock" in triggered:
        # price_shock은 실제로 발생한 부호(상승충격/하락충격)에 맞춰 그 방향을 확인한다.
        expected = "positive" if ret_today > 0 else "negative"
    else:
        non_none = [d for d in directions if d is not None]
        expected = non_none[0] if non_none else None

    if expected == "positive":
        result["price_confirmation"] = bool(ret_today > 0)
        result["price_confirmation_applicable"] = True
    elif expected == "negative":
        result["price_confirmation"] = bool(ret_today < 0)
        result["price_confirmation_applicable"] = True
    # expected is None (예: volume_spike 단독) -> 적용 안 함, None 유지

    # ② Relative Strength: 시장 대비 초과수익이 있는가 (모든 이벤트에 적용 가능)
    if not market_df.empty and "Close" in market_df.columns:
        market_ret = market_df["Close"].pct_change().reindex(close.index).iloc[event_date_idx]
        result["relative_strength"] = bool(ret_today > market_ret)
    else:
        result["relative_strength_applicable"] = False

    # ③ Volume Confirmation: breakout이 거래량 동반했는가 (독립적인 단일 신호,
    #    "이래야 진짜 돌파"라고 AND로 묶어 정의하지 않음 - Stage 2에서 유의미성 검증 예정)
    if "breakout" in triggered and "Volume" in df.columns:
        avg_vol = df["Volume"].rolling(20).mean().iloc[event_date_idx]
        today_vol = df["Volume"].iloc[event_date_idx]
        if avg_vol and avg_vol > 0:
            result["volume_confirmation"] = bool(today_vol > avg_vol)
            result["volume_confirmation_applicable"] = True

    # ④ Persistence (참고용 - 진입 후 사후평가에만 사용, 매수 판단에는 쓰지 않음)
    if event_date_idx + 3 < len(df):
        future_ret = close.pct_change(3).iloc[event_date_idx + 3]
        result["persistence"] = bool(future_ret > 0)

    return result


def compute_event_quality_score(flags: dict) -> int:
    """
    Event Quality Score = 적용 가능한 검증 항목 중 통과한 비율 (0~100).
    [Stage 1] 정수나눗셈 버그만 수정 (100*true/applicable). 항목별 가중치를
    실제 미래수익률 설명력 기반으로 바꾸는 재설계는 Stage 3(Event Research
    Engine 결과 확인 후)로 미룬다 - 지금은 동일가중 baseline 유지.
    """
    applicable_keys = [k for k in flags if k.endswith("_applicable") and flags[k]]
    checks = [k.replace("_applicable", "") for k in applicable_keys]
    if not checks:
        return 0
    passed = sum(1 for c in checks if bool(flags.get(c)) is True)
    return round(100 * passed / len(checks))


def classify_quality(score: int) -> str:
    if score >= EVENT_QUALITY_BANDS["strong"]:
        return "Strong"
    if score >= EVENT_QUALITY_BANDS["medium"]:
        return "Medium"
    if score >= EVENT_QUALITY_BANDS["watch"]:
        return "Watch"
    return "Ignore"


def scan_events_for_ticker(ticker: str, df: pd.DataFrame, market_df: pd.DataFrame) -> list:
    """
    한 종목에 대해 최신 시점 기준 이벤트를 스캔하고, 검증 + quality score까지 계산해서
    이벤트 dict 리스트로 반환한다. (하나 이상의 이벤트가 동시에 발생하면 cluster로 묶는다)
    """
    if df.empty or len(df) < 60:
        return []

    vol_spike = detect_volume_spike(df)
    price_shock = detect_price_shock(df)
    breakout = detect_breakout(df)
    drop_rebound = detect_sharp_drop_rebound(df)

    last_idx = len(df) - 1
    triggered = []
    if vol_spike.iloc[last_idx]:
        triggered.append("volume_spike")
    if price_shock.iloc[last_idx]:
        triggered.append("price_shock")
    if breakout.iloc[last_idx]:
        triggered.append("breakout")
    if drop_rebound.iloc[last_idx]:
        triggered.append("sharp_drop_rebound")

    if not triggered:
        return []

    flags = validate_event(df, market_df, last_idx, triggered)
    score = compute_event_quality_score(flags)
    quality = classify_quality(score)

    return [{
        "ticker": ticker,
        "date": df.index[last_idx],
        "event_types": triggered,       # Event Cluster: 여러 타입이 동시에 뜨면 리스트에 다 들어감
        "validation": flags,
        "quality_score": score,
        "quality_label": quality,
        "volume_ratio": float(df["Volume"].iloc[last_idx] / df["Volume"].rolling(20).mean().iloc[last_idx])
                        if "Volume" in df.columns else None,
        "breakout_price": breakout_reference_price(df, last_idx) if "breakout" in triggered else None,
    }]


def scan_all_events(price_df: dict, market_df: pd.DataFrame) -> list:
    """전체 유니버스에 대해 이벤트 스캔."""
    all_events = []
    for ticker, df in price_df.items():
        events = scan_events_for_ticker(ticker, df, market_df)
        all_events.extend(events)
    return all_events
