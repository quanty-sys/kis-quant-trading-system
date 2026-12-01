"""
position_manager.py
====================
Event Position 생애주기 관리 (Stage 4).

Factor Rebalance != Event Exit != Risk Exit 를 구조적으로 분리한다.
- Factor Rebalance: portfolio.build_target_weights()가 하루 1번, 팩터 랭킹
  기준으로 판단 (이 파일과 무관, 기존 로직 그대로).
- Event Exit(Strategy Exit): "이 종목을 산 이유(이벤트)가 아직 유효한가"를
  이 파일이 판단.
- Risk Exit: 수익률과 무관하게 "위험해서" 줄이는 것도 이 파일이 판단.

핵심 설계 원칙 (사용자 지시 반영):
    - expected_net_alpha < 0 을 그 자체로 SELL 신호로 쓰지 않는다. Exit Score를
      구성하는 "여러 입력 중 하나"로만 쓴다.
    - Stage 2 통계(MAE/percentile)를 그대로 손절선으로 확정하지 않는다.
      "현재 낙폭이 역사적 평균 악화 수준을 넘었는가" 같은 상대비교 입력으로만 쓴다.
    - Exit Score 계산 방식은 events.compute_event_quality_score와 동일한 원리
      (적용 가능한 체크 중 몇 %가 걸렸는가, 0~100)를 재사용한다 - 새 개념을
      만들지 않고 이미 검증된 패턴을 재사용.
    - 어떤 단일 변수도 그 자체로 SELL을 확정하지 않는다. 여러 체크의 비율로만 판단.
"""

import json
import os

import pandas as pd

from events import compute_event_quality_score, breakout_reference_price
from portfolio import expected_net_alpha, load_event_stats


# ------------------------------------------------------------------
# 저장소 (event_positions.json)
# ------------------------------------------------------------------
def load_event_positions(path: str = None) -> dict:
    from config import EVENT_POSITIONS_CACHE_PATH
    path = path or EVENT_POSITIONS_CACHE_PATH
    if not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_event_positions(positions: dict, path: str = None):
    from config import EVENT_POSITIONS_CACHE_PATH
    path = path or EVENT_POSITIONS_CACHE_PATH
    with open(path, "w", encoding="utf-8") as f:
        json.dump(positions, f, ensure_ascii=False, indent=2, default=str)


def record_entry(ticker: str, event_types: list, regime: str, entry_price: float,
                  breakout_price: float = None, realized_vol: float = None,
                  source: str = "event", approximate_entry: bool = False) -> dict:
    """
    신규 진입(BUY)할 때 호출 - 이벤트 매수뿐 아니라 [확장] 팩터 리밸런싱으로
    산 것도 여기 기록한다 ("안 좋아 보이면 탈출"이 이벤트 매수 종목에만
    적용되고 팩터 매수 종목엔 전혀 안 걸리던 빈틈을 메움). source="event"|
    "factor"로 구분해서 기록하되, 재검증 로직(evaluate_position)은 둘 다
    동일하게 돈다 - event_type이 "factor"면 그냥 event_regime_stats.json에
    해당 키가 없어서 그 항목(기대알파 악화 체크)만 자동으로 "적용불가"
    처리되고, 나머지 체크(상대강도상실/변동성급등/집중도초과/regime악화)는
    출처와 무관하게 똑같이 작동한다 - 새 로직을 안 만들고 기존 체크의
    "적용가능 여부" 메커니즘을 그대로 재사용한 것.

    approximate_entry=True는 "이미 보유 중이던 종목을 뒤늦게 추적 대상에
    편입"하는 경우에 쓴다 (진짜 매수시점/가격을 모르니 지금 가격을 근사치로
    기록 - 리스크 체크 중 낙폭 관련 항목은 부정확할 수 있음을 감안할 것).

    같은 종목에 재차 매수가 발생하는 경우, entry_price/date는 최초 진입
    기준을 유지하고 event_type만 갱신한다 (baseline, TODO-검증: 평균단가로
    갱신하는 방식이 더 정확할 수 있음).
    """
    positions = load_event_positions()
    net_alpha, _, _ = expected_net_alpha(event_types, regime)
    entry = positions.get(ticker, {})
    entry.setdefault("entry_date", str(pd.Timestamp.today().date()))
    entry.setdefault("entry_price", entry_price)
    entry["event_type"] = "+".join(sorted(event_types))
    entry["source"] = entry.get("source", source)  # 최초 진입 출처 유지 (event/factor)
    entry["approximate_entry"] = entry.get("approximate_entry", approximate_entry)
    entry["entry_regime"] = entry.get("entry_regime", regime)  # 최초 진입 regime 유지
    entry["last_event_regime"] = regime
    entry["entry_net_alpha"] = entry.get("entry_net_alpha", net_alpha)
    if breakout_price is not None:
        entry["breakout_price"] = breakout_price
    if realized_vol is not None:
        entry.setdefault("entry_realized_vol", realized_vol)
    positions[ticker] = entry
    save_event_positions(positions)
    return entry


def backfill_untracked_holdings(actual_weights: dict, current_qty: dict, price_lookup: dict,
                                 regime: str) -> list:
    """
    [확장] 이미 보유 중인데 추적 안 되던 종목(주로 팩터 리밸런싱으로 산 것,
    또는 대회 시작 시점에 이미 있던 것)을 뒤늦게 event_positions.json에
    편입시킨다. 진짜 매수시점/가격을 모르므로 "지금" 가격/regime을 근사
    entry로 기록한다 (approximate_entry=True로 표시 - 그래서 낙폭 관련
    체크는 오늘부터 계산되는 것이지 실제 매수 이후 전체 손익이 아님을
    구분할 수 있게 해둔다). 이걸 해야 Position Revalidation이 이 종목들도
    같이 봐준다 - 안 하면 팩터로 산 종목은 영원히 Exit/Risk 감시 밖에 남는다.
    """
    positions = load_event_positions()
    backfilled = []
    for ticker, weight in actual_weights.items():
        if weight <= 0 or ticker in positions:
            continue
        price = price_lookup.get(ticker)
        if not price:
            continue
        record_entry(ticker, ["factor"], regime, price, source="factor", approximate_entry=True)
        backfilled.append(ticker)
    return backfilled


def remove_position(ticker: str):
    positions = load_event_positions()
    if ticker in positions:
        del positions[ticker]
        save_event_positions(positions)


def _realized_vol_last(close: pd.Series, window: int = 20) -> float:
    if close is None or len(close) < window + 1:
        return None
    vol = close.pct_change().rolling(window).std().iloc[-1] * (252 ** 0.5)
    return float(vol) if pd.notna(vol) else None


# ------------------------------------------------------------------
# 재검증 판단
# ------------------------------------------------------------------
def evaluate_position(ticker: str, pos_info: dict, current_price: float, current_weight: float,
                       current_regime: str, ticker_df: pd.DataFrame, kospi_df: pd.DataFrame) -> dict:
    """
    한 포지션에 대해 Strategy Exit / Risk Exit 체크를 모두 수행하고 최종
    HOLD/REDUCE/SELL 판단 + 상세 사유를 반환한다.
    """
    from config import MAX_WEIGHT_PER_STOCK, EXIT_SELL_SCORE, EXIT_REDUCE_SCORE, VOLATILITY_SPIKE_MULTIPLE

    event_types = pos_info["event_type"].split("+")
    entry_price = pos_info.get("entry_price")

    # ---------------- Strategy Exit (매수 이유가 아직 유효한가) ----------------
    strat_flags = {}

    # (1) Breakout Failure - 진입 근거가 돌파였는데, 돌파선 아래로 다시 떨어졌는가
    if pos_info.get("breakout_price") is not None and current_price is not None:
        strat_flags["breakout_failure_applicable"] = True
        strat_flags["breakout_failure"] = bool(current_price < pos_info["breakout_price"])
    else:
        strat_flags["breakout_failure_applicable"] = False

    # (2) Regime 대비 기대값 악화 - 진입 당시 기대순알파보다 "지금" 기대순알파가 나빠졌는가
    #     (절대 0 미만이 아니라 "진입 시점 대비 상대적으로 나빠졌는가"로 판단)
    current_alpha, _, _ = expected_net_alpha(event_types, current_regime)
    entry_alpha = pos_info.get("entry_net_alpha")
    if current_alpha is not None and entry_alpha is not None:
        strat_flags["alpha_deteriorated_applicable"] = True
        strat_flags["alpha_deteriorated"] = bool(current_alpha < entry_alpha)
    else:
        strat_flags["alpha_deteriorated_applicable"] = False

    # (3) 상대강도 상실 - 최근 5거래일 누적수익률이 시장보다 못한가 (진입 근거였던
    #     relative_strength 재확인). [버그수정] 원래 "하루치" 수익률만 비교했는데,
    #     이건 노이즈에 너무 취약해서(하루 등락은 절반은 시장보다 못하는 게 정상)
    #     실전에서 거의 매번 걸리는 문제가 있었다. 5일 누적으로 바꿔 단기노이즈를 줄임.
    if ticker_df is not None and len(ticker_df) >= 6 and kospi_df is not None and len(kospi_df) >= 6:
        ret_recent = ticker_df["Close"].pct_change(5).iloc[-1]
        mkt_series = kospi_df["Close"].reindex(ticker_df.index).ffill()
        mkt_recent = mkt_series.pct_change(5).iloc[-1]
        if pd.notna(ret_recent) and pd.notna(mkt_recent):
            strat_flags["relative_strength_lost_applicable"] = True
            strat_flags["relative_strength_lost"] = bool(ret_recent < mkt_recent)
        else:
            strat_flags["relative_strength_lost_applicable"] = False
    else:
        strat_flags["relative_strength_lost_applicable"] = False

    strategy_score = compute_event_quality_score(strat_flags)

    # ---------------- Risk Exit (수익률과 무관하게 위험해서) ----------------
    risk_flags = {}

    # (1) 낙폭이 이 이벤트유형의 "역사적 평균 악화 수준"(MAE)을 넘었는가 - 이 자체를
    #     손절선으로 확정하지 않고, "역사적으로 나쁠 때만큼 나쁜가"의 비교 입력으로만 사용
    current_drawdown = (current_price / entry_price - 1) if entry_price and current_price else None
    cache = load_event_stats()
    hist_mae = None
    if cache is not None:
        key = "+".join(sorted(event_types))
        overall_entry = cache["lookup"].get((key, "overall"))
        if overall_entry:
            hist_mae = overall_entry.get("mean_MAE_20d")
    if current_drawdown is not None and hist_mae is not None:
        risk_flags["drawdown_beyond_historical_applicable"] = True
        risk_flags["drawdown_beyond_historical"] = bool(current_drawdown <= hist_mae)
    else:
        risk_flags["drawdown_beyond_historical_applicable"] = False

    # (2) 변동성 급등 - 진입시점 대비 실현변동성이 크게 뛰었는가 (상대비교)
    entry_vol = pos_info.get("entry_realized_vol")
    current_vol = _realized_vol_last(ticker_df["Close"]) if ticker_df is not None and not ticker_df.empty else None
    if entry_vol and current_vol:
        risk_flags["volatility_spike_applicable"] = True
        risk_flags["volatility_spike"] = bool(current_vol > entry_vol * VOLATILITY_SPIKE_MULTIPLE)
    else:
        risk_flags["volatility_spike_applicable"] = False

    # (3) 종목 집중도 초과 (기존에 이미 있던 제약을 재검증 시점에도 체크)
    risk_flags["concentration_exceeded_applicable"] = True
    risk_flags["concentration_exceeded"] = bool(current_weight > MAX_WEIGHT_PER_STOCK)

    # (4) 시장 Regime 자체가 진입 당시보다 객관적으로 나빠졌는가 (방향성 판단, 크기 아님)
    adverse = {"bear", "high_volatility"}
    risk_flags["regime_deterioration_applicable"] = True
    risk_flags["regime_deterioration"] = bool((current_regime in adverse) and (pos_info.get("entry_regime") not in adverse))

    risk_score = compute_event_quality_score(risk_flags)

    # ---------------- 최종 판단 ----------------
    # [버그수정 - 실전에서 발견] 팩터로 산 종목(breakout_price/entry_net_alpha가
    # 없어 적용가능한 Strategy 체크가 relative_strength_lost 단 1개뿐인 경우가
    # 많음)은, 그 체크 하나만 걸려도 "1개 중 1개 통과"=100점이 되어버려서
    # EXIT_SELL_SCORE를 아무리 올려도 소용없이 매번 전량매도로 튀는 문제가
    # 실제로 발생했다(2026-09-22, 보유 11종목 중 다수가 relative_strength_lost
    # 하나만으로 전량매도됨). "근거 1개로 전량매도 확정하지 않는다"는 원칙을
    # 구조적으로 강제하기 위해, 적용 가능한 체크가 최소 개수(MIN_APPLICABLE_
    # CHECKS_FOR_SELL) 이상일 때만 SELL을 허용하고, 그 미만이면 점수가 100이어도
    # REDUCE까지만 허용한다 (신호 자체를 무시하지 않고 축소로만 반영).
    from config import MIN_APPLICABLE_CHECKS_FOR_SELL
    strategy_applicable = sum(1 for k, v in strat_flags.items() if k.endswith("_applicable") and v)
    risk_applicable = sum(1 for k, v in risk_flags.items() if k.endswith("_applicable") and v)

    action = "HOLD"
    strong_strategy = strategy_score >= EXIT_SELL_SCORE and strategy_applicable >= MIN_APPLICABLE_CHECKS_FOR_SELL
    strong_risk = risk_score >= EXIT_SELL_SCORE and risk_applicable >= MIN_APPLICABLE_CHECKS_FOR_SELL
    if strong_strategy or strong_risk:
        action = "SELL"
    elif strategy_score >= EXIT_REDUCE_SCORE or risk_score >= EXIT_REDUCE_SCORE:
        action = "REDUCE"

    triggered_strategy = [k for k in strat_flags if not k.endswith("_applicable") and strat_flags.get(k)]
    triggered_risk = [k for k in risk_flags if not k.endswith("_applicable") and risk_flags.get(k)]

    return {
        "ticker": ticker, "action": action,
        "strategy_exit_score": strategy_score, "risk_exit_score": risk_score,
        "strategy_applicable_count": strategy_applicable, "risk_applicable_count": risk_applicable,
        "triggered_strategy_checks": triggered_strategy,
        "triggered_risk_checks": triggered_risk,
        "current_drawdown": current_drawdown,
        "reason_category": "STRATEGY_EXIT" if strategy_score >= risk_score else "RISK_EXIT",
    }


def revalidate_all_positions(current_weights: dict, current_regime: str,
                              price_df: dict, kospi_df: pd.DataFrame) -> list:
    """
    보유 중인 모든 이벤트 포지션을 재검증한다. HOLD인 것도 포함해서 전부 반환
    (사용자 지시: "실제 주문 전에 모든 Exit 후보를 로그에 남겨 추적 가능하게").
    """
    positions = load_event_positions()
    decisions = []
    for ticker, pos_info in positions.items():
        current_weight = current_weights.get(ticker, 0.0)
        if current_weight <= 0:
            continue  # 이미 청산된 포지션 - 다음 스캔에서 정리 (main.py에서 sync 처리)
        ticker_df = price_df.get(ticker) if price_df else None
        current_price = ticker_df["Close"].iloc[-1] if ticker_df is not None and not ticker_df.empty else None
        decision = evaluate_position(ticker, pos_info, current_price, current_weight,
                                      current_regime, ticker_df, kospi_df)
        decisions.append(decision)
    return decisions


def sync_positions_with_holdings(current_weights: dict):
    """더 이상 보유하지 않는 종목은 event_positions에서 정리 (팩터 리밸런싱으로
    빠져나간 경우 등 - 이 파일이 실제 보유현황과 어긋나지 않도록)."""
    positions = load_event_positions()
    stale = [t for t in positions if current_weights.get(t, 0.0) <= 0]
    for t in stale:
        del positions[t]
    if stale:
        save_event_positions(positions)
    return stale
