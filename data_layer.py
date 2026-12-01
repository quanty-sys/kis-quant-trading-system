"""
data_layer.py
=============
yfinance 기반 데이터 수집 레이어.

문서 31번 항목: "yfinance 전체 데이터 다운로드 테스트"를 위한 함수 포함.
전략 계산은 여기서 하지 않는다 - 오직 데이터 확보/검증만 담당.

[Stage 5] Research Data != Live Trading Data
Event Research Engine / Market Analog는 2015년부터 전체 히스토리가 필요하지만,
장중 이벤트 스캔/포지션 재검증은 팩터·이벤트 계산에 필요한 만큼(최근
LIVE_LOOKBACK_DAYS 거래일)만 있으면 된다. 장중마다 10년치를 통째로 다시
받으면 시간이 오래 걸리고 불필요하므로, 라이브 경로는 반드시
download_universe_recent()를 쓰고, research_engine.py/market_analog.py처럼
장기 데이터가 필요한 곳만 기존 download_universe()(전체 히스토리)를 쓴다.
"""

import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta
from config import SMOKE_TEST_TICKERS, MARKET_TICKERS, ETF_TICKERS, ANALYSIS_START_DATE, ANALYSIS_END_DATE, LIVE_LOOKBACK_DAYS


def download_one(ticker: str, start: str = ANALYSIS_START_DATE, end: str = ANALYSIS_END_DATE) -> pd.DataFrame:
    """단일 티커 OHLCV 다운로드. 실패 시 빈 DataFrame 반환 (예외를 던지지 않음)."""
    try:
        df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except Exception as e:
        print(f"[WARN] {ticker} 다운로드 실패: {e}")
        return pd.DataFrame()


def download_universe(tickers: dict) -> dict:
    """{ticker: name} 딕셔너리를 받아 {ticker: DataFrame} 형태로 전부 다운로드 (전체 히스토리, 2015~).
    Research Engine/Market Analog 전용 - 장중 라이브 경로에서는 쓰지 않는다."""
    result = {}
    for ticker in tickers:
        result[ticker] = download_one(ticker)
    return result


def download_universe_recent(tickers: dict, lookback_days: int = None) -> dict:
    """
    [Stage 5 신규] 장중 라이브 경로(이벤트 스캔/포지션 재검증/일일 리밸런싱) 전용.
    최근 lookback_days 거래일치만 받는다 (기본 LIVE_LOOKBACK_DAYS, config.py).
    팩터(모멘텀 12개월+스킵1개월=약 273거래일)와 이벤트(52주 돌파=252거래일) 계산에
    필요한 최소 이력보다 여유를 둔 값이며, 그 근거는 config.py 주석 참고.
    """
    lookback_days = lookback_days or LIVE_LOOKBACK_DAYS
    start = (datetime.today() - timedelta(days=int(lookback_days * 1.6))).strftime("%Y-%m-%d")  # 주말/휴장 감안 여유
    result = {}
    for ticker in tickers:
        result[ticker] = download_one(ticker, start=start, end=ANALYSIS_END_DATE)
    return result


def availability_report(data: dict, tickers: dict) -> pd.DataFrame:
    """
    Phase 1 데이터 가용성 테스트 리포트.
    성공/실패, 행 개수, 시작일, 종료일, 결측률을 표로 정리한다.
    """
    rows = []
    for ticker, name in tickers.items():
        df = data.get(ticker, pd.DataFrame())
        if df.empty:
            rows.append({
                "ticker": ticker, "name": name, "status": "FAIL",
                "rows": 0, "start": None, "end": None, "missing_pct": None,
            })
            continue
        missing_pct = df["Close"].isna().mean() * 100 if "Close" in df.columns else None
        rows.append({
            "ticker": ticker,
            "name": name,
            "status": "OK",
            "rows": len(df),
            "start": df.index.min().date() if len(df) else None,
            "end": df.index.max().date() if len(df) else None,
            "missing_pct": round(missing_pct, 2) if missing_pct is not None else None,
        })
    return pd.DataFrame(rows)


def run_full_availability_test():
    """
    스모크테스트: 10종목 + 시장/글로벌 지수 + ETF 를 한 번에 테스트.
    콜랩에서 이 함수 하나만 실행하면 데이터 파이프라인 자체는 문제없는지 빠르게 확인 가능.
    실제 ~300종목 유니버스 점검은 universe.get_universe() 결과로 별도 실행할 것.
    """
    all_tickers = {**SMOKE_TEST_TICKERS, **MARKET_TICKERS, **ETF_TICKERS}
    print(f"[INFO] 총 {len(all_tickers)}개 티커 다운로드 시작...")
    data = download_universe(all_tickers)
    report = availability_report(data, all_tickers)
    print(report.to_string(index=False))
    fail_count = (report["status"] == "FAIL").sum()
    if fail_count:
        print(f"\n[WARN] {fail_count}개 티커 다운로드 실패 - 위 표에서 확인.")
    else:
        print("\n[OK] 전체 티커 다운로드 성공.")
    return data, report


if __name__ == "__main__":
    run_full_availability_test()
