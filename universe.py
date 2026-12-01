"""
universe.py
===========
투자 유니버스를 만든다 (pykrx/KRX 실시간 스크래핑 없이).

동작 방식:
    1) universe_snapshot.py의 고정 리스트(사용자가 직접 큐레이션한 187종목,
       업종 고르게 분산)를 기본으로 쓴다.
    2) UNIVERSE_EXTRA_FILE("universe_extra.txt")이 있으면 그 안의 종목을 합친다.
       형식은 "코드,이름,업종" 한 줄에 하나. 코드 수정 없이 유니버스를 늘리고
       싶으면 이 파일에 줄만 추가하면 된다.
    3) 전체 후보를 yfinance로 실제 다운로드해보고 검증한다:
       - 주어진 접미사(.KS/.KQ)로 먼저 시도
       - 실패하면 반대쪽 접미사로 자동 재시도 (사람이 직접 리스트를 만들다보면
         KOSPI/KOSDAQ을 착각하는 경우가 있는데 - 예: 크래프톤은 KOSPI인데
         KOSDAQ으로 적는 식 - 이 재시도가 그런 실수를 자동으로 바로잡는다)
       - 그래도 안 되면 상장폐지/코드오류로 보고 유니버스에서 자동 제외
    4) 결과를 당일 날짜로 캐싱해서 하루 한 번만 이 검증을 하면 되게 한다.

이게 "종목코드를 추측해서 그대로 쓰지 않는다"는 원칙을 지키는 지점이다 -
사람이 정한 후보 리스트라도, 실제로 데이터가 나오는지 기계가 다시 확인한다.
"""

import csv
import json
import os
from datetime import datetime

import universe_snapshot
from config import UNIVERSE_CACHE_PATH, UNIVERSE_EXTRA_FILE


def _today_str() -> str:
    return datetime.today().strftime("%Y%m%d")


def _load_cache() -> dict:
    if os.path.exists(UNIVERSE_CACHE_PATH):
        with open(UNIVERSE_CACHE_PATH, "r", encoding="utf-8") as f:
            cache = json.load(f)
        if cache.get("date") == _today_str():
            return cache
    return {}


def _save_cache(payload: dict):
    payload["date"] = _today_str()
    with open(UNIVERSE_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _swap_suffix(ticker: str) -> str:
    code = ticker.split(".")[0]
    other = ".KQ" if ticker.endswith(".KS") else ".KS"
    return f"{code}{other}"


def _load_extra_file() -> dict:
    """universe_extra.txt를 읽어서 {ticker(접미사 없는 6자리): (name, sector)} 반환."""
    if not os.path.exists(UNIVERSE_EXTRA_FILE):
        return {}
    extra = {}
    with open(UNIVERSE_EXTRA_FILE, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].strip().startswith("#"):
                continue
            code = row[0].strip()
            name = row[1].strip() if len(row) > 1 else code
            sector = row[2].strip() if len(row) > 2 else "기타"
            if code:
                extra[code] = (name, sector)
    return extra


def build_universe_and_industry_map(validate: bool = True) -> tuple:
    """
    universe_snapshot + universe_extra.txt를 합치고, validate=True면 yfinance로
    각 종목이 실제 다운로드되는지 확인해서 실패한 종목은 제외한다
    (KOSPI/KOSDAQ 접미사가 틀린 경우 자동으로 반대쪽을 시도).

    반환: (universe: {yf_ticker: name}, industry_map: {yf_ticker: 업종})
    """
    from data_layer import download_one

    candidates = dict(universe_snapshot.all_tickers())  # {ticker(.KS/.KQ 포함): (name, sector)}

    # universe_extra.txt는 접미사가 없으므로 일단 .KS로 후보에 넣고, 검증 단계에서
    # 실패하면 .KQ로 자동 재시도된다 (아래 for문의 swap 로직 재사용).
    for code, (name, sector) in _load_extra_file().items():
        if any(code == t.split(".")[0] for t in candidates):
            continue  # 이미 스냅샷에 있으면 중복 스킵
        candidates.setdefault(f"{code}.KS", (name, sector))

    if not validate:
        return {t: n for t, (n, s) in candidates.items()}, {t: s for t, (n, s) in candidates.items()}

    # yfinance 유효성 검증 (+ 접미사 자동 보정)
    print(f"[INFO] 유니버스 후보 {len(candidates)}종목 유효성 검증 중 (yfinance)...")
    universe, industry_map = {}, {}
    fixed, fail_list = [], []

    for ticker, (name, sector) in candidates.items():
        df = download_one(ticker)
        final_ticker = ticker
        if df.empty or len(df) < 60:
            swapped = _swap_suffix(ticker)
            df2 = download_one(swapped)
            if not df2.empty and len(df2) >= 60:
                final_ticker = swapped
                fixed.append((ticker, swapped, name))
            else:
                fail_list.append((ticker, name))
                continue
        universe[final_ticker] = name
        industry_map[final_ticker] = sector

    if fixed:
        print(f"[INFO] 시장(.KS/.KQ) 표기가 틀려서 자동 보정된 종목 {len(fixed)}건:")
        for old, new, n in fixed:
            print(f"    - {old} -> {new} ({n})")
    if fail_list:
        print(f"[WARN] {len(fail_list)}종목 데이터 검증 실패, 유니버스에서 자동 제외:")
        for t, n in fail_list:
            print(f"    - {t} ({n})")

    print(f"[INFO] 최종 유니버스 {len(universe)}종목 확정")
    return universe, industry_map


def get_universe(force_refresh: bool = False) -> tuple:
    """
    캐시가 오늘 날짜면 그대로 쓰고, 아니면 새로 검증해서 캐싱한다.
    반환: (universe: {yf_ticker: name}, industry_map: {yf_ticker: 업종})
    """
    if not force_refresh:
        cache = _load_cache()
        if cache:
            print(f"[INFO] universe 캐시 사용 ({cache['date']}, {len(cache['universe'])}종목)")
            return cache["universe"], cache["industry_map"]

    universe, industry_map = build_universe_and_industry_map(validate=True)
    _save_cache({"universe": universe, "industry_map": industry_map})
    return universe, industry_map


if __name__ == "__main__":
    uni, imap = get_universe(force_refresh=True)
    print(f"유니버스 {len(uni)}종목")
    from collections import Counter
    print("업종 분포:", Counter(imap.values()).most_common())
