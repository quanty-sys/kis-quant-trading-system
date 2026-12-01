"""
industry_map.py
================
config.SMOKE_TEST_TICKERS(10종목)용 임시 산업 분류 - 코드 스모크테스트 전용.

실제 운영 유니버스(~300종목)의 업종맵은 여기 손으로 적지 않는다.
universe.get_universe()가 KRX 업종별 지수 구성종목을 그대로 조회해서
동적으로 만든다 (universe.py의 build_industry_map 참고).
이 파일은 scheduler.py를 use_full_universe=False로 빠르게 돌려볼 때만 쓰인다.
"""

INDUSTRY_MAP = {
    "005930.KS": "반도체",
    "000660.KS": "반도체",
    "035420.KS": "인터넷",
    "035720.KS": "인터넷",
    "051910.KS": "화학",
    "005380.KS": "자동차",
    "068270.KS": "바이오",
    "012330.KS": "자동차",
    "105560.KS": "금융",
    "055550.KS": "금융",
}
