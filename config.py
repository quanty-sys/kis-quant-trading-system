"""
config.py
=========
전체 시스템의 설정값을 모아둔 파일.

중요: 이 파일 안의 값들은 두 부류로 나뉜다.
  (A) [문헌근거] 표시 - 학술 연구에서 반복적으로 검증된 값을 그대로 채택.
      출처를 주석에 남긴다. 그래도 "이 특정 유니버스(한국 187종목 + 대회
      5주 기간)"에서 최적이라는 보장은 없으므로, backtest.py로 재검증 권장.
  (B) [TODO-검증] 표시 - 문헌 근거가 약하거나 구조적 가정(리스크관리 규칙 등)
      이라서, backtest.py 류의 검증 스크립트로 반드시 재확인해야 하는 값.
프로젝트 원칙: 임의의 숫자를 "확정값"처럼 쓰지 않는다. (A)든 (B)든 이 시스템
고유의 조건에서 재검증하기 전까지는 baseline이라는 사실은 동일하다.
"""

from datetime import datetime

# ------------------------------------------------------------------
# 대회 기본 정보
# ------------------------------------------------------------------
CONTEST_START = "2026-09-21"
CONTEST_END = "2026-10-23"
INITIAL_CAPITAL = 100_000_000  # 1억원

# ------------------------------------------------------------------
# 분석 기간
# ------------------------------------------------------------------
ANALYSIS_START_DATE = "2015-01-01"
ANALYSIS_END_DATE = datetime.today().strftime("%Y-%m-%d")

# ------------------------------------------------------------------
# 스모크 테스트 유니버스 (10종목) - 코드가 안 깨지는지 빠르게 확인할 때만 사용.
# ------------------------------------------------------------------
SMOKE_TEST_TICKERS = {
    "005930.KS": "삼성전자", "000660.KS": "SK하이닉스", "035420.KS": "NAVER",
    "035720.KS": "카카오", "051910.KS": "LG화학", "005380.KS": "현대차",
    "068270.KS": "셀트리온", "012330.KS": "현대모비스", "105560.KS": "KB금융",
    "055550.KS": "신한지주",
}

# ------------------------------------------------------------------
# 실제 운영 유니버스 (187종목, universe_snapshot.py)
# ------------------------------------------------------------------
UNIVERSE_CACHE_PATH = "universe_cache.json"    # 하루 1회만 유효성 검증하도록 캐싱
UNIVERSE_EXTRA_FILE = "universe_extra.txt"     # 코드 수정 없이 유니버스를 늘리고 싶을 때 쓰는 파일

# ------------------------------------------------------------------
# 시장/글로벌 지수 (Market Regime 계산용)
# ------------------------------------------------------------------
MARKET_TICKERS = {
    "^KS11": "KOSPI", "^KQ11": "KOSDAQ", "^GSPC": "S&P500", "^IXIC": "Nasdaq",
    "^SOX": "SOX", "^VIX": "VIX", "KRW=X": "USDKRW", "^TNX": "US10Y",
}

# ------------------------------------------------------------------
# ETF Overlay 후보
# ------------------------------------------------------------------
# 선정 기준: (1) 코스피/코스닥 지수를 그대로 추종해서 "개별종목 리스크를 지수
# 리스크로 치환"하는 목적에 맞고, (2) 실제로 거래대금이 커서 모의투자에서도
# 체결 슬리피지 걱정이 적은, 국내에서 가장 오래되고 유동성이 큰 ETF들이다.
# (KODEX200/KODEX코스닥150/KODEX인버스는 각각 해당 카테고리 거래대금 1위권.)
# TODO-검증: 이 3개가 실제로 backtest에서 최선인지, 레버리지/섹터 ETF를
#           추가로 검토할 가치가 있는지는 etf_overlay.validate_etf_overlay_historically()로 확인.
ETF_TICKERS = {
    "069500.KS": "KODEX200",        # 코스피200 추종 (상승장/중립 오버레이용)
    "229200.KS": "KODEX코스닥150",  # 코스닥150 추종
    "114800.KS": "KODEX인버스",     # 코스피 인버스 1배 (하락장 방어용)
}

# ------------------------------------------------------------------
# Factor 계산 파라미터
# ------------------------------------------------------------------
# [문헌근거] Momentum: Jegadeesh & Titman (1993) "Returns to Buying Winners and
# Selling Losers" - 3/6/9/12개월 formation 모두 유의미한 수익을 보였고,
# 가장 최근 1개월은 반드시 skip해야 한다 (skip 안 하면 단기반전 효과가 섞여
# 모멘텀 수익률이 약 40% 훼손된다는 후속연구 결과 - skip 없는 1개월 모멘텀은
# "모멘텀이 아니라 반전"이라는 것이 정설). 아래는 그 J=3,6,9,12개월(거래일
# 환산 63/126/189/252일) formation을 그대로 쓰고, skip은 21거래일(~1개월).
MOMENTUM_SKIP_DAYS = 21                      # [문헌근거] 최근 1개월 제외 (단기반전 혼입 방지)
MOMENTUM_FORMATION_WINDOWS = [63, 126, 189, 252]  # [문헌근거] J=3,6,9,12개월

# [문헌근거] Short-term Reversal: Jegadeesh (1990), Lehmann (1990) - 1주(5거래일)
# 수익률의 부호를 반대로 베팅하는 전략이 통계적으로 유의미한 초과수익을 보임
# (유동성/가격압력에 대한 과잉반응의 사후 교정으로 설명됨).
REVERSAL_WINDOW = 5                          # [문헌근거] 1주 반전

LOWVOL_WINDOW = 20                           # [TODO-검증] 1개월 변동성 - 흔히 쓰는 값이나 문헌상 표준은 아님

# baseline: equal weight. regime.py가 국면별로 이 가중치 자체를 다르게 쓰지만,
# "국면 내에서 4개 팩터를 어떻게 섞을지"는 여전히 equal-weight baseline.
FACTOR_WEIGHTS_BASELINE = {                  # [TODO-검증] 현재 25%씩 균등
    "momentum": 0.25, "reversal": 0.25, "low_vol": 0.25, "industry_momentum": 0.25,
}

# ------------------------------------------------------------------
# Event 파라미터
# ------------------------------------------------------------------
# [TODO-검증] 실무에서 흔히 쓰는 시작값들 (예: 거래량 2배 이상을 "이상 거래"로
# 보는 것은 다수의 리테일/기관 스크리너가 쓰는 관행값). 이벤트가 너무 안 뜨거나
# 너무 자주 뜨면 이 값들을 조정 - backtest.py의 이벤트 발생빈도 리포트로 확인.
EVENT_PARAMS = {
    "volume_spike_ratio": 1.8,      # [TODO-검증] 20일 평균 대비. 기존 2.0→1.8로 완화 (발생빈도 확보 목적)
    "sharp_drop_pct": -0.05,        # [TODO-검증] 기존 -7%→-5%로 완화
    "rebound_pct": 0.015,           # [TODO-검증] 기존 +2%→+1.5%로 완화
    "breakout_lookback": 252,       # 52주 (정의상 고정, 튜닝 대상 아님)
    "price_shock_z": 1.8,           # [TODO-검증] 기존 2.0→1.8로 완화
}
# 완화 이유: 종목 187개 x 대회 5주(약 22거래일) 규모에서 임계값이 너무 높으면
# 이벤트가 거의 안 뜬다. 표본이 늘어난(10종목→187종목) 만큼 종목당 임계값을
# 살짝 낮춰도 "노이즈 대비 신호"의 질은 Validation 단계(persistence/relative
# strength/breakout confirmation)가 걸러주므로 과도한 잡음 유입 위험은 제한적
# - 이라는 게 이 완화의 논리이며, 이 논리 자체도 backtest로 검증해야 한다.

EVENT_QUALITY_BANDS = {"strong": 80, "medium": 60, "watch": 40}  # [TODO-검증]

# [Stage 3] Quality Score의 역할 변경: Event Research 결과, Quality Score가
# 미래 수익률과 단조적인 관계를 보이지 않았다 (60-79 구간이 40-59보다 나쁨 등).
# 그래서 이제 Quality Score는 "매매 여부/크기를 정하는 주된 기준"이 아니라
# "최소한의 잡음 필터" 역할로 격하한다. 실제 매매 여부/크기는 아래
# EVENT_STATS_CACHE_PATH에 저장된 (event_type x regime) 실측 기대수익을
# 기준으로 결정한다 (portfolio.compute_event_driven_reallocation 참고).
EVENT_MIN_SCORE_FOR_ANY_ACTION = EVENT_QUALITY_BANDS["watch"]  # 이 미만은 노이즈로 보고 알림도 생략

# 표본수가 이 미만인 (event_type x regime) 조합은 "신뢰 못 함" 처리하고
# event_type 전체(overall) 통계로 fallback한다. [TODO-검증]
MIN_RELIABLE_SAMPLE = 30

# research_engine.export_operational_stats()가 만들어내는 캐시 파일 경로.
# 이 파일이 있어야 이벤트 기반 자금재배분이 "실측 기대값 기반"으로 동작한다.
# 없으면 portfolio.py가 안전하게 "이벤트 매매 비활성화, 알림만" 모드로 fallback한다
# (파일이 없다고 숫자를 지어내지 않는다는 원칙).
EVENT_STATS_CACHE_PATH = "event_regime_stats.json"

# 기대순알파(median - 거래비용)를 포지션 비중으로 환산하는 스케일.
# "기대순알파가 이 값(예: 2%)이면 최대비중(EVENT_TRIM_MAX_PCT)을 다 쓴다"는 뜻.
# [TODO-검증] - 과거 실측 분포(대부분 이벤트의 median이 -1%~+1% 사이였음)를
# 참고한 baseline이지, 최적값 검증을 거친 것은 아니다.
EVENT_ALPHA_TO_FULL_SIZE_PCT = 0.02
EVENT_DAILY_BONUS_MAX = 0.30     # [TODO-검증] 하루 1회 리밸런싱에서 이벤트가 팩터스코어에 줄 수 있는 최대 가산점 (기존 Strong 보너스와 동일 스케일 유지)

# 이벤트 매매 강도 매핑: quality_score(0~100) -> 편입 비중 가산치, 그리고
# "이 이벤트를 사기 위해 기존 포지션에서 얼마나 덜어낼지"의 최대 한도.
# 확률(=이벤트 품질) 이 높을수록 더 크게, 낮을수록 작게 베팅한다는 것이
# Kelly criterion의 기본 아이디어이고, 여기서는 그 아이디어를 단순화해서
# "품질점수를 0~1로 정규화한 뒤 그 비율만큼만 최대한도 내에서 베팅"하는
# 방식으로 구현한다 (정교한 Kelly 공식은 승률/손익비 추정이 더 필요하므로
# 이 단계에서는 과최적화 위험이 큼 - 문서 3번 원칙에 따라 단순화했다는 점을
# 명시해둔다. 실제 승률/손익비 데이터가 쌓이면 portfolio.py의
# compute_event_driven_trim()을 Kelly 공식으로 교체할 것 - TODO-검증).
EVENT_TRIM_MAX_PCT = 0.08        # [TODO-검증] 이벤트 1건당 한 번에 편입할 수 있는 최대 비중

# ------------------------------------------------------------------
# ETF / 현금 Overlay - 변동성 타겟팅(Volatility Targeting) 방식
# ------------------------------------------------------------------
# 개념 구분 (Stage 1 수정): "ETF"와 "현금"은 같은 게 아니다.
#   - Cash: 무위험, 시장 익스포저 0
#   - Market ETF(069500 KODEX200): 개별종목 위험을 KOSPI200 "시장 위험"으로 이동
#   - Inverse ETF(114800): KOSPI200에 대한 역방향 시장 위험
# 즉 이 오버레이가 하는 일은 "위험자산을 현금화"하는 게 아니라 "개별종목
# 고유위험(idiosyncratic risk) 비중을 줄이고 시장위험(systematic risk)
# 비중으로 이동"시키는 것에 가깝다. 로그/알림 문구에서도 이 구분을 유지한다.
#
# 원칙: "국면별로 ETF 몇 %"라는 고정 표 대신, 매번 "최근 실현변동성이 목표
# 변동성 대비 얼마나 높은가"를 계산해서 그 비율만큼 개별종목 비중을 줄이고
# 시장ETF(정방향 또는 인버스)로 옮긴다:
#   overlay_weight = clip(1 - target_vol/realized_vol, 0, MAX)
# - realized_vol이 target_vol보다 낮으면(안정적인 장) overlay_weight=0 (종목에 집중)
# - realized_vol이 target_vol의 2배면 overlay_weight=0.5 (절반을 ETF/현금으로)
# target_vol 자체는 [TODO-검증] - "대회에서 감내 가능한 변동성 수준"을
# 뜻하므로 참가자의 리스크 선호에 달렸고, 이 값도 backtest로 "이 정도면
# MDD가 감내 가능한 수준"인지 확인 후 조정할 것.
VOL_TARGET_ANNUAL = 0.25          # [TODO-검증] 연환산 목표 변동성 25%
VOL_LOOKBACK_DAYS = 20            # [TODO-검증] 실현변동성 계산 구간 (1개월)
MAX_ETF_OVERLAY_WEIGHT = 0.40     # [TODO-검증] overlay가 아무리 커져도 최소 60%는 종목에 남겨둠

# 국면(regime)이 bear/high_volatility일 때는 오버레이 티커를 인버스로,
# 그 외에는 정방향 시장ETF로 - 이 "티커 선택" 자체는 방향성 규칙(TODO-검증
# 아님, regime 정의 자체가 방향성 판단이므로)이고, "비중"만 위 공식으로 결정.
ETF_OVERLAY_TICKER_BY_REGIME = {
    "bull": "069500.KS", "neutral": "069500.KS",
    "bear": "114800.KS", "high_volatility": "114800.KS", "unknown": "069500.KS",
}

# ------------------------------------------------------------------
# 포트폴리오 제약 (Safety Check에서 사용)
# ------------------------------------------------------------------
MAX_WEIGHT_PER_STOCK = 0.12      # [TODO-검증] 187종목 기준 - 종목당 최대 비중
MAX_POSITIONS = 10               # [TODO-검증] 원래 portfolio.py 함수 기본값에 숨어있던 것을 이관
MIN_DELTA = 0.01                 # [TODO-검증] 원래 portfolio.py 함수 기본값에 숨어있던 것을 이관
MIN_STOCK_COUNT = 3              # 대회 규정
MIN_CUMULATIVE_BUY_AMOUNT = 60_000_000  # 대회 규정 (누적 매수금액)
MAX_DAILY_ORDER_COUNT = 20       # [TODO-검증] 이벤트 기반 매매 빈도 늘어난 것 반영해 기존 10->20
EVENT_TOTAL_EXPOSURE_CAP = 0.30  # [TODO-검증] 한 사이클(하루) 동안 이벤트로 신규 편입 가능한 총 비중 상한.
                                  # 동시다발 이벤트(예: 13건)가 떠도 이벤트 편입 총량이 이 상한을
                                  # 넘으면 이후 이벤트는 알림만 하고 자금재배분은 하지 않는다.
                                  # 상한값 자체는 baseline이며 Event Research 결과로 재검증 대상.

# ------------------------------------------------------------------
# 실행 모드
# ------------------------------------------------------------------
EXECUTION_MODE = "manual"   # "manual" | "semi_auto" | "auto"
DRY_RUN = True               # True면 실제 주문을 보내지 않고 신호/알림만 생성
# [2026-09-28 사용자 결정] 이벤트 매수는 알림만, 실제 주문 X (리밸런싱은 위 설정대로 실제 주문).
# 근거: 조건부 이벤트 분석(conditional_event_study)에서 실전 매수 기준이 엄격 검증을
# 통과하지 못함 -> "불확실하면 NO ACTION". 대회 기간 알림을 모아 사후 검증용으로 쓴다.
# False로 바꾸면 이전(9/23~)과 완전히 동일하게 이벤트도 실제 주문.
EVENT_ORDERS_SIGNAL_ONLY = True

# ------------------------------------------------------------------
# 스케줄링 / 알림 주기
# ------------------------------------------------------------------
MARKET_OPEN_TIME = "09:00"
MARKET_CLOSE_TIME = "15:30"
PNL_NOTIFY_INTERVAL_MIN = 60     # 수익률 알림 주기(분)
EVENT_SCAN_INTERVAL_MIN = 60     # 신규 이벤트 재스캔 주기(분) - 정각
REBALANCE_HOUR = 9               # 리밸런싱 실행 시(hour, 그날 이 시각을 지나야 실행). [TODO-검증]
# [사용자 지시] 팩터 재계산은 하루 단위가 아니라 "마지막 실행 후 며칠 지났는지"로
# 판단한다 (매일 순위가 조금씩 바뀌어서 순위권 경계에 걸친 종목이 매일 교체되며
# 수수료만 나가는 걸 막기 위함). 이벤트 스캔/포지션 재검증은 그대로 1시간마다 유지.
REBALANCE_INTERVAL_DAYS = 7       # [TODO-검증] baseline - "1주"가 최적이라는 근거는 아직 없음, 사용자 지정값
SEEN_EVENTS_CACHE_PATH = "seen_events.json"  # 중복 이벤트 알림/매매 방지용
LAST_REBALANCE_DATE_PATH = "last_rebalance_date.json"  # [Stage 6] 세션 재시작해도 "오늘 리밸런싱 이미 함"을 기억

# [Stage 4] Position Revalidation - 신규 이벤트 탐지(EVENT_SCAN)와 코드 구조상 완전히
# 분리된 별도 주기. "이미 보유 중인 이벤트 포지션이 여전히 유효한가"를 점검한다.
# 지금 데이터/연구 수준에서 15분/30분이 60분보다 낫다고 주장할 근거가 없고(장중 분봉
# 데이터로 검증 못 함), 반대로 하루 1번은 대회에서 대응력이 떨어질 수 있어 60분을
# baseline으로 둔다. 대회 중 실측 데이터가 쌓이면 재조정 대상. EVENT_SCAN_INTERVAL_MIN과
# 초기값은 같지만(둘 다 60), config 상으로도 완전히 독립된 값이라 나중에 따로 바꿀 수 있다.
POSITION_REVALIDATION_INTERVAL_MIN = 60  # [TODO-검증]
EVENT_POSITIONS_CACHE_PATH = "event_positions.json"  # 이벤트로 진입한 포지션의 생애주기 기록

# [Stage 5] Research Data != Live Trading Data. 팩터(모멘텀 skip1개월+최대12개월=273거래일)와
# 이벤트(52주 돌파=252거래일) 계산에 필요한 최소 이력보다 여유를 둔 값.
LIVE_LOOKBACK_DAYS = 400  # [TODO-검증]

# [Stage 5] 주문 상태 체크 / 포지션 정합성 검증 - Event Scan, Position Revalidation과
# 완전히 독립된 주기. 지금은 체결확인 API 필드명이 확인 전이라 재조회해도 항상
# 이 주기(ORDER_STATUS_CHECK_INTERVAL_MIN)는 체결필드가 확정된 지금도 아직
# 스케줄러에 독립 재시도 작업으로는 연결 안 돼있다 (WARNING, README 참고) -
# 지금은 주문 직후 1회 확인만 한다. 미체결(UNKNOWN)일 때 이 주기로 재조회하는
# 로직은 추후 추가 가능.
ORDER_STATUS_CHECK_INTERVAL_MIN = 15  # [TODO-검증] 체결미확인 주문 재조회 주기
RECONCILIATION_INTERVAL_MIN = 30      # [TODO-검증] 내부상태 vs KIS 실제잔고 대조 주기
TARGET_WEIGHTS_CACHE_PATH = "target_weights_cache.json"  # 최근 목표비중 스냅샷 (Reconciliation 비교용)

# Exit Score 배점 방식은 Quality Score와 동일 원리(적용가능 체크 중 통과비율, 0~100)를
# 재사용한다. 아래 밴드는 EVENT_QUALITY_BANDS와 같은 스타일의 baseline이며, 어떤 개별
# 변수도(예: "-7%면 손절") 단독으로 SELL을 확정하지 않는다 - 여러 체크의 비율로만 판단.
# [사용자 지시 반영] 매도(Exit)는 매수 이벤트만큼 "쉽게 발동"하지 않게, 그리고
# "매도는 비상사태급 신호"라는 요청에 맞춰 더 높였다. 66(원안) -> 75(1차완화)
# -> 90(비상사태 기준, 2026-09-22)으로, 적용가능 체크 대부분이 동시에 걸려야만
# (예: 3개 중 3개=100, 4개 중 4개=100 정도의 거의 만장일치 수준) 전량매도되도록
# 했다. REDUCE(비중축소)는 그대로 - 약한/중간 신호에는 축소만, 진짜 비상일
# 때만 완전히 판다. 여전히 baseline이고 최적값 검증은 안 된 상태다.
EXIT_SELL_SCORE = 90      # [TODO-검증] 이 이상이면 전량 매도 (66->75->90, "매도=비상사태" 기준 반영)
EXIT_REDUCE_SCORE = 34    # [TODO-검증] 이 이상이면 비중 축소만
# [버그수정, 2026-09-22 실전에서 발견] 적용가능한 체크가 1개뿐이면 그 하나만
# 걸려도 무조건 100점이 되어 EXIT_SELL_SCORE를 아무리 올려도 소용이 없었다.
# 근거 최소 개수를 강제해서 "체크 1개만으로 전량매도 확정"을 구조적으로 막는다.
MIN_APPLICABLE_CHECKS_FOR_SELL = 2  # [TODO-검증]

# [사용자 지시, 2026-09-22] 매도(Exit/Risk)는 "비상사태"급 신호로 취급한다.
# True면 실제 매도 주문을 절대 안 내고 텔레그램 신호만 보낸다(이벤트 매수/
# 리밸런싱은 이 설정과 무관하게 그대로 실행됨). 며칠 지켜보고 신호가 믿을만하면
# False로 바꿔서 실제 매도가 나가게 전환하면 된다.
EXIT_SIGNAL_ONLY = True
REDUCE_CUT_FRACTION = 0.5 # [TODO-검증] REDUCE 판정 시 현재 비중의 몇 %를 덜어낼지
VOLATILITY_SPIKE_MULTIPLE = 1.5  # [TODO-검증] 진입시점 대비 실현변동성이 이 배수 넘으면 위험신호 1건

# ------------------------------------------------------------------
# KIS API
# ------------------------------------------------------------------
KIS_BASE_URL = "https://openapivts.koreainvestment.com:29443"  # 모의투자 전용 도메인
