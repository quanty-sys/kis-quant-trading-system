> 대회 시작 전에 작성한 초기 설계 메모입니다. 이후 실전 운영 중 바뀐 부분(이벤트 매수 알림 전용 전환, 매도 엔진 제거 등)은 저장소 README를 기준으로 봐 주세요.

# KIS 모의투자 퀀트 시스템

Universe(187종목) → 시장진단(Regime) → 팩터(Momentum/Reversal/LowVol/Industry)
→ 이벤트 탐지·검증 → ETF 변동성타겟팅 오버레이 → 포트폴리오 목표비중
→ 주문수량계산 → KIS 주문 → 텔레그램 알림, 전체가 하나로 연결된 시스템입니다.
**"부족한 부분" 섹션을 꼭 읽어주세요** — 정직하게 아직 검증 안 된 부분을 적어뒀습니다.

## 파일 구성

| 파일 | 역할 |
|---|---|
| `config.py` | 모든 설정값. `[문헌근거]`는 학술연구 기반, `[TODO-검증]`은 이 시스템에서 재검증 필요 |
| `universe_snapshot.py` | 사용자가 큐레이션한 187종목 고정 리스트 (KOSPI+KOSDAQ, 업종 포함) |
| `universe.py` | 위 리스트를 yfinance로 유효성 검증(죽은 종목 자동 제외, 시장표기 오류 자동보정) |
| `data_layer.py` | yfinance 데이터 다운로드 |
| `factors.py` | Momentum(12-1개월 J=3/6/9/12) / Reversal(1주) / LowVol / Industry Momentum |
| `regime.py` | 시장 국면(Bull/Neutral/Bear/High-Vol) 판별 |
| `events.py` | 이벤트 탐지 → 검증 → Quality Score |
| `etf_overlay.py` | **변동성 타겟팅** 공식으로 ETF/현금 비중 결정 |
| `portfolio.py` | 목표비중 산출 + 하루 1회 리밸런싱 + **이벤트 발생시 즉시 자금재배분** |
| `order_engine.py` | 목표비중 delta → 실제 주문수량(현금/보유량 한도 체크) |
| `kis_api.py` | KIS 모의투자 인증/조회/주문 |
| `notifier.py` | 텔레그램 알림 (거래신호, 일일요약, 시간별 PnL, 이벤트 실시간 알림) |
| `scheduler.py` | 장중 루프 — 1시간마다 PnL 알림 + 이벤트 재스캔 + 이벤트 발생시 재배분 |
| `main.py` | 하루 1회 전체 파이프라인 실행 진입점 |

## 전략 요약 (숫자 하나하나의 근거)

### 1. Momentum — [문헌근거]
Jegadeesh & Titman(1993)의 J-month/K-month 모멘텀: 최근 1개월(21거래일)을
제외하고 3/6/9/12개월 누적수익률을 본다. 최근 1개월을 포함하면 단기반전
효과가 섞여 모멘텀 신호가 오염된다는 게 후속연구들의 공통 결론이라 skip은
고정값으로 둡니다 (`MOMENTUM_SKIP_DAYS=21`).

### 2. Short-term Reversal — [문헌근거]
Jegadeesh(1990), Lehmann(1990): 1주(5거래일) 수익률의 반대 방향에 베팅.
유동성 충격에 대한 과잉반응이 며칠 내에 되돌아온다는 것이 근거입니다.

### 3. Low Volatility / Industry Momentum — [TODO-검증]
실무에서 흔히 쓰는 window(20일)를 baseline으로 둔 것이고, 이 유니버스에서
최적인지는 검증 전입니다.

### 4. Event Detection & Quality Score — [TODO-검증, 완화됨]
거래량스파이크/급락후반등/52주돌파/가격충격 4종. 원래 임계값(거래량 2배,
급락 7%)이 187종목 규모에서 이벤트가 거의 안 뜨는 문제가 있어 조금 완화
(거래량 1.8배, 급락 5% 등)했습니다. 대신 Validation 단계(가격동반확인/
시장대비 상대강도/돌파유지)가 잡음을 걸러주는 구조라 완화의 부작용은
제한적일 것으로 기대하지만, 이것도 추측이므로 `backtest.py`(다음 할 일)로
실제 발생빈도/품질 분포를 확인해야 합니다.

### 5. 이벤트 발생 시 자금재배분 (신규) — [TODO-검증, Kelly 축소판]
1시간마다 이벤트를 재스캔하고, Strong/Medium 등급이 새로 뜨면:
```
편입비중 = EVENT_TRIM_MAX_PCT(8%) x (품질점수/100)
```
품질점수가 높을수록 더 크게 베팅한다는 아이디어(Kelly criterion의 단순화판)
입니다. 이 편입에 필요한 자금은 **현재 보유종목 중 그날 팩터랭킹 점수가
가장 낮은(=가장 비효율적인) 종목부터** 순서대로 덜어내서 마련합니다
(`portfolio.compute_event_driven_reallocation`). 정교한 Kelly 공식(승률·손익비
기반)으로 바꾸려면 실제 이벤트별 성공률 데이터가 쌓여야 하므로, 지금은
"품질점수에 비례"라는 단순 규칙으로 시작하고 이것도 검증 대상입니다.

### 6. ETF/현금 오버레이 — 변동성 타겟팅 공식 (신규)
"국면별 고정 비중표" 대신, 매번 계산합니다:
```
overlay_weight = clip(1 - 목표변동성(25%) / 최근실현변동성, 0, 40%)
```
KOSPI 최근 20일 변동성이 목표보다 낮으면(잔잔한 장) overlay=0(종목에 집중),
목표의 2배면 절반을 ETF/현금으로 방어합니다. 리스크패리티/변동성타겟팅
펀드들이 실제로 쓰는 표준적인 방식이며, "그때그때 실제 데이터로 다시
계산"되므로 고정 테이블보다 데이터 기반 원칙에 더 부합합니다. `목표변동성
25%`, `lookback 20일`, `최대 40%` 자체는 [TODO-검증] — `etf_overlay.
validate_vol_targeting_historically()`로 재검증 가능합니다.

## 지금 상태 솔직히 말하면 (부족한 부분)

1. **실제 과거 데이터로 백테스트를 돌려본 게 아닙니다.** 이 환경은 인터넷이
   막혀 있어 저는 yfinance로 실제 187종목 몇 년치 데이터를 받아서 이 로직을
   돌려본 적이 없습니다. 문법 검사와 "가짜 데이터로 전체 파이프라인이
   예외 없이 끝까지 도는지"는 확인했지만(아래 테스트 참고), 숫자들이
   실제로 좋은 성과를 내는지는 다릅니다. **콜랩에서 실제로 돌려보고 결과를
   공유해주시면 그걸 보고 다음 튜닝을 같이 할 수 있습니다.**
2. **Event Quality Score와 팩터 가중치는 여전히 "동일 배점/균등 가중"
   baseline입니다.** "이 항목이 실제로 미래 수익률과 얼마나 관련있는지"는
   검증 전이라, 사실상 아직 완전히 데이터 기반은 아니고 "구조는 데이터
   기반으로 바뀔 수 있게 만들어놨고, 숫자 자체는 아직 baseline"이 정확한 표현입니다.
3. **업종(sector) 태그는 제가 수기로 붙인 약식 분류입니다.** 공식 WICS/GICS
   분류표와 다를 수 있어 industry_momentum 팩터의 정확도에 영향을 줄 수 있습니다.
4. **187종목 리스트는 사용자님이 주신 200종목 리스트에서 중복 3개(LG화학,
   삼성SDI, SK아이이테크놀로지가 두 섹션에 겹쳐 있었음) 제거한 것입니다.**
   공식 코스피200/코스닥150 구성종목과 100% 일치하는지는 확인 안 했고,
   `universe.py`가 yfinance 다운로드 성공 여부로만 유효성을 검증합니다.
5. **KIS 실주문 API는 이 환경에서 직접 테스트 못 했습니다.** 필드명은 공식
   문서/공개 예제로 교차 확인했지만, 실제 모의투자 계좌 연결 테스트는
   사용자님 환경에서 처음 해보시는 겁니다. `DRY_RUN=True`로 먼저 며칠
   신호만 받아보고 `EXECUTION_MODE="auto"`로 전환하세요.
6. **휴장일(임시공휴일) 캘린더가 없습니다.** 토/일만 걸러냅니다.
7. **1시간 간격은 진짜 "실시간"은 아닙니다.** KIS 웹소켓 실시간 체결통보를
   쓰면 더 촘촘하게 만들 수 있는데, 복잡도를 고려해 이번엔 시간단위
   폴링으로 구현했습니다.

## 설치 및 실행 (Colab)

```python
from google.colab import files
uploaded = files.upload()   # kis_quant_system.zip 업로드
!unzip -o kis_quant_system.zip
%cd kis_quant_system
!pip install -r requirements.txt
```

왼쪽 열쇠(🔑) Secrets에 `KIS_APP_KEY`, `KIS_APP_SECRET`, `KIS_ACCOUNT_NO`(8자리),
`TELEGRAM_BOT_TOKEN`, `TELEGRAM_CHAT_ID` 등록 후:

```python
# 1) 유니버스 유효성부터 확인 (죽은 종목/표기오류 자동 정리됨)
import universe
uni, imap = universe.get_universe(force_refresh=True)
print(len(uni), "종목 확정")

# 2) 파이프라인 1회 테스트 (DRY_RUN=True라 실제주문 없음, 텔레그램 신호만 옴)
from google.colab import userdata
import main
result = main.run_daily_pipeline(
    kis_app_key=userdata.get("KIS_APP_KEY"), kis_app_secret=userdata.get("KIS_APP_SECRET"),
    kis_account_no=userdata.get("KIS_ACCOUNT_NO"), telegram_token=userdata.get("TELEGRAM_BOT_TOKEN"),
    telegram_chat_id=userdata.get("TELEGRAM_CHAT_ID"),
)

# 3) 문제없으면 장중 자동 루프 (1시간마다 PnL/이벤트 알림 + 이벤트시 재배분)
import scheduler
scheduler.run_market_hours_loop(
    kis_app_key=userdata.get("KIS_APP_KEY"), kis_app_secret=userdata.get("KIS_APP_SECRET"),
    kis_account_no=userdata.get("KIS_ACCOUNT_NO"), telegram_token=userdata.get("TELEGRAM_BOT_TOKEN"),
    telegram_chat_id=userdata.get("TELEGRAM_CHAT_ID"),
)
```
루프는 콜랩 탭을 계속 열어둬야 돕니다 (브라우저 닫으면 멈춤). 대회 5주간
계속 켜두려면 상시 켜진 PC/서버에서 돌리는 걸 권장합니다.

## 다음 할 일 (우선순위)

1. **`universe.get_universe(force_refresh=True)` 실행 결과 공유** — 몇 종목이
   자동 제외/보정됐는지 보고 리스트를 다듬습니다.
2. **`backtest.py` 작성** — factor IC, event 발생빈도/품질별 향후수익률,
   vol-targeting 파라미터 스윕을 실제 데이터로 돌려서 baseline을 교체.
   원하시면 다음 턴에 바로 만들어드립니다.
3. **1주일 정도 DRY_RUN으로 신호만 받아보며 로직 점검** 후 auto 전환.
