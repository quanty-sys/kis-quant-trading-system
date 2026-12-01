"""
scheduler.py
============
"장이 열리는 동안 PnL 알림 + 이벤트 감시 + 이벤트 발생시 자금재배분"을
서로 독립적인 주기로 실행한다.

[Stage 1 버그 수정]
기존에는 `time.sleep(max(PNL_NOTIFY_INTERVAL_MIN, EVENT_SCAN_INTERVAL_MIN)*60)`
단일 sleep 하나로 두 작업을 묶어서, EVENT_SCAN_INTERVAL_MIN을 60보다 작게
바꿔도 실제로는 더 큰 쪽(60분) 주기로만 돌아가는 버그가 있었다.
-> 짧은 주기(POLL_INTERVAL_SEC)로 계속 깨어나서, 각 작업마다 독립적으로
   관리되는 next_run 시각을 넘었는지 확인하고 실행하는 구조로 변경.
   각 작업이 끝나면 자신의 next_run만 갱신한다 (다른 작업에 영향 없음).

[Stage 1 신규] Event Total Exposure Cap
하루 동안 이벤트로 신규 편입한 총 비중을 누적 추적해서
config.EVENT_TOTAL_EXPOSURE_CAP을 넘으면 그날 남은 이벤트는 알림만 하고
자금재배분은 하지 않는다 (동시다발 이벤트가 포트폴리오를 잠식하는 것 방지).
상한값 자체는 baseline이며, Event Research Engine 결과로 재검증 대상이다
(config.py 주석 참고).
"""

import json
import os
import time
from datetime import datetime, time as dtime
from zoneinfo import ZoneInfo

import pandas as pd

import industry_map as industry_map_module
from config import (
    MARKET_OPEN_TIME, MARKET_CLOSE_TIME, PNL_NOTIFY_INTERVAL_MIN,
    EVENT_SCAN_INTERVAL_MIN, REBALANCE_HOUR,
    REBALANCE_INTERVAL_DAYS,
    SEEN_EVENTS_CACHE_PATH, INITIAL_CAPITAL, MARKET_TICKERS, ETF_TICKERS,
    EVENT_TOTAL_EXPOSURE_CAP, RECONCILIATION_INTERVAL_MIN, TARGET_WEIGHTS_CACHE_PATH,
    MIN_DELTA,
)
from data_layer import download_universe, download_universe_recent
from events import scan_all_events
from notifier import TelegramNotifier
from kis_api import KISMockClient
from regime import classify_regime, latest_regime
from portfolio import compute_event_driven_reallocation
import universe as universe_module
import main as main_module

KST = ZoneInfo("Asia/Seoul")
POLL_INTERVAL_SEC = 30  # 이 주기로 깨어나서 "어느 작업의 next_run이 지났는지"만 가볍게 확인


def now_kst() -> datetime:
    """서버가 어느 타임존이든(콜랩은 보통 UTC) 항상 한국시간 기준으로 반환."""
    return datetime.now(KST)


def _in_market_hours(now: datetime = None) -> bool:
    now = now or now_kst()
    if now.weekday() >= 5:  # 토/일. 임시공휴일은 별도 처리 안 함 (TODO-검증)
        return False
    open_t = dtime.fromisoformat(MARKET_OPEN_TIME)
    close_t = dtime.fromisoformat(MARKET_CLOSE_TIME)
    return open_t <= now.time() <= close_t


def _load_seen_events() -> set:
    if os.path.exists(SEEN_EVENTS_CACHE_PATH):
        with open(SEEN_EVENTS_CACHE_PATH, "r", encoding="utf-8") as f:
            return set(json.load(f))
    return set()


def _save_seen_events(seen: set):
    with open(SEEN_EVENTS_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(list(seen), f, ensure_ascii=False)


def _event_id(ev: dict) -> str:
    date_str = ev["date"].strftime("%Y-%m-%d") if hasattr(ev["date"], "strftime") else str(ev["date"])
    return f"{ev['ticker']}|{'+'.join(sorted(ev['event_types']))}|{date_str}"


def load_target_weights() -> dict:
    if not os.path.exists(TARGET_WEIGHTS_CACHE_PATH):
        return {}
    with open(TARGET_WEIGHTS_CACHE_PATH, "r", encoding="utf-8") as f:
        return json.load(f).get("target_weights", {})


def run_reconciliation(client: KISMockClient, ticker_names: dict):
    """
    [Stage 5 신규] Internal Position(우리가 마지막으로 의도했던 target_weights,
    그리고 event_positions.json에 기록된 것) vs KIS 실제잔고(source of truth)를
    비교해서 어긋난 부분을 로그로 남긴다. 자동으로 뭔가를 팔거나 사지 않는다 -
    "차이가 있다"는 사실만 드러내는 관측 전용 작업이다.
    """
    account = main_module.get_account_state(client, universe=ticker_names)
    actual_weights = {h["ticker"]: h["weight"] for h in account["holdings"]}

    target_weights = load_target_weights()
    mismatches = []
    all_tickers = set(target_weights) | set(actual_weights)
    for t in all_tickers:
        target = target_weights.get(t, 0.0)
        actual = actual_weights.get(t, 0.0)
        if abs(target - actual) > MIN_DELTA:
            mismatches.append((t, target, actual))

    if mismatches:
        print(f"[RECONCILE] POSITION_MISMATCH {len(mismatches)}건:")
        for t, target, actual in mismatches:
            name = ticker_names.get(t, t)
            print(f"    ticker={t}({name}) internal_target={target:.4f} actual={actual:.4f}")
    else:
        print("[RECONCILE] target_weights와 실제잔고 일치 (또는 비교대상 없음)")

    return mismatches


def run_pnl_check(notifier: TelegramNotifier, client: KISMockClient, ticker_names: dict):
    """PnL 알림 전용 (이벤트 스캔과 완전히 독립적으로 호출됨)."""
    market_df = {}
    try:
        market_df = download_universe_recent(MARKET_TICKERS)
    except Exception as e:
        print(f"[WARN] 시장지수 다운로드 실패: {e}")
    regime = latest_regime(classify_regime(market_df)) if market_df else "unknown"

    account = main_module.get_account_state(client, universe=ticker_names)

    # [버그수정] 조회 실패를 "총평가금액 1억, 보유종목 없음"이라는 그럴듯한
    # 가짜 스냅샷으로 둔갑시켜 텔레그램에 보내던 문제 - 실패면 알림 자체를
    # 생략하고 로그로만 남긴다 (다음 주기에 다시 시도됨, 불확실하면 알리지 않는다).
    if account.get("query_failed"):
        print("[WARN] PnL 알림 생략 - 계좌 조회 실패 (다음 주기에 재시도)")
        return

    total_asset = account["total_asset"] or INITIAL_CAPITAL
    try:
        notifier.send_hourly_pnl(
            total_asset=total_asset, initial_capital=INITIAL_CAPITAL,
            holdings=account["holdings"], regime=regime, ticker_names=ticker_names,
        )
    except Exception as e:
        print(f"[WARN] PnL 알림 실패: {e}")


def run_event_scan(
    notifier: TelegramNotifier,
    client: KISMockClient,
    tickers: dict,
    ticker_names: dict,
    factor_scores: dict,
    exposure_state: dict,
):
    """
    이벤트 재스캔 -> 최소품질필터 통과 이벤트에 대해 알림 + (기대순알파>0이면) 자금재배분.
    exposure_state: {"date": 오늘날짜, "used": 오늘 이벤트로 편입한 누적비중}
                     날짜가 바뀌면 자동으로 0으로 리셋된다 (호출부에서 관리).
    """
    market_df = {}
    try:
        market_df = download_universe_recent(MARKET_TICKERS)
    except Exception as e:
        print(f"[WARN] 시장지수 다운로드 실패: {e}")
    regime = latest_regime(classify_regime(market_df)) if market_df else "unknown"

    account = main_module.get_account_state(client, universe=tickers)

    # [버그수정] 계좌조회 실패를 "총평가금액 1억, 보유종목 없음"으로 치환하면
    # 실제 보유현황을 잘못 판단한 채로 이벤트 매매 로직이 도는 위험이 있다
    # (다행히 지금 하위 로직은 대부분 안전하게 무동작으로 귀결되지만, 우연에
    # 기대지 않고 아예 이번 사이클을 건너뛴다 - 불확실하면 매매하지 않는다는 원칙).
    if account.get("query_failed"):
        print("[WARN] 이벤트 스캔 생략 - 계좌 조회 실패 (다음 주기에 재시도)")
        return

    current_weights = {h["ticker"]: h["weight"] for h in account["holdings"]}
    current_qty = {h["ticker"]: h["qty"] for h in account["holdings"]}
    total_asset = account["total_asset"] or INITIAL_CAPITAL

    try:
        price_df = download_universe_recent(tickers)
        kospi_df = market_df.get("^KS11", pd.DataFrame()) if market_df else pd.DataFrame()
        events = scan_all_events(price_df, kospi_df)
        seen = _load_seen_events()
        new_events = [ev for ev in events if _event_id(ev) not in seen]

        for ev in new_events:
            seen.add(_event_id(ev))
            # [버그수정] 예전엔 이 루프가 다 끝나야(233행 근처) 한 번에 저장했는데,
            # 알림은 이벤트 하나 처리할 때마다 즉시 나가다 보니, 루프 도중에
            # 끊기면(정지버튼/타임아웃/예외) "알림은 이미 나갔는데 저장은 하나도
            # 안 된" 상태가 되어 다음 실행에서 전부 다시 신규 이벤트로 착각해
            # 중복 알림이 나가는 문제가 실전에서 확인됐다. 이제 이벤트 하나
            # 처리(=seen에 추가)할 때마다 즉시 디스크에 저장해서, 중간에 끊겨도
            # 그때까지 처리한 것만큼은 "이미 봤다"는 기록이 안전하게 남는다.
            _save_seen_events(seen)
            # [Stage 3] Strong/Medium 라벨은 더 이상 매매게이트가 아니다 (Quality Score가
            # 미래수익과 단조관계 없음이 확인됨). 최소 노이즈필터(EVENT_MIN_SCORE_FOR_ANY_ACTION)
            # 만 통과하면 알림은 보내고, 실제 매매 여부/크기는 compute_event_driven_reallocation
            # 내부의 실측 기대순알파 계산이 결정한다 (0 이하면 알아서 매매 안 함).
            from config import EVENT_MIN_SCORE_FOR_ANY_ACTION
            if ev["quality_score"] < EVENT_MIN_SCORE_FOR_ANY_ACTION:
                continue  # 노이즈 수준 - 알림도 생략

            notifier.send_event_alert(ev, ticker_names)

            if exposure_state["used"] >= EVENT_TOTAL_EXPOSURE_CAP:
                print(f"[INFO] Event Total Exposure Cap({EVENT_TOTAL_EXPOSURE_CAP*100:.0f}%) 도달 - "
                      f"'{ev['ticker']}' 이벤트는 알림만 하고 자금재배분 생략")
                continue

            realloc_orders = compute_event_driven_reallocation(
                ev, current_weights, factor_scores, current_regime=regime,
                available_cash_weight=(account["cash_available"] / total_asset) if total_asset else 0.0)
            if not realloc_orders:
                continue

            # 이번 편입으로 Cap을 넘으면, 넘지 않는 선까지만 자금재배분 (단순 절삭 baseline)
            buy_order = next((o for o in realloc_orders if o["action"] == "BUY"), None)
            if buy_order:
                remaining_capacity = EVENT_TOTAL_EXPOSURE_CAP - exposure_state["used"]
                if buy_order["delta"] > remaining_capacity:
                    print(f"[INFO] '{ev['ticker']}' 편입폭이 남은 Exposure Cap({remaining_capacity*100:.1f}%p)"
                          f"을 초과해 절삭됨 (원래 {buy_order['delta']*100:.1f}%p)")
                    continue  # 절삭 로직 정교화는 TODO - 이번 단계는 "넘으면 생략"으로 안전하게 처리
                exposure_state["used"] += buy_order["delta"]

            notify_names = {**ticker_names, **ETF_TICKERS}
            import config as _cfg  # 콜랩에서 config.EVENT_ORDERS_SIGNAL_ONLY를 바꿔도 즉시 반영되도록 동적 참조
            order_plans = main_module.execute_orders(
                client, notifier, realloc_orders, notify_names, regime,
                total_asset, account["cash_available"], current_qty,
                force_signal_only=bool(getattr(_cfg, "EVENT_ORDERS_SIGNAL_ONLY", False)),
            )
            # [Stage 5] current_weights를 주문 "의도"만으로 내부적으로 앞당겨 바꾸지 않는다
            # (target != actual 원칙). 실제 상태는 다음 사이클의 잔고조회에서만 갱신된다.
            # 단, 이번 사이클 안에서 다음 이벤트가 "이미 판 종목을 또 팔려는" 중복은
            # order_engine의 보유수량 한도 체크가 자연히 막아준다.

        _save_seen_events(seen)
        print(f"[INFO] 이벤트 스캔: 전체 {len(events)}건, 신규 {len(new_events)}건, "
              f"오늘 누적 이벤트 편입 {exposure_state['used']*100:.1f}% / {EVENT_TOTAL_EXPOSURE_CAP*100:.0f}%")
    except Exception as e:
        print(f"[WARN] 이벤트 스캔/재배분 실패: {e}")


def load_last_rebalance_date():
    """[Stage 6 버그수정] rebalanced_today를 메모리에만 두면, 콜랩 세션이
    재시작될 때마다(끊김/재접속 등) "오늘 아직 안 했다"고 착각해서 전체
    리밸런싱이 하루에 여러 번 실행되는 문제가 실제로 발생했다. 파일에
    기록해서 재시작해도 "오늘 이미 했다"는 사실을 기억하게 한다."""
    from config import LAST_REBALANCE_DATE_PATH
    if not os.path.exists(LAST_REBALANCE_DATE_PATH):
        return None
    try:
        with open(LAST_REBALANCE_DATE_PATH, "r", encoding="utf-8") as f:
            date_str = json.load(f).get("date")
        return pd.Timestamp(date_str).date() if date_str else None
    except Exception:
        return None


def save_last_rebalance_date(date):
    from config import LAST_REBALANCE_DATE_PATH
    with open(LAST_REBALANCE_DATE_PATH, "w", encoding="utf-8") as f:
        json.dump({"date": str(date)}, f)


def run_market_hours_loop(
    kis_app_key: str,
    kis_app_secret: str,
    kis_account_no: str,
    telegram_token: str,
    telegram_chat_id: str,
    use_full_universe: bool = True,
    include_rebalance: bool = True,
):
    """
    메인 루프. 콜랩/서버에서 이 함수 하나만 호출하면 계속 돈다.

    [사용자 지시 반영] "일주일에 한 번 리밸런싱 세트"와 "매일 돌리는 세트(리밸런싱만
    빼고 나머지 동일)"를 아예 별개로 나눈다 - 날짜 계산 로직 없이 단순하게:
        - include_rebalance=True  : 이 함수 안에서 리밸런싱까지 자동으로 실행
                                     (주 1회, 원하는 날 이 옵션으로 실행)
        - include_rebalance=False : 리밸런싱 블록 자체를 통째로 건너뜀 - 이벤트
                                     스캔/포지션재검증/PnL/Reconciliation만 매일 실행
                                     (평소엔 이걸로 매일 실행하면 됨)
    리밸런싱 자체가 필요할 때는 main.run_daily_pipeline()을 이 루프와 별개로
    직접 호출해도 된다(이게 바로 "주간 세트" 역할) - 이 파라미터는 "루프 안에서
    자동으로도 하고 싶을 때"를 위한 옵션일 뿐이다.
    """
    notifier = TelegramNotifier(telegram_token, telegram_chat_id)
    client = KISMockClient(kis_app_key, kis_app_secret, kis_account_no)

    if use_full_universe:
        tickers, imap = universe_module.get_universe()
    else:
        from config import SMOKE_TEST_TICKERS
        tickers, imap = SMOKE_TEST_TICKERS, industry_map_module.INDUSTRY_MAP

    # [Stage 5] Restart Recovery: 프로그램이 재시작돼도 실제 계좌상태를 그대로
    # 신뢰할 수 있도록, 시작하자마자 KIS 실제잔고를 조회해서 확인만 한다.
    # (매도 이벤트/Exit-Risk 엔진은 제거했으므로 별도 포지션 추적/편입은 안 함 -
    # 원래 구조대로 "현재 보유 = KIS 실제잔고"만 보고 판단한다.)
    print("[INFO] Restart Recovery: KIS 잔고조회로 현재상태 확인 중...")
    account = main_module.get_account_state(client, universe=tickers)
    actual_weights = {h["ticker"]: h["weight"] for h in account["holdings"]}
    print(f"[INFO] Restart Recovery 완료: 실제보유 {len(actual_weights)}종목")

    mode_label = "일간세트(리밸런싱 제외)" if not include_rebalance else "주간세트포함(자동 리밸런싱 O)"
    import config as _cfg
    mode_label += (" / 이벤트매수: 알림만(주문X)" if getattr(_cfg, "EVENT_ORDERS_SIGNAL_ONLY", False)
                   else " / 이벤트매수: 실제주문")
    notifier.send(f"[시작] 장중 모니터링 시작 - {mode_label} (유니버스 {len(tickers)}종목, "
                  f"실보유 {len(actual_weights)}종목)")

    # [버그수정] 이벤트 매수 자금조달("팩터점수 가장 낮은 보유종목부터 매도")이 작동하려면
    # 팩터점수가 있어야 한다. 매일 세트에서는 리밸런싱이 안 돌아서 끝까지 비어있었다.
    def _refresh_factor_scores():
        try:
            scores = main_module.compute_latest_factor_scores(tickers, imap)
            print(f"[INFO] 팩터점수 갱신 완료: {len(scores)}종목 (이벤트 매수 자금조달 순위용)")
            return scores
        except Exception as e:
            print(f"[WARN] 팩터점수 계산 실패 - 이벤트 매수 시 매도순위가 부정확할 수 있음: {e}")
            return {}

    factor_scores = _refresh_factor_scores()
    factor_scores_date = now_kst().date()

    # [버그수정] event_regime_stats.json이 없으면 expected_net_alpha가 전부 None이 되어
    # 이벤트 매수가 "조용히" 전부 막힌다(에러 없이 알림만 옴 - 실전에서 실제로 겪음).
    # 시작 시 확인해서 눈에 보이게 경고한다.
    from config import EVENT_STATS_CACHE_PATH
    if not os.path.exists(EVENT_STATS_CACHE_PATH):
        warn = ("[경고] event_regime_stats.json 없음 - 이벤트 알림은 오지만 매수 판단이 전부 막힙니다. "
                "research_engine.run_event_research()를 먼저 실행하세요.")
        print(warn)
        try:
            notifier.send(warn)
        except Exception:
            pass

    rebalanced_today = load_last_rebalance_date() if include_rebalance else None
    if include_rebalance and rebalanced_today:
        days_elapsed = (now_kst().date() - rebalanced_today).days
        if days_elapsed < REBALANCE_INTERVAL_DAYS:
            print(f"[INFO] 마지막 리밸런싱: {rebalanced_today} ({days_elapsed}일 전) - "
                  f"{REBALANCE_INTERVAL_DAYS}일 주기라 아직 재실행 안 함 (재시작해도 유지됨)")
    next_pnl_time = now_kst()
    next_event_scan_time = now_kst()
    next_reconciliation_time = now_kst()
    exposure_state = {"date": now_kst().date(), "used": 0.0}

    while True:
        now = now_kst()

        if exposure_state["date"] != now.date():
            exposure_state = {"date": now.date(), "used": 0.0}  # 날짜 바뀌면 Exposure Cap 리셋

        if factor_scores_date != now.date() and _in_market_hours(now):
            factor_scores = _refresh_factor_scores()  # 하루 1번 팩터점수 갱신
            factor_scores_date = now.date()

        if not _in_market_hours(now):
            print(f"[INFO] 장 시간 아님 ({now}). {POLL_INTERVAL_SEC}초 후 재확인.")
            time.sleep(POLL_INTERVAL_SEC)
            continue

        if include_rebalance:
            # [사용자 지시 반영] 팩터 리밸런싱을 "매일"이 아니라 "마지막 실행 후
            # REBALANCE_INTERVAL_DAYS일 지났는지"로 판단한다. 매일 순위가 조금씩
            # 바뀌면서 경계선 종목이 매일 교체돼 수수료만 나가는 걸 막기 위함.
            # (이벤트 스캔/포지션 재검증은 이 주기와 무관하게 계속 1시간마다 돈다 -
            # 아래와 별개 코드). include_rebalance=False면 이 블록 자체가 안 돈다.
            rebalance_time = dtime(hour=REBALANCE_HOUR, minute=0)
            days_since_last = (now.date() - rebalanced_today).days if rebalanced_today else None
            should_rebalance = (rebalanced_today is None) or (days_since_last >= REBALANCE_INTERVAL_DAYS)
            if now.time() >= rebalance_time and should_rebalance:
                print(f"[INFO] 리밸런싱 주기 도래(마지막 실행: {rebalanced_today}, "
                      f"{REBALANCE_INTERVAL_DAYS}일 주기) - 전체 파이프라인 실행")
                try:
                    result = main_module.run_daily_pipeline(
                        kis_app_key=kis_app_key, kis_app_secret=kis_app_secret,
                        kis_account_no=kis_account_no, telegram_token=telegram_token,
                        telegram_chat_id=telegram_chat_id, tickers=tickers, industry_map=imap,
                    )
                    factor_scores = (result.get("factor_scores_all")
                                     or main_module.ranking_to_score_dict(result["ranking"]))
                except Exception as e:
                    print(f"[WARN] 전체 파이프라인 실행 실패: {e}")
                rebalanced_today = now.date()  # 실패했어도 재시도 폭주는 막음 (다음 주기까지 대기)
                save_last_rebalance_date(rebalanced_today)  # 재시작해도 기억하도록 파일에도 기록

        if now >= next_pnl_time:
            run_pnl_check(notifier, client, tickers)
            next_pnl_time = now_kst() + pd.Timedelta(minutes=PNL_NOTIFY_INTERVAL_MIN)

        if now >= next_event_scan_time:
            run_event_scan(notifier, client, tickers, tickers, factor_scores, exposure_state)
            next_event_scan_time = now_kst() + pd.Timedelta(minutes=EVENT_SCAN_INTERVAL_MIN)

        if now >= next_reconciliation_time:
            run_reconciliation(client, tickers)
            next_reconciliation_time = now_kst() + pd.Timedelta(minutes=RECONCILIATION_INTERVAL_MIN)

        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    print("이 파일은 콜랩/서버에서 run_market_hours_loop()를 호출하는 방식으로 쓴다.")
