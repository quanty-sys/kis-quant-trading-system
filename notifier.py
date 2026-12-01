"""
notifier.py
===========
텔레그램으로 매매 신호/근거/체결결과를 알림으로 보낸다.

설정 방법 (README.md에도 동일 내용 있음):
1. 텔레그램에서 @BotFather 검색 -> /newbot -> 봇 이름 정하면 TOKEN 발급됨
2. 만든 봇을 검색해서 아무 메시지나 먼저 보냄 (예: "hi")
3. 아래 URL을 브라우저로 열어서 chat_id 확인
   https://api.telegram.org/bot<TOKEN>/getUpdates
   -> 응답 JSON에서 "chat":{"id": 123456789} 부분이 chat_id
4. TOKEN, chat_id를 콜랩 Secrets에 TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID로 저장
"""

import requests


class TelegramNotifier:
    def __init__(self, bot_token: str, chat_id: str):
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.api_url = f"https://api.telegram.org/bot{bot_token}/sendMessage"

    def send(self, text: str):
        try:
            res = requests.post(self.api_url, data={"chat_id": self.chat_id, "text": text, "parse_mode": "HTML"})
            res.raise_for_status()
            return True
        except Exception as e:
            print(f"[WARN] 텔레그램 전송 실패: {e}")
            return False

    def send_trade_signal(self, order: dict, ticker_names: dict, regime: str, order_result: dict = None):
        """
        문서 25번 항목 형식을 그대로 따른 신호 알림.
        order: portfolio.explain_reallocation() 결과의 개별 항목 (source/order_status 등 포함)
        order_result: {"status": OrderPlan.status, "order_id": ...} (main.execute_orders가 전달,
                       CREATED/NOT_SUBMITTED면 실질적으로 dry-run과 동일하게 표시)
        """
        name = ticker_names.get(order["ticker"], order["ticker"])
        action_kr = "매수" if order["action"] == "BUY" else "매도"
        source = order.get("source", "-")

        lines = [
            f"<b>[{action_kr} 신호]</b>",
            f"종목: {name} ({order['ticker']})",
            f"현재비중: {order['current_weight']*100:.1f}%",
            f"목표비중: {order['target_weight']*100:.1f}%",
            f"변경: {order['delta']*100:+.1f}%p",
            f"판단주체(source): {source}",
            "",
            f"근거: {order['reason']}",
            f"시장국면(Regime): {regime}",
        ]

        from order_engine import ORDER_NOT_SUBMITTED, ORDER_FAILED, ORDER_ACCEPTED, ORDER_FILLED, ORDER_PARTIAL_FILLED, ORDER_SKIPPED_CASH, ORDER_UNKNOWN
        status = order_result.get("status") if order_result else None
        lines.append("")
        if status is None or status == ORDER_NOT_SUBMITTED:
            lines.append("ℹ️ DRY-RUN/신호전용 모드 - 실제 주문은 전송되지 않았습니다.")
        elif status == ORDER_FAILED:
            lines.append(f"⚠️ 주문 거부/실패 (주문번호 {order_result.get('order_id', '-')})")
        elif status == ORDER_SKIPPED_CASH:
            lines.append("⚠️ 매도미체결로 현금부족 - 이번 사이클 매수 건너뜀 (SKIPPED_CASH)")
        elif status in (ORDER_FILLED, ORDER_PARTIAL_FILLED):
            fill_note = "전량체결" if status == ORDER_FILLED else "부분체결"
            lines.append(f"✅ {fill_note} 확인 (주문번호 {order_result.get('order_id', '-')}, "
                         f"체결가 {order.get('fill_price')}, 체결수량 {order.get('fill_quantity')})")
        elif status == ORDER_UNKNOWN:
            lines.append(f"⏳ 주문 접수됨(주문번호 {order_result.get('order_id', '-')}) - "
                         f"체결여부 아직 확인 안 됨 (다음 Reconciliation에서 실제 잔고로 확인 예정)")
        else:
            lines.append(f"주문상태: {status} (주문번호 {order_result.get('order_id', '-')})")

        self.send("\n".join(lines))

    def send_daily_summary(self, orders: list, regime: str, event_count: int):
        if not orders:
            self.send(f"[일일 요약] 오늘은 리밸런싱 신호 없음. (Regime: {regime}, 감지된 이벤트 {event_count}건)")
            return
        lines = [f"<b>[일일 매매 요약]</b>", f"Regime: {regime} / 이벤트 {event_count}건 감지", ""]
        for o in orders:
            action_kr = "매수" if o["action"] == "BUY" else "매도"
            lines.append(f"- {o['ticker']} {action_kr} {o['delta']*100:+.1f}%p : {o['reason']}")
        self.send("\n".join(lines))

    def send_hourly_pnl(
        self,
        total_asset: float,
        initial_capital: float,
        holdings: list,
        regime: str,
        ticker_names: dict = None,
    ):
        """
        "장중 1시간 간격 수익률 알림" 요청 그대로. scheduler.py가 매 시간마다 호출한다.

        holdings: [{"ticker": "005930", "qty": 10, "eval_amount": ..., "weight": ...}, ...]
                  (kis_api.get_balance()의 output1을 정리한 형태)
        """
        ticker_names = ticker_names or {}
        pnl = total_asset - initial_capital
        pnl_pct = (pnl / initial_capital) * 100 if initial_capital else 0.0
        arrow = "🔺" if pnl > 0 else ("🔻" if pnl < 0 else "➖")

        lines = [
            "<b>[시간별 수익률]</b>",
            f"총평가금액: {total_asset:,.0f}원",
            f"손익: {arrow} {pnl:,.0f}원 ({pnl_pct:+.2f}%)",
            f"시장국면(Regime): {regime}",
        ]

        if holdings:
            lines.append("")
            lines.append("<b>[보유 비중]</b>")
            sorted_holdings = sorted(holdings, key=lambda h: h.get("weight", 0), reverse=True)
            for h in sorted_holdings:
                name = ticker_names.get(h["ticker"], h["ticker"])
                lines.append(f"- {name} ({h['ticker']}): {h.get('weight', 0)*100:.1f}%  "
                             f"{h.get('qty', 0)}주  평가 {h.get('eval_amount', 0):,.0f}원")
        else:
            lines.append("")
            lines.append("보유 종목 없음 (전량 현금)")

        self.send("\n".join(lines))

    def send_event_alert(self, event: dict, ticker_names: dict = None):
        """
        이벤트 실시간 알림. scheduler.py가 "새로 감지된" 이벤트에 대해서만 호출한다
        (같은 이벤트를 매 시간마다 반복 알림하지 않도록 dedup은 scheduler.py에서 처리).
        """
        ticker_names = ticker_names or {}
        name = ticker_names.get(event["ticker"], event["ticker"])
        emoji = {"Strong": "🚨", "Medium": "⚠️", "Watch": "👀"}.get(event["quality_label"], "ℹ️")

        lines = [
            f"{emoji} <b>[이벤트 포착: {event['quality_label']}]</b>",
            f"종목: {name} ({event['ticker']})",
            f"유형: {', '.join(event['event_types'])}",
            f"품질점수: {event['quality_score']}점",
        ]
        if event.get("volume_ratio") is not None:
            lines.append(f"거래량: 평균 대비 {event['volume_ratio']:.1f}배")
        val = event.get("validation", {})
        checks = []
        if val.get("price_confirmation") is not None:
            checks.append(f"가격동반 {'O' if val['price_confirmation'] else 'X'}")
        if val.get("relative_strength") is not None:
            checks.append(f"시장대비초과 {'O' if val['relative_strength'] else 'X'}")
        if checks:
            lines.append(f"검증: {' / '.join(checks)}")

        self.send("\n".join(lines))
