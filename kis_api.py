"""
kis_api.py
==========
한국투자증권 모의투자 REST API 래퍼.

인증/현재가/매수/매도/잔고 조회를 하나의 클래스로 묶었다.
Safety Check(주문 전 검사)는 여기서 최종 방어선 역할을 한다 - 이 클래스를
거치지 않고 직접 requests로 주문을 보내지 않도록 한다.

[Stage 1 추가 수정] 토큰 캐싱
KIS는 접근토큰(access_token) 발급에 횟수/주기 제한이 있는데, 기존
authenticate()는 호출될 때마다(콜랩 셀 재실행/런타임 재시작/새
KISMockClient 인스턴스 생성마다) 매번 새 토큰을 요청했다. 디버깅 중
셀을 수십 번 재실행하면서 이 제한에 걸려 403 Forbidden이 발생했다.
-> 토큰을 파일(KIS_TOKEN_CACHE_PATH)에 만료시각과 함께 저장해두고,
   유효기간이 남아있으면 재발급 없이 그대로 재사용한다. KIS 접근토큰은
   보통 발급 후 24시간 정도 유효하다고 안내되므로 이를 기준으로 삼되,
   실제 만료시각은 발급 응답의 expires_in을 그대로 사용해 안전하게 처리한다.
"""

import requests
import json
import os
import time
from datetime import datetime, timedelta
from config import KIS_BASE_URL, MAX_DAILY_ORDER_COUNT

KIS_REQUEST_DELAY_SEC = 0.25  # [TODO-검증] 연속조회시 KIS 모의투자 API 호출제한 회피용 지연
KIS_TOKEN_CACHE_PATH = "kis_token_cache.json"
KIS_TOKEN_SAFETY_MARGIN_SEC = 300  # 만료 5분 전에는 미리 재발급 (경계에서 실패하는 것 방지)


class KISMockClient:
    def __init__(self, app_key: str, app_secret: str, account_no: str, account_product_cd: str = "01"):
        self.app_key = app_key
        self.app_secret = app_secret
        self.account_no = account_no
        self.account_product_cd = account_product_cd
        self.base_url = KIS_BASE_URL
        self._token = None
        self._token_expires_at = None
        self._order_count_today = 0

    # ------------------------------------------------------------------
    # 인증
    # ------------------------------------------------------------------
    def _load_cached_token(self) -> bool:
        """디스크에 아직 유효한 토큰이 있으면 그걸 메모리에 올리고 True 반환."""
        if not os.path.exists(KIS_TOKEN_CACHE_PATH):
            return False
        try:
            with open(KIS_TOKEN_CACHE_PATH, "r", encoding="utf-8") as f:
                cache = json.load(f)
            # app_key가 바뀌었으면(다른 계정) 이 캐시를 쓰면 안 됨
            if cache.get("app_key") != self.app_key:
                return False
            expires_at = datetime.fromisoformat(cache["expires_at"])
            if datetime.now() + timedelta(seconds=KIS_TOKEN_SAFETY_MARGIN_SEC) < expires_at:
                self._token = cache["access_token"]
                self._token_expires_at = expires_at
                print(f"[INFO] 캐시된 KIS 토큰 재사용 (만료: {expires_at})")
                return True
        except Exception as e:
            print(f"[WARN] 토큰 캐시 읽기 실패, 새로 발급 시도: {e}")
        return False

    def _save_token_cache(self, access_token: str, expires_in_sec: int):
        expires_at = datetime.now() + timedelta(seconds=expires_in_sec)
        with open(KIS_TOKEN_CACHE_PATH, "w", encoding="utf-8") as f:
            json.dump({
                "app_key": self.app_key,
                "access_token": access_token,
                "expires_at": expires_at.isoformat(),
            }, f)
        self._token_expires_at = expires_at

    def authenticate(self, force_refresh: bool = False):
        """
        캐시에 유효한 토큰이 있으면 재사용, 없으면(또는 force_refresh=True)
        새로 발급받는다. force_refresh는 토큰 자체가 문제로 확인됐을 때만 쓸 것 -
        불필요한 재발급이 지금 겪은 403의 원인이었다.
        """
        if not force_refresh and self._load_cached_token():
            return self._token

        url = f"{self.base_url}/oauth2/tokenP"
        headers = {"content-type": "application/json"}
        body = {
            "grant_type": "client_credentials",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
        }
        res = requests.post(url, headers=headers, data=json.dumps(body))
        res.raise_for_status()
        data = res.json()
        self._token = data["access_token"]
        self._save_token_cache(self._token, int(data.get("expires_in", 86400)))
        print("[INFO] KIS 토큰 새로 발급 완료")
        return self._token

    def _headers(self, tr_id: str) -> dict:
        if not self._token:
            self.authenticate()
        return {
            "content-type": "application/json",
            "authorization": f"Bearer {self._token}",
            "appkey": self.app_key,
            "appsecret": self.app_secret,
            "tr_id": tr_id,
        }

    # ------------------------------------------------------------------
    # 조회
    # ------------------------------------------------------------------
    def get_current_price(self, stock_code: str) -> dict:
        url = f"{self.base_url}/uapi/domestic-stock/v1/quotations/inquire-price"
        headers = self._headers("FHKST01010100")
        params = {"fid_cond_mrkt_div_code": "J", "fid_input_iscd": stock_code}
        result = self._request_with_retry("get", url, headers=headers, params=params)
        return result.get("output", {})

    def get_balance(self) -> dict:
        """계좌 잔고 조회. 반환값에서 output1=보유종목 리스트, output2=예수금 등 계좌 요약."""
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-balance"
        headers = self._headers("VTTC8434R")
        params = {
            "CANO": self.account_no,
            "ACNT_PRDT_CD": self.account_product_cd,
            "AFHR_FLPR_YN": "N", "OFL_YN": "", "INQR_DVSN": "02",
            "UNPR_DVSN": "01", "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N", "PRCS_DVSN": "01",
            "CTX_AREA_FK100": "", "CTX_AREA_NK100": "",
        }
        return self._request_with_retry("get", url, headers=headers, params=params)

    def get_current_prices(self, stock_codes: list) -> dict:
        """
        여러 종목의 현재가를 한 번에 조회 (KIS는 단건 조회 API만 있어 순회 호출).
        {stock_code: price(float)} 반환. 실패한 종목은 결과에서 제외.

        연속 호출 사이 KIS_REQUEST_DELAY_SEC만큼 쉬고, 실패하면 한 번 더
        재시도한다 (모의투자 API가 너무 빠른 연속호출에서 가끔 응답을 놓치는
        현상이 실제로 확인됨 - 안전장치로 여기서 걸러지긴 하지만, 애초에
        재시도로 성공률을 높이는 게 더 낫다).
        """
        prices = {}
        for i, code in enumerate(stock_codes):
            if i > 0:
                time.sleep(KIS_REQUEST_DELAY_SEC)
            price = self._get_single_price_with_retry(code)
            if price:
                prices[code] = price
        return prices

    def _get_single_price_with_retry(self, code: str, retries: int = 1) -> float:
        for attempt in range(retries + 1):
            try:
                output = self.get_current_price(code)
                price = float(output.get("stck_prpr", 0) or 0)
                if price > 0:
                    return price
                print(f"[WARN] {code} 현재가 응답은 왔으나 0원 (attempt {attempt+1})")
            except Exception as e:
                print(f"[WARN] {code} 현재가 조회 실패 (attempt {attempt+1}): {e}")
            if attempt < retries:
                time.sleep(KIS_REQUEST_DELAY_SEC * 2)
        return 0.0

    def get_buying_power(self, stock_code: str = "005930", ord_unpr: str = "0") -> dict:
        """
        [실측 확인 완료] [국내주식] 주문/계좌 > 매수가능조회.
        endpoint: /uapi/domestic-stock/v1/trading/inquire-psbl-order (모의투자 tr_id: VTTC8908R)
        응답의 output.ord_psbl_cash(주문가능현금)가 실제 사용 가능한 현금이다 -
        get_balance()의 dnca_tot_amt(예수금총액)는 당일 매수분을 실시간 반영 안
        해서 실전에서 부정확했던 것으로 확인됨(2026-09-21).
        PDNO/주문단가가 요청 파라미터로 필요하지만 반환되는 현금 자체는 계좌
        전체 기준이라, 유동성 좋은 임의 종목코드(기본 삼성전자)로 조회해도 된다.
        """
        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-psbl-order"
        headers = self._headers("VTTC8908R")
        params = {
            "CANO": self.account_no,
            "ACNT_PRDT_CD": self.account_product_cd,
            "PDNO": stock_code,
            "ORD_UNPR": str(ord_unpr),
            "ORD_DVSN": "01",   # 시장가 (실제 주문에 쓰는 방식과 동일하게 맞춤)
            "CMA_EVLU_AMT_ICLD_YN": "N",
            "OVRS_ICLD_YN": "N",
        }
        return self._request_with_retry("get", url, headers=headers, params=params)

    def get_account_summary(self) -> dict:
        """
        잔고조회 결과를 order_engine/notifier가 바로 쓸 수 있는 형태로 정리.
        output1/output2 필드명은 KIS 공식 필드 그대로 사용한다 (추측 금지 원칙,
        tot_evlu_amt=총평가금액). 주문가능현금은 get_buying_power()(매수가능조회)로
        구한다 - get_balance()의 dnca_tot_amt는 당일 매수분 반영이 부정확해서
        (실전 확인됨) 폐기하고, 이 API 실패시에만 dnca_tot_amt로 보수적 fallback.
        """
        balance = self.get_balance()
        if balance.get("rt_cd") != "0":
            return {"total_asset": 0.0, "cash_available": 0.0, "holdings": []}

        summary = balance.get("output2", [{}])[0]
        total_asset = float(summary.get("tot_evlu_amt", 0) or 0)

        try:
            bp = self.get_buying_power()
            cash_available = float(bp.get("output", {}).get("ord_psbl_cash", 0) or 0)
        except Exception as e:
            print(f"[WARN] 매수가능조회(get_buying_power) 실패, 예수금총액으로 대체(부정확할 수 있음): {e}")
            cash_available = float(summary.get("dnca_tot_amt", 0) or 0)

        holdings = []
        for h in balance.get("output1", []):
            qty = int(h.get("hldg_qty", 0) or 0)
            if qty <= 0:
                continue
            eval_amt = float(h.get("evlu_amt", 0) or 0)
            holdings.append({
                "ticker": h.get("pdno"),
                "name": h.get("prdt_name"),
                "qty": qty,
                "current_price": float(h.get("prpr", 0) or 0),
                "eval_amount": eval_amt,
                "weight": (eval_amt / total_asset) if total_asset else 0.0,
            })

        return {"total_asset": total_asset, "cash_available": cash_available, "holdings": holdings}

    def get_current_weights(self, total_asset: float = None) -> dict:
        """보유종목을 {ticker: 비중} 형태로 변환 (portfolio.py 에서 바로 사용 가능)."""
        balance = self.get_balance()
        if balance.get("rt_cd") != "0":
            return {}
        holdings = balance.get("output1", [])
        if total_asset is None:
            summary = balance.get("output2", [{}])[0]
            total_asset = float(summary.get("tot_evlu_amt", 0) or 0)
        if not total_asset:
            return {}
        weights = {}
        for h in holdings:
            qty = int(h.get("hldg_qty", 0) or 0)
            if qty <= 0:
                continue
            eval_amt = float(h.get("evlu_amt", 0) or 0)
            weights[h["pdno"]] = eval_amt / total_asset
        return weights

    # ------------------------------------------------------------------
    # 주문
    # ------------------------------------------------------------------
    def _safety_check(self, stock_code: str, qty: int) -> tuple:
        """주문 전 최소한의 안전장치. (config.py 22번 항목 참고, 필요시 항목 추가)"""
        if qty <= 0:
            return False, "주문수량이 0 이하"
        if self._order_count_today >= MAX_DAILY_ORDER_COUNT:
            return False, f"일일 최대 주문횟수({MAX_DAILY_ORDER_COUNT}) 초과"
        if not stock_code or len(stock_code) != 6:
            return False, "종목코드 형식 오류"
        return True, "OK"

    def _order(self, stock_code: str, qty: int, tr_id: str, order_type: str) -> dict:
        ok, msg = self._safety_check(stock_code, qty)
        if not ok:
            return {"rt_cd": "-1", "msg1": f"[SAFETY CHECK 실패] {msg}"}

        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/order-cash"
        headers = self._headers(tr_id)
        body = {
            "CANO": self.account_no,
            "ACNT_PRDT_CD": self.account_product_cd,
            "PDNO": stock_code,
            "ORD_DVSN": "01",   # 시장가
            "ORD_QTY": str(qty),
            "ORD_UNPR": "0",
        }
        try:
            result = self._request_with_retry("post", url, headers=headers, data=json.dumps(body))
        except Exception as e:
            return {"rt_cd": "-1", "msg1": f"[네트워크 오류] {e}"}
        self._order_count_today += 1
        return result

    def _request_with_retry(self, method: str, url: str, retries: int = 1, timeout: int = 10, **kwargs) -> dict:
        """
        [Stage 5] KIS/네트워크 일시 장애에도 프로그램 전체가 죽지 않도록 하는 최소 재시도.
        재시도까지 실패하면 예외를 그대로 올려서(호출부가 잡아서 NO ACTION 처리하도록),
        "불확실하면 아무것도 안 한다"는 원칙을 지킨다 - 여기서 임의로 성공한 척하지 않는다.
        """
        last_err = None
        for attempt in range(retries + 1):
            try:
                fn = requests.post if method == "post" else requests.get
                res = fn(url, timeout=timeout, **kwargs)
                res.raise_for_status()
                return res.json()
            except Exception as e:
                last_err = e
                print(f"[WARN] API 요청 실패 (attempt {attempt+1}/{retries+1}): {e}")
                if attempt < retries:
                    time.sleep(1)
        raise last_err

    def buy(self, stock_code: str, qty: int) -> dict:
        return self._order(stock_code, qty, "VTTC0802U", "BUY")

    def sell(self, stock_code: str, qty: int) -> dict:
        return self._order(stock_code, qty, "VTTC0801U", "SELL")

    def get_daily_fills(self, start_date: str = None, end_date: str = None, stock_code: str = "") -> dict:
        """
        체결확인용: [국내주식] 주문/계좌 > 주식일별주문체결(현황)조회.
        엔드포인트/tr_id/요청파라미터는 KIS 공식 문서로 확인함(모의투자는 VTTC8001R).
        endpoint: /uapi/domestic-stock/v1/trading/inquire-daily-ccld

        [실측 확인 완료] output1(체결 내역 리스트)은 모의투자에서 빈 배열로 오지만,
        output2(당일 집계)의 필드로 판정 가능함을 실제 응답으로 확인함
        (check_fill_status() 참고). 이 함수 자체는 raw response 그대로 반환한다.
        """
        from datetime import datetime as _dt
        today = _dt.today().strftime("%Y%m%d")
        start_date = start_date or today
        end_date = end_date or today

        url = f"{self.base_url}/uapi/domestic-stock/v1/trading/inquire-daily-ccld"
        headers = self._headers("VTTC8001R")
        params = {
            "CANO": self.account_no,
            "ACNT_PRDT_CD": self.account_product_cd,
            "INQR_STRT_DT": start_date,
            "INQR_END_DT": end_date,
            "SLL_BUY_DVSN_CD": "00",   # 00:전체
            "INQR_DVSN": "00",
            "PDNO": stock_code,
            "CCLD_DVSN": "00",         # 00:전체(체결+미체결)
            "ORD_GNO_BRNO": "",
            "ODNO": "",
            "INQR_DVSN_3": "00",
            "INQR_DVSN_1": "0",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        }
        return self._request_with_retry("get", url, headers=headers, params=params)

    def order_status_from_response(self, response: dict) -> str:
        """
        buy()/sell() 응답의 rt_cd만으로 판단 가능한 최소 상태.
        "0"이면 주문이 정상 접수된 것(ACCEPTED)이지, 체결된 것(FILLED)이 아니다.
        """
        from order_engine import ORDER_ACCEPTED, ORDER_FAILED
        if not response or response.get("rt_cd") != "0":
            return ORDER_FAILED
        return ORDER_ACCEPTED

    def order_id_from_response(self, response: dict) -> str:
        """주문 응답에서 주문번호(ODNO)를 뽑는다. KIS 주문 응답의 관례적 필드명 -
        output.ODNO는 다수의 공개 예제/래퍼 라이브러리에서 공통으로 쓰이는 걸
        확인함(체결조회 output1 필드와 달리 이건 비교적 널리 확인된 필드)."""
        if not response:
            return None
        return (response.get("output") or {}).get("ODNO")

    def _get_daily_totals(self, stock_code: str) -> tuple:
        """output2의 당일 누적 (총주문수량, 총체결수량, 총체결금액)을 반환. 실패 시 (0,0,0.0)."""
        try:
            raw = self.get_daily_fills(stock_code=stock_code)
            output2 = raw.get("output2", {})
            if isinstance(output2, list):  # 방어: 혹시 리스트로 오는 경우 대비
                output2 = output2[0] if output2 else {}
            ord_qty = int(float(output2.get("tot_ord_qty", 0) or 0))
            ccld_qty = int(float(output2.get("tot_ccld_qty", 0) or 0))
            ccld_amt = float(output2.get("tot_ccld_amt", 0) or 0)
            return ord_qty, ccld_qty, ccld_amt
        except Exception as e:
            print(f"[WARN] 당일누적 조회 실패: {e}")
            return 0, 0, 0.0

    def check_fill_status(self, order_id: str, stock_code: str, baseline: tuple = None,
                           expected_qty: int = None) -> tuple:
        """
        실제 체결수량/체결가 판정.

        [실측 확인 + 보완 완료] output1(주문별 상세내역)은 모의투자에서 빈 배열로
        오지만, output2(당일 누적 집계)의 세 필드로 판정 가능함을 확인했다:
            tot_ord_qty  : 총주문수량 (당일 누적)
            tot_ccld_qty : 총체결수량 (당일 누적)
            tot_ccld_amt : 총체결금액 (당일 누적, 매수/매도 구분 없이 단순 합산)

        [한계 보완] 이 값들은 "오늘 이 종목의 전체 누적"이라 하루에 같은 종목을
        두 번 이상 매매하면 이전 거래분까지 섞여 들어온다 (실측으로 확인됨 -
        매수 1주+매도 2주 했더니 tot_ccld_qty=3으로 합산되어 나왔음).
        그래서 이 함수는 "주문 직전 baseline"과의 **차분(delta)** 으로 이번
        주문분만 골라낸다:
            이번 주문 체결수량 = tot_ccld_qty(지금) - tot_ccld_qty(baseline)
            이번 주문 체결금액 = tot_ccld_amt(지금) - tot_ccld_amt(baseline)
            이번 주문 체결가   = 체결금액 / 체결수량 (가중평균, 매수/매도 공통)
        baseline은 main.submit_and_confirm_order()가 주문 전송 직전에
        _get_daily_totals()로 미리 찍어서 넘겨준다. baseline이 없으면(구버전
        호출 등) 당일 누적값을 그대로 쓰되 다건 거래시 부정확할 수 있음을
        감수한다 (baseline 없는 폴백 - 가급적 항상 baseline을 넘길 것).
        """
        from order_engine import ORDER_FILLED, ORDER_PARTIAL_FILLED, ORDER_UNKNOWN
        try:
            _, ccld_qty_now, ccld_amt_now = self._get_daily_totals(stock_code)
            base_ord, base_ccld, base_amt = baseline if baseline else (0, 0, 0.0)

            delta_qty = ccld_qty_now - base_ccld
            delta_amt = ccld_amt_now - base_amt

            if delta_qty <= 0:
                return ORDER_UNKNOWN, None, None  # 아직 이번 주문분 체결 없음

            avg_price = (delta_amt / delta_qty) if delta_qty else None

            if expected_qty:
                if delta_qty >= expected_qty:
                    return ORDER_FILLED, delta_qty, avg_price
                return ORDER_PARTIAL_FILLED, delta_qty, avg_price
            # expected_qty(주문수량)를 모르면 전량/부분 구분을 못하므로 체결된
            # 만큼만 보고 FILLED로 반환 (baseline 없이 호출된 폴백 경로)
            return ORDER_FILLED, delta_qty, avg_price
        except Exception as e:
            print(f"[WARN] 체결조회 실패: {e}")
            return ORDER_UNKNOWN, None, None
        except Exception as e:
            print(f"[WARN] 체결조회 실패: {e}")
            return ORDER_UNKNOWN, None, None
