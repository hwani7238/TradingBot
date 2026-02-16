from __future__ import annotations

import hashlib
import hmac
import math
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional
from urllib.parse import urlencode

import requests


MAINNET_BASE_URL = "https://fapi.binance.com"
TESTNET_BASE_URL = "https://testnet.binancefuture.com"


@dataclass
class SymbolRules:
    min_qty: float
    step_size: float
    tick_size: float
    qty_precision: int
    price_precision: int
    min_price: float
    max_price: float


def round_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.floor(value / step) * step


def ceil_to_step(value: float, step: float) -> float:
    if step <= 0:
        return value
    return math.ceil(value / step) * step


def _decimals_from_step(step: float) -> int:
    s = f"{step:.12f}".rstrip("0").rstrip(".")
    if "." not in s:
        return 0
    return len(s.split(".")[1])


def format_to_precision(value: float, decimals: int) -> str:
    d = max(0, int(decimals))
    text = f"{value:.{d}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text


class BinanceFuturesClient:
    def __init__(
        self,
        api_key: str,
        api_secret: str,
        *,
        testnet: bool = True,
        timeout: int = 15,
    ) -> None:
        if not api_key or not api_secret:
            raise ValueError("API key and secret are required.")
        self.api_secret = api_secret
        self.timeout = timeout
        self.base_url = TESTNET_BASE_URL if testnet else MAINNET_BASE_URL
        self.session = requests.Session()
        self.session.headers.update({"X-MBX-APIKEY": api_key})

    def _sign_params(self, params: Dict[str, Any]) -> Dict[str, Any]:
        payload = dict(params)
        payload["timestamp"] = int(time.time() * 1000)
        payload.setdefault("recvWindow", 5000)
        query = urlencode(payload, doseq=True)
        signature = hmac.new(self.api_secret.encode("utf-8"), query.encode("utf-8"), hashlib.sha256).hexdigest()
        payload["signature"] = signature
        return payload

    def _request(self, method: str, path: str, params: Optional[Dict[str, Any]] = None, *, signed: bool = False) -> Any:
        payload = dict(params or {})
        if signed:
            payload = self._sign_params(payload)
        url = f"{self.base_url}{path}"

        retries = 0
        while True:
            if method in {"GET", "DELETE"}:
                resp = self.session.request(method, url, params=payload, timeout=self.timeout)
            else:
                resp = self.session.request(method, url, data=payload, timeout=self.timeout)

            if resp.status_code < 400:
                if not resp.text:
                    return {}
                return resp.json()

            txt = resp.text or ""
            if resp.status_code in {418, 429} and retries < 3:
                # Rate-limit or temporary ban: sleep and retry.
                wait_s = 30.0
                m = re.search(r"banned until (\d+)", txt)
                if m:
                    try:
                        until_ms = int(m.group(1))
                        now_ms = int(time.time() * 1000)
                        wait_s = max(5.0, min(300.0, (until_ms - now_ms) / 1000.0))
                    except Exception:
                        wait_s = 30.0
                time.sleep(wait_s)
                retries += 1
                continue

            raise RuntimeError(f"Binance API error {resp.status_code}: {txt}")

    def klines(
        self,
        symbol: str,
        interval: str,
        *,
        start_time: Optional[int] = None,
        end_time: Optional[int] = None,
        limit: int = 1500,
    ) -> Any:
        params: Dict[str, Any] = {"symbol": symbol, "interval": interval, "limit": limit}
        if start_time is not None:
            params["startTime"] = int(start_time)
        if end_time is not None:
            params["endTime"] = int(end_time)
        return self._request("GET", "/fapi/v1/klines", params)

    def exchange_info(self, symbol: str) -> Dict[str, Any]:
        data = self._request("GET", "/fapi/v1/exchangeInfo", {"symbol": symbol})
        symbols = data.get("symbols", [])
        if not symbols:
            raise RuntimeError(f"No symbol info found for {symbol}.")
        return symbols[0]

    def symbol_rules(self, symbol: str) -> SymbolRules:
        info = self.exchange_info(symbol)
        min_qty = 0.0
        step_size = 0.0
        tick_size = 0.0
        min_price = 0.0
        max_price = 0.0
        qty_precision = int(info.get("quantityPrecision", 8))
        price_precision = int(info.get("pricePrecision", 8))
        for f in info.get("filters", []):
            if f.get("filterType") == "LOT_SIZE":
                min_qty = float(f.get("minQty", "0"))
                step_size = float(f.get("stepSize", "0"))
            elif f.get("filterType") == "PRICE_FILTER":
                tick_size = float(f.get("tickSize", "0"))
                min_price = float(f.get("minPrice", "0"))
                max_price = float(f.get("maxPrice", "0"))
        if step_size <= 0:
            raise RuntimeError("Invalid symbol step size from exchange info.")
        qty_precision = min(qty_precision, _decimals_from_step(step_size))
        if tick_size > 0:
            price_precision = min(price_precision, _decimals_from_step(tick_size))
        return SymbolRules(
            min_qty=min_qty,
            step_size=step_size,
            tick_size=tick_size,
            qty_precision=qty_precision,
            price_precision=price_precision,
            min_price=min_price,
            max_price=max_price,
        )

    def mark_price(self, symbol: str) -> float:
        data = self._request("GET", "/fapi/v1/premiumIndex", {"symbol": symbol})
        return float(data["markPrice"])

    def usdt_balance(self) -> float:
        rows = self._request("GET", "/fapi/v2/balance", signed=True)
        for row in rows:
            if row.get("asset") == "USDT":
                return float(row.get("balance", 0.0))
        raise RuntimeError("USDT balance not found.")

    def position_amount(self, symbol: str) -> float:
        row = self.position_risk(symbol)
        return float(row.get("positionAmt", 0.0))

    def position_risk(self, symbol: str) -> Dict[str, Any]:
        rows = self._request("GET", "/fapi/v2/positionRisk", {"symbol": symbol}, signed=True)
        if isinstance(rows, list):
            if not rows:
                return {"positionAmt": "0", "entryPrice": "0"}
            return rows[0]
        return rows

    def open_orders(self, symbol: str) -> Any:
        return self._request("GET", "/fapi/v1/openOrders", {"symbol": symbol}, signed=True)

    def cancel_all_orders(self, symbol: str) -> Any:
        return self._request("DELETE", "/fapi/v1/allOpenOrders", {"symbol": symbol}, signed=True)

    def set_leverage(self, symbol: str, leverage: int) -> Any:
        return self._request("POST", "/fapi/v1/leverage", {"symbol": symbol, "leverage": leverage}, signed=True)

    def create_market_order(self, symbol: str, side: str, quantity: float, reduce_only: bool = False) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": quantity,
        }
        if reduce_only:
            params["reduceOnly"] = "true"
        return self._request("POST", "/fapi/v1/order", params, signed=True)

    def create_close_order(
        self,
        symbol: str,
        side: str,
        *,
        order_type: str,
        stop_price: float,
    ) -> Dict[str, Any]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "closePosition": "true",
            "stopPrice": stop_price,
            "workingType": "MARK_PRICE",
        }
        return self._request("POST", "/fapi/v1/order", params, signed=True)
