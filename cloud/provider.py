import json
import os
import re
import time
import threading
from typing import Any, Dict, List, Optional
import httpx

DEFAULT_DOMESTIC_HOST = "api.000666.site"
DEFAULT_ABROAD_HOST = "api.000666.download"
TOKEN_LOOKUP_URL = "https://www.000666.site/apis/api.dataapi.halo.run/v1/token-lookups"
DATAAPI_STATUS_URLS = [
    "https://www.000666.site/apis/api.dataapi.halo.run/v1/dataapi-status",
    "https://data.000666.site/dataapi_status",
    "https://api.000666.site/dataapi_status",
]


def redact(text: str, token: str) -> str:
    if not text:
        return text
    out = text
    if token:
        out = out.replace(token, "***REDACTED***")
    out = re.sub(r"token=[^&\s\"']+", "token=***REDACTED***", out)
    return out


class QuotaError(RuntimeError):
    """Raised when rate limit or daily quota is hit."""

    def __init__(self, message: str, code: str = "quota"):
        super().__init__(message)
        self.code = code


class PermissionErrorAPI(RuntimeError):
    """Raised when interface permission is denied."""

    pass


class DataAPIMCPClient:
    """Thread-safe HTTPS MCP client with strict TLS verification, gzip/zstd, and redaction."""

    def __init__(
        self,
        host: str = DEFAULT_ABROAD_HOST,
        token: Optional[str] = None,
        timeout: float = 45.0,
        max_retries: int = 4,
    ):
        self.host = host
        self._token = (token or os.environ.get("DATAAPI_TOKEN", "")).strip()
        if not self._token:
            raise ValueError("DATAAPI_TOKEN environment variable is not set")
        self.timeout = timeout
        self.max_retries = max_retries
        self._url = f"https://{self.host}/mcp?token={self._token}"
        self._headers = {
            "Accept-Encoding": "gzip, zstd",
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        self._session_id: Optional[str] = None
        self._id_counter = 0
        self._lock = threading.Lock()
        self._local = threading.local()

    def _get_client(self) -> httpx.Client:
        cli = getattr(self._local, "client", None)
        if cli is None or cli.is_closed:
            cli = httpx.Client(
                verify=True,
                timeout=httpx.Timeout(self.timeout, connect=15.0),
                headers=self._headers,
                follow_redirects=False,
                http2=False,
            )
            self._local.client = cli
        return cli

    def _next_id(self) -> int:
        with self._lock:
            self._id_counter += 1
            return self._id_counter

    def _parse_mcp_response(self, resp: httpx.Response) -> Dict[str, Any]:
        ct = (resp.headers.get("content-type") or "").lower()
        text = resp.text
        if "text/event-stream" in ct:
            data_lines = []
            for line in text.splitlines():
                if line.startswith("data:"):
                    data_lines.append(line[5:].strip())
            if not data_lines:
                raise RuntimeError(
                    f"Empty SSE response from {self.host} (status={resp.status_code})"
                )
            return json.loads(data_lines[-1])
        if not text.strip():
            raise RuntimeError(
                f"Empty response from {self.host} (status={resp.status_code})"
            )
        return resp.json()

    def _post_rpc(
        self, method: str, params: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        cli = self._get_client()
        payload = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": method,
            "params": params or {},
        }
        headers = {}
        if self._session_id:
            headers["mcp-session-id"] = self._session_id

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = cli.post(self._url, json=payload, headers=headers)
                if resp.status_code in (429, 502, 503, 504):
                    wait = min(30.0, 1.5 * (2**attempt))
                    if resp.status_code == 429:
                        last_err = QuotaError(
                            f"HTTP 429 from {self.host}", "rate_limit"
                        )
                    else:
                        last_err = RuntimeError(
                            f"HTTP {resp.status_code} from {self.host}"
                        )
                    time.sleep(wait)
                    continue
                if resp.status_code >= 400:
                    body = redact(resp.text[:300], self._token)
                    raise RuntimeError(
                        f"HTTP {resp.status_code} from {self.host}: {body}"
                    )

                sid = resp.headers.get("mcp-session-id")
                if sid:
                    with self._lock:
                        self._session_id = sid

                return self._parse_mcp_response(resp)
            except (httpx.TimeoutException, httpx.TransportError, ValueError) as e:
                last_err = RuntimeError(redact(f"{type(e).__name__}: {e}", self._token))
                if attempt < self.max_retries - 1:
                    time.sleep(min(20.0, 1.0 * (2**attempt)))
                    continue
                raise last_err
        raise last_err or RuntimeError(f"RPC failed on {self.host}")

    def initialize(self) -> Dict[str, Any]:
        data = self._post_rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "tigerboard-downloader", "version": "1.0.0"},
            },
        )
        return data

    def list_tools(self) -> List[Dict[str, Any]]:
        data = self._post_rpc("tools/list", {})
        return data.get("result", {}).get("tools", [])

    def call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        data = self._post_rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in data and data["error"]:
            msg = redact(json.dumps(data["error"], ensure_ascii=False), self._token)
            raise RuntimeError(f"MCP error calling {name}: {msg}")
        res = data.get("result", {})
        if res.get("isError"):
            content_text = self._extract_text(res)
            low = content_text.lower()
            if any(
                k in low
                for k in ["权限", "noaccess", "permission", "unauthorized", "forbidden"]
            ):
                raise PermissionErrorAPI(redact(content_text[:300], self._token))
            if any(
                k in low
                for k in [
                    "每分钟",
                    "minute",
                    "频率",
                    "超速",
                    "rate limit",
                    "too many requests",
                    "429",
                ]
            ):
                raise QuotaError(
                    redact(content_text[:300], self._token), "minute_limit"
                )
            if any(k in low for k in ["每日", "daily", "用完", "额度已满", "quota"]):
                raise QuotaError(redact(content_text[:300], self._token), "daily_limit")
            raise RuntimeError(
                f"Tool error in {name}: {redact(content_text[:400], self._token)}"
            )
        return res

    @staticmethod
    def _extract_text(result: Dict[str, Any]) -> str:
        parts = []
        for item in result.get("content", []):
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
        return "\n".join(parts)

    def _call_tool_json(self, name: str, arguments: Dict[str, Any]) -> Any:
        res = self.call_tool(name, arguments)
        if "structuredContent" in res and res["structuredContent"] is not None:
            return res["structuredContent"]
        txt = self._extract_text(res)
        if not txt.strip():
            return {}
        try:
            return json.loads(txt)
        except ValueError:
            return {"raw_text": txt}

    def list_apis(self) -> Any:
        return self._call_tool_json("list_apis", {})

    def describe_apis(self, apis: List[str]) -> Any:
        return self._call_tool_json("describe_apis", {"api_names": apis[:10]})

    def call_api(
        self,
        api: str,
        params: Optional[Dict[str, Any]] = None,
        fields: Optional[List[str]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
    ) -> Any:
        p = dict(params or {})
        if fields:
            p["fields"] = fields
        if limit is not None:
            p.setdefault("limit", limit)
        if offset is not None:
            p.setdefault("offset", offset)
        args: Dict[str, Any] = {"api_name": api, "params": p}
        return self._call_tool_json("call_api", args)
