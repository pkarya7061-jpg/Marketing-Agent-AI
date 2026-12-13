"""Gemini API REST client with retry/backoff and thread-safe token usage tracking."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional


@dataclass
class ModelCallRecord:
    provider: str
    model: str
    purpose: str
    case_id: Optional[str]
    prompt_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: int
    status: str


class UsageTracker:
    """Thread-safe accumulator for model calls, tokens, and estimated costs."""

    def __init__(self, input_cost_per_1m: float = 0.075, output_cost_per_1m: float = 0.30) -> None:
        self._lock = threading.Lock()
        self.records: List[ModelCallRecord] = []
        self.input_cost_per_1m = input_cost_per_1m
        self.output_cost_per_1m = output_cost_per_1m

    def record(self, rec: ModelCallRecord) -> None:
        with self._lock:
            self.records.append(rec)

    def summarize(self, num_requests: int) -> Dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        by_model: Dict[str, Dict[str, Any]] = {}
        total_calls = len(recs)
        total_in = 0
        total_out = 0
        total_tok = 0
        for r in recs:
            total_in += r.prompt_tokens
            total_out += r.output_tokens
            total_tok += r.total_tokens
            bucket = by_model.setdefault(
                f"{r.provider}:{r.model}",
                {
                    "provider": r.provider,
                    "model": r.model,
                    "calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "total_tokens": 0,
                    "purposes": {},
                },
            )
            bucket["calls"] += 1
            bucket["input_tokens"] += r.prompt_tokens
            bucket["output_tokens"] += r.output_tokens
            bucket["total_tokens"] += r.total_tokens
            bucket["purposes"][r.purpose] = bucket["purposes"].get(r.purpose, 0) + 1

        est_cost = (total_in / 1_000_000.0) * self.input_cost_per_1m + (
            total_out / 1_000_000.0
        ) * self.output_cost_per_1m

        denom = max(1, num_requests)
        for b in by_model.values():
            b["estimated_cost_usd"] = round(
                (b["input_tokens"] / 1_000_000.0) * self.input_cost_per_1m
                + (b["output_tokens"] / 1_000_000.0) * self.output_cost_per_1m,
                6,
            )

        return {
            "num_requests": num_requests,
            "total_calls": total_calls,
            "total_input_tokens": total_in,
            "total_output_tokens": total_out,
            "total_tokens": total_tok,
            "avg_tokens_per_request": round(total_tok / denom, 2),
            "avg_input_tokens_per_request": round(total_in / denom, 2),
            "avg_output_tokens_per_request": round(total_out / denom, 2),
            "input_cost_per_1m_usd": self.input_cost_per_1m,
            "output_cost_per_1m_usd": self.output_cost_per_1m,
            "estimated_total_cost_usd": round(est_cost, 6),
            "estimated_cost_per_request_usd": round(est_cost / denom, 6),
            "models": list(by_model.values()),
        }


class GeminiClient:
    """Lightweight Google Gemini REST API client using Python stdlib with RPM throttling."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-3.5-flash-lite",
        usage_tracker: Optional[UsageTracker] = None,
        timeout_sec: int = 90,
        max_retries: int = 6,
        max_rpm: int = 13,
    ) -> None:
        if not api_key:
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in your environment or in a local .env / Key.env file."
            )
        self.api_key = api_key
        self.model = model
        self.usage_tracker = usage_tracker or UsageTracker()
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.max_rpm = max_rpm
        self._rate_lock = threading.Lock()
        self._req_timestamps: Deque[float] = deque()

    def _wait_for_rate_slot(self) -> None:
        if self.max_rpm <= 0:
            return
        while True:
            with self._rate_lock:
                now = time.monotonic()
                while self._req_timestamps and (now - self._req_timestamps[0]) >= 61.0:
                    self._req_timestamps.popleft()
                if len(self._req_timestamps) < self.max_rpm:
                    self._req_timestamps.append(now)
                    return
                wait_sec = 61.0 - (now - self._req_timestamps[0]) + 0.25
            time.sleep(max(0.5, wait_sec))

    @staticmethod
    def encode_file_part(file_path: Path) -> Dict[str, Any]:
        mime, _ = mimetypes.guess_type(str(file_path))
        if not mime:
            ext = file_path.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                mime = "image/jpeg"
            elif ext == ".png":
                mime = "image/png"
            elif ext == ".mp4":
                mime = "video/mp4"
            else:
                mime = "application/octet-stream"
        data = base64.b64encode(file_path.read_bytes()).decode("ascii")
        return {"inlineData": {"mimeType": mime, "data": data}}

    def generate(
        self,
        parts: List[Dict[str, Any]],
        system_instruction: Optional[str] = None,
        response_mime_type: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        purpose: str = "reasoning",
        case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        url = f"{self.BASE_URL}/{self.model}:generateContent"
        payload: Dict[str, Any] = {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_output_tokens,
            },
        }
        if system_instruction:
            payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}
        if response_mime_type:
            payload["generationConfig"]["responseMimeType"] = response_mime_type

        body = json.dumps(payload).encode("utf-8")
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_slot()
            t0 = time.monotonic()
            req = urllib.request.Request(
                url,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": self.api_key,
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                latency_ms = int((time.monotonic() - t0) * 1000)
                data = json.loads(raw)
                usage = data.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0))
                tot_tok = int(usage.get("totalTokenCount", in_tok + out_tok))
                self.usage_tracker.record(
                    ModelCallRecord(
                        provider="Google Gemini",
                        model=self.model,
                        purpose=purpose,
                        case_id=case_id,
                        prompt_tokens=in_tok,
                        output_tokens=out_tok,
                        total_tokens=tot_tok,
                        latency_ms=latency_ms,
                        status="ok",
                    )
                )
                candidates = data.get("candidates", [])
                text = ""
                if candidates:
                    c_parts = candidates[0].get("content", {}).get("parts", [])
                    text = "".join(p.get("text", "") for p in c_parts)
                return {
                    "text": text,
                    "usage": {"prompt_tokens": in_tok, "output_tokens": out_tok, "total_tokens": tot_tok},
                    "latency_ms": latency_ms,
                }
            except urllib.error.HTTPError as e:
                latency_ms = int((time.monotonic() - t0) * 1000)
                err_body = e.read().decode("utf-8", errors="ignore")[:800]
                last_err = RuntimeError(f"Gemini HTTP {e.code}: {err_body}")
                if e.code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    delay = min(65.0, (2.0 ** attempt) * 2.0)
                    if e.code == 429:
                        m_del = re.search(r"retry in (\d+(?:\.\d+)?)s", err_body, re.I)
                        delay = float(m_del.group(1)) + 2.0 if m_del else max(delay, 32.0)
                    time.sleep(delay)
                    continue
                self.usage_tracker.record(
                    ModelCallRecord(
                        provider="Google Gemini",
                        model=self.model,
                        purpose=purpose,
                        case_id=case_id,
                        prompt_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_ms=latency_ms,
                        status=f"http_{e.code}",
                    )
                )
                raise last_err
            except Exception as e:
                latency_ms = int((time.monotonic() - t0) * 1000)
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(min(20.0, (1.5 ** attempt) * 1.5))
                    continue
                self.usage_tracker.record(
                    ModelCallRecord(
                        provider="Google Gemini",
                        model=self.model,
                        purpose=purpose,
                        case_id=case_id,
                        prompt_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        latency_ms=latency_ms,
                        status="error",
                    )
                )
                raise

        raise last_err or RuntimeError("Gemini call failed")

    def generate_json(
        self,
        parts: List[Dict[str, Any]],
        system_instruction: Optional[str] = None,
        temperature: float = 0.0,
        max_output_tokens: int = 4096,
        purpose: str = "reasoning",
        case_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        last_err: Optional[Exception] = None
        for attempt in range(2):
            res = self.generate(
                parts=parts,
                system_instruction=system_instruction,
                response_mime_type="application/json",
                temperature=temperature,
                max_output_tokens=max_output_tokens,
                purpose=purpose,
                case_id=case_id,
            )
            txt = res["text"].strip()
            if txt.startswith("```"):
                txt = txt.strip("`")
                if txt.startswith("json"):
                    txt = txt[4:].strip()
            try:
                parsed = json.loads(txt)
                return {"data": parsed, "usage": res["usage"], "latency_ms": res["latency_ms"]}
            except json.JSONDecodeError as e:
                start = txt.find("{")
                end = txt.rfind("}")
                if start != -1 and end > start:
                    try:
                        parsed = json.loads(txt[start : end + 1])
                        return {"data": parsed, "usage": res["usage"], "latency_ms": res["latency_ms"]}
                    except json.JSONDecodeError as e2:
                        last_err = e2
                else:
                    last_err = e
        raise last_err or RuntimeError("Failed to parse JSON response from Gemini")
