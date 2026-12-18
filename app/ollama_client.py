from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any

import httpx

from app.config import settings


@dataclass
class GenerationResult:
    text: str
    latency_ms: float
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict[str, Any] | None = None


class OllamaClient:
    """Small synchronous Ollama API client for the MVP.

    The app uses /api/generate with stream=false because it gives one normal JSON
    response and is easy to log in experiments.
    """

    def __init__(self, base_url: str | None = None, timeout_sec: float = 180.0) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.timeout_sec = timeout_sec

    def health(self) -> dict[str, Any]:
        if settings.promptlab_mock_ollama:
            return {"ok": True, "mock": True, "models": [settings.ollama_model]}
        try:
            with httpx.Client(timeout=10) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                payload = resp.json()
            return {"ok": True, "mock": False, "models": [m.get("name") for m in payload.get("models", [])]}
        except Exception as exc:
            return {"ok": False, "mock": False, "error": str(exc), "models": []}

    def generate(self, *, model: str, prompt: str, temperature: float, max_tokens: int) -> GenerationResult:
        if settings.promptlab_mock_ollama:
            return self._mock_generate(prompt)

        payload = {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
            },
        }
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout_sec) as client:
            resp = client.post(f"{self.base_url}/api/generate", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency_ms = (time.perf_counter() - started) * 1000.0
        return GenerationResult(
            text=str(data.get("response", "")),
            latency_ms=latency_ms,
            input_tokens=int(data.get("prompt_eval_count") or 0),
            output_tokens=int(data.get("eval_count") or 0),
            raw=data,
        )

    def _mock_generate(self, prompt: str) -> GenerationResult:
        started = time.perf_counter()
        digest = hashlib.sha256(prompt.encode("utf-8")).hexdigest()
        # Deterministic fake answer so the UI can be checked without Ollama.
        answer = "yes" if int(digest[:2], 16) % 2 == 0 else "no"
        return GenerationResult(text=answer, latency_ms=(time.perf_counter() - started) * 1000.0)


ollama_client = OllamaClient()
