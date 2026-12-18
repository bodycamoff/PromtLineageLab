"""OpenRouter transport, shared request cap across an entire run and its DSPy copies."""
import asyncio
import time
from threading import Lock

import httpx

from app.cloud_keys import read_key
from app.ollama_client import GenerationResult


class CloudError(RuntimeError):
    pass


class OpenRouter:
    def __init__(self, limit):
        self.remaining = limit
        self.error = None
        self.lock = Lock()

    def __deepcopy__(self, memo):
        return self

    def check(self):
        if self.error:
            raise CloudError(self.error)

    def generate(self, *, model, temperature, max_tokens, prompt=None, messages=None):
        with self.lock:
            self.check()
            if self.remaining < 1:
                self.error = "Исчерпан лимит запросов к OpenRouter для этого запуска."
                self.check()
            self.remaining -= 1
            started = time.perf_counter()
            try:
                key = read_key()
                payload = dict(model=model, temperature=temperature, max_tokens=max_tokens,
                               messages=messages or [{"role": "user", "content": prompt}],
                               stream=False)
                response = httpx.post(
                    "https://openrouter.ai/api/v1/chat/completions", json=payload,
                    headers={"Authorization": "Bearer " + key}, timeout=120,
                    trust_env=False, follow_redirects=False,
                )
                if response.status_code != 200:
                    why = {401: "проверьте ключ", 402: "проверьте баланс",
                           429: "слишком много запросов", 404: "проверьте ID модели"}
                    hint = why.get(response.status_code, "проверьте параметры модели и доступ")
                    raise CloudError(f"OpenRouter, HTTP {response.status_code} — {hint}.")
                body = response.json()
                text = body["choices"][0]["message"]["content"]
                if not isinstance(text, str) or not text.strip() or key in text:
                    raise CloudError("OpenRouter не вернул текст. Проверьте модель и лимит токенов.")
                usage = body.get("usage") or {}
                return GenerationResult(text=text, latency_ms=(time.perf_counter()-started)*1000,
                                        input_tokens=int(usage.get("prompt_tokens") or 0),
                                        output_tokens=int(usage.get("completion_tokens") or 0))
            except CloudError as exc:
                self.error = str(exc)
            except Exception:
                # Do not expose HTTP headers, provider messages or response bodies.
                self.error = "Ошибка OpenRouter. Проверьте ключ, сеть и формат ответа модели."
            self.check()


def cloud_lm(dspy, config):
    client = OpenRouter(config.cloud_max_requests)

    class RouterLM(dspy.BaseLM):
        def __init__(self, **kwargs):
            super().__init__(model=config.model, cache=False, **kwargs)
            self.transport = client

        def copy(self, **kwargs):
            return RouterLM(**{**self.kwargs, **{k: v for k, v in kwargs.items()
                                               if k in ("temperature", "max_tokens", "n")}})

        def __call__(self, prompt=None, messages=None, **kwargs):
            opts = {**self.kwargs, **kwargs}
            return [client.generate(model=self.model, messages=messages, prompt=prompt,
                                    temperature=opts["temperature"], max_tokens=opts["max_tokens"]).text
                    for _ in range(opts.get("n", 1))]

        async def acall(self, prompt=None, messages=None, **kwargs):
            return await asyncio.to_thread(self, prompt, messages, **kwargs)

    return RouterLM(temperature=config.temperature, max_tokens=config.max_tokens)
