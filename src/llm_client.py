"""Клиент для подключения LLM (Этапы 2-3 задания).

Поддерживает любой OpenAI-совместимый API. Настройка через переменные окружения:

    set LLM_API_KEY=sk-...                          # ключ
    set LLM_BASE_URL=https://api.moonshot.cn/v1     # необязательно
    set LLM_MODEL=kimi-k2                           # необязательно

Примеры провайдеров:
    Kimi (Moonshot):  https://api.moonshot.cn/v1   модель kimi-k2 / moonshot-v1-8k
    OpenAI:           https://api.openai.com/v1    модель gpt-4o-mini
    Ollama (локально): http://localhost:11434/v1    модель qwen2.5:7b

Если ключ не задан или API недоступен, LLM-этапы возвращают None,
и пайплайн автоматически использует детерминированный fallback (правила + TF-IDF).
"""
from __future__ import annotations

import json
import os
import urllib.request
import urllib.error

DEFAULT_BASE_URL = "https://api.moonshot.cn/v1"
DEFAULT_MODEL = "kimi-k2"


def is_configured() -> bool:
    return bool(os.environ.get("LLM_API_KEY"))


def chat(prompt: str, temperature: float = 0.2, timeout: int = 60) -> str | None:
    """Один запрос к LLM. Возвращает текст ответа или None при недоступности."""
    api_key = os.environ.get("LLM_API_KEY")
    if not api_key:
        return None
    base = os.environ.get("LLM_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
    model = os.environ.get("LLM_MODEL", DEFAULT_MODEL)
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(
            dict(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
            )
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            # без браузерного User-Agent часть провайдеров (Groq за Cloudflare)
            # отклоняет запросы с кодом 403 / 1010
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) PactFAQ/1.0",
        },
    )
    import time

    for attempt in range(3):  # до 3 попыток с паузой — от лимитов (429)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and attempt < 2:
                time.sleep(8 * (attempt + 1))
                continue
            return None
        except (urllib.error.URLError, KeyError, json.JSONDecodeError, TimeoutError):
            return None
    return None


def chat_json(prompt: str, **kwargs) -> dict | list | None:
    """Запрос с ожиданием JSON-ответа (вырезает ```json обертки)."""
    text = chat(prompt, **kwargs)
    if not text:
        return None
    text = text.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None
