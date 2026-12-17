"""Unified async LLM router: Groq (OpenAI OSS 20B/120B) + Google Gemini 2.5 Flash with fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from collections.abc import AsyncIterator
from typing import TypeVar

import httpx
from pydantic import BaseModel

from backend.app.config import Settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


def _redact_secrets(err: Exception) -> str:
    return re.sub(r"([?&]key=)[^&\s'\"]+", r"\1***", f"{type(err).__name__}: {err}")


def _extract_json_object(raw: str) -> str:
    """Strip markdown code fences or leading/trailing prose around a JSON object."""
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class LLMRouter:
    """Routes short structured tasks to Groq (fast, 8k TPM safe) and heavy synthesis to Gemini Flash."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=40.0)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _call_groq(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> str:
        if not self.settings.groq_api_key:
            raise RuntimeError("GROQ_API_KEY is not configured")

        payload: dict = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        resp = await self._client.post(
            GROQ_CHAT_URL,
            headers={
                "Authorization": f"Bearer {self.settings.groq_api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=25.0,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data["choices"][0]["message"]["content"] or "").strip()

    async def _call_gemini(
        self,
        *,
        model: str,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        json_mode: bool = False,
    ) -> str:
        if not self.settings.gemini_api_key:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        gen_config: dict = {
            "temperature": temperature,
            "maxOutputTokens": max_tokens,
            "thinkingConfig": {"thinkingBudget": 0},
        }
        if json_mode:
            gen_config["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_config,
        }
        resp = await self._client.post(
            f"{GEMINI_API_BASE}/{model}:generateContent",
            params={"key": self.settings.gemini_api_key},
            json=payload,
            timeout=35.0,
        )
        if resp.status_code in (429, 503):
            await asyncio.sleep(2.0)
            resp = await self._client.post(
                f"{GEMINI_API_BASE}/{model}:generateContent",
                params={"key": self.settings.gemini_api_key},
                json=payload,
                timeout=35.0,
            )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            raise RuntimeError("Gemini returned empty candidates")
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    async def structured_json(
        self,
        *,
        system: str,
        user: str,
        schema: type[T],
        prefer_small: bool = True,
    ) -> tuple[T, str]:
        """Call Groq (primary) -> Gemini Flash (fallback) and validate into a Pydantic schema."""
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False)
        full_system = (
            f"{system}\n\n"
            f"Respond ONLY with a valid JSON object matching this JSON Schema:\n{schema_hint}"
        )

        groq_primary = self.settings.groq_small_model if prefer_small else self.settings.groq_fast_model
        groq_secondary = self.settings.groq_fast_model if prefer_small else self.settings.groq_small_model
        providers: list[tuple[str, str]] = [
            ("groq", groq_primary),
            ("gemini", self.settings.gemini_synthesis_model),
            ("groq", groq_secondary),
        ]

        last_err: Exception | None = None
        for round_idx in range(2):
            for provider, model in providers:
                try:
                    if provider == "groq":
                        raw = await self._call_groq(
                            model=model,
                            system=full_system,
                            user=user,
                            temperature=0.0,
                            max_tokens=768,
                            json_mode=True,
                        )
                    else:
                        raw = await self._call_gemini(
                            model=model,
                            system=full_system,
                            user=user,
                            temperature=0.0,
                            max_tokens=768,
                            json_mode=True,
                        )
                    parsed_json = _extract_json_object(raw)
                    return schema.model_validate_json(parsed_json), f"{provider}:{model}"
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "structured_json failed on %s:%s (%s); trying fallback",
                        provider,
                        model,
                        _redact_secrets(exc),
                    )
            if round_idx == 0:
                await asyncio.sleep(5.0)

        raise RuntimeError(f"All LLM providers failed for structured_json: {last_err}") from last_err

    async def generate_text(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
        prefer_groq: bool = False,
    ) -> tuple[str, str]:
        """Generate long-context text via Gemini 2.5 Flash (primary) with Groq fallback."""
        providers = (
            [
                ("groq", self.settings.groq_fast_model),
                ("gemini", self.settings.gemini_synthesis_model),
                ("groq", self.settings.groq_small_model),
            ]
            if prefer_groq
            else [
                ("gemini", self.settings.gemini_synthesis_model),
                ("groq", self.settings.groq_fast_model),
                ("groq", self.settings.groq_small_model),
            ]
        )

        last_err: Exception | None = None
        for round_idx in range(2):
            for provider, model in providers:
                try:
                    if provider == "gemini":
                        text = await self._call_gemini(
                            model=model,
                            system=system,
                            user=user,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    else:
                        text = await self._call_groq(
                            model=model,
                            system=system,
                            user=user,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    if text:
                        return text, f"{provider}:{model}"
                except Exception as exc:
                    last_err = exc
                    logger.warning(
                        "generate_text failed on %s:%s (%s); trying fallback",
                        provider,
                        model,
                        _redact_secrets(exc),
                    )
            if round_idx == 0:
                await asyncio.sleep(6.0)

        raise RuntimeError(f"All LLM providers failed for generate_text: {last_err}") from last_err

    async def stream_text(
        self,
        *,
        system: str,
        user: str,
        temperature: float = 0.1,
        max_tokens: int = 2048,
    ) -> AsyncIterator[tuple[str, str]]:
        """Stream tokens from Gemini 2.5 Flash SSE, falling back to Groq if Gemini fails early."""
        model = self.settings.gemini_synthesis_model
        yielded_any = False

        if self.settings.gemini_api_key:
            try:
                payload = {
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                    "generationConfig": {
                        "temperature": temperature,
                        "maxOutputTokens": max_tokens,
                        "thinkingConfig": {"thinkingBudget": 0},
                    },
                }
                async with self._client.stream(
                    "POST",
                    f"{GEMINI_API_BASE}/{model}:streamGenerateContent",
                    params={"key": self.settings.gemini_api_key, "alt": "sse"},
                    json=payload,
                    timeout=45.0,
                ) as resp:
                    resp.raise_for_status()
                    async for line in resp.aiter_lines():
                        if not line.startswith("data:"):
                            continue
                        raw = line[5:].strip()
                        if not raw or raw == "[DONE]":
                            continue
                        chunk = json.loads(raw)
                        for cand in chunk.get("candidates", []):
                            for part in cand.get("content", {}).get("parts", []):
                                token = part.get("text", "")
                                if token:
                                    yielded_any = True
                                    yield token, f"gemini:{model}"
                if yielded_any:
                    return
            except Exception as exc:
                logger.warning("Gemini streaming failed (%s); falling back to Groq", exc)
                if yielded_any:
                    return

        # Fallback: Groq non-stream or stream
        text, used_model = await self.generate_text(
            system=system,
            user=user,
            temperature=temperature,
            max_tokens=max_tokens,
            prefer_groq=True,
        )
        yield text, used_model
