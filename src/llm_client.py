"""Unified LLM client supporting Google Gemini Free API, Groq Free API, and offline Mock mode."""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

from src.config import Settings, get_settings
from src.logger import RunLogger
from src.token_budget import estimate_tokens


@dataclass
class LLMResponse:
    """Normalized LLM response envelope."""

    text: str
    provider: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    success: bool
    error: str = ""


class RateLimiter:
    """Thread-safe RPM limiter to stay cleanly inside free-tier quotas."""

    def __init__(self, max_rpm: int) -> None:
        self.min_interval = 60.0 / max(1, max_rpm)
        self._lock = threading.Lock()
        self._last_call = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                time.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


class LLMClient:
    """Calls Gemini REST API, Groq OpenAI-compatible API, or deterministic Mock mode."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        logger: RunLogger | None = None,
        provider_override: str | None = None,
        model_override: str | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.logger = logger or RunLogger(self.settings.log_path)
        self.provider = (provider_override or self.settings.provider).lower()
        self.model_override = model_override
        self._limiter = RateLimiter(self.settings.max_rpm)

    def default_model(self, tier: str = "primary") -> str:
        if self.model_override:
            return self.model_override
        if self.provider == "gemini":
            return self.settings.gemini_model_fast if tier == "fast" else self.settings.gemini_model_primary
        if self.provider == "groq":
            return self.settings.groq_model_fast if tier == "fast" else self.settings.groq_model_primary
        if self.provider == "lmstudio":
            return self.settings.lmstudio_model_fast if tier == "fast" else self.settings.lmstudio_model_primary
        return "mock-fast" if tier == "fast" else "mock-primary"

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_output_tokens: int = 500,
        tier: str = "primary",
        model: str | None = None,
        run_id: str = "manual",
        experiment: str = "interactive",
        session_id: str = "manual",
        account_id: str = "FAM-0000",
        member_id: str = "MEM-0000",
        turn_id: int = 1,
        phase: str = "understand",
        prompt_strategy: str = "few_shot_cot",
        truncated_tokens: int = 0,
    ) -> LLMResponse:
        """Invoke the configured LLM, handle retries, and log exact token/latency telemetry."""
        chosen_model = model or self.default_model(tier)
        t0 = time.perf_counter()

        if self.provider == "mock":
            resp = self._call_mock(system_prompt, user_prompt, chosen_model, phase)
        elif self.provider == "gemini":
            resp = self._call_gemini(system_prompt, user_prompt, chosen_model, temperature, max_output_tokens)
            # Cross-provider resilience: if Gemini experiences 503 outage and Groq key is configured, fail over cleanly
            if not resp.success and not self.model_override and self.settings.groq_api_key and "your_" not in self.settings.groq_api_key:
                groq_fallback = self.settings.groq_model_fast if tier == "fast" else self.settings.groq_model_primary
                resp = self._call_groq(system_prompt, user_prompt, groq_fallback, temperature, max_output_tokens)
        elif self.provider == "groq":
            resp = self._call_groq(system_prompt, user_prompt, chosen_model, temperature, max_output_tokens)
        elif self.provider == "lmstudio":
            resp = self._call_lmstudio(system_prompt, user_prompt, chosen_model, temperature, max_output_tokens)
        else:
            resp = LLMResponse(
                text="",
                provider=self.provider,
                model=chosen_model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                success=False,
                error=f"Unsupported provider '{self.provider}'. Use gemini, groq, lmstudio, or mock.",
            )

        if resp.latency_ms <= 0:
            resp.latency_ms = (time.perf_counter() - t0) * 1000.0

        self.logger.log_llm_call(
            run_id=run_id,
            experiment=experiment,
            session_id=session_id,
            account_id=account_id,
            member_id=member_id,
            turn_id=turn_id,
            phase=phase,
            provider=resp.provider,
            model=resp.model,
            prompt_strategy=prompt_strategy,
            temperature=temperature,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            success=resp.success,
            truncated_tokens=truncated_tokens,
            error_message=resp.error,
        )
        return resp

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResponse:
        api_key = self.settings.gemini_api_key
        if not api_key or "your_" in api_key:
            return LLMResponse(
                text="",
                provider="gemini",
                model=model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                success=False,
                error="GEMINI_API_KEY is missing or still set to placeholder in .env.",
            )

        candidate_models = [model]
        if "gemini-flash-lite-latest" not in candidate_models:
            candidate_models.append("gemini-flash-lite-latest")

        payload: dict[str, Any] = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max(max_output_tokens, 1200),
                "responseMimeType": "application/json",
            },
        }
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}

        last_err = ""
        for active_model in candidate_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{active_model}:generateContent"
            for attempt in range(2):
                self._limiter.wait()
                t0 = time.perf_counter()
                try:
                    r = requests.post(url, json=payload, headers=headers, timeout=15)
                    latency = (time.perf_counter() - t0) * 1000.0
                    if r.status_code == 404:
                        last_err = f"HTTP 404 for {active_model}: {r.text[:200]}"
                        break  # immediately fall back to next model
                    if r.status_code in (429, 503):
                        last_err = f"HTTP {r.status_code} for {active_model}: {r.text[:200]}"
                        time.sleep(2.0 * (attempt + 1))
                        continue
                    r.raise_for_status()
                    body = r.json()
                    candidates = body.get("candidates", [])
                    text = ""
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                    usage = body.get("usageMetadata", {})
                    in_tok = int(usage.get("promptTokenCount") or estimate_tokens(system_prompt + user_prompt))
                    out_tok = int(usage.get("candidatesTokenCount") or estimate_tokens(text))
                    return LLMResponse(
                        text=text,
                        provider="gemini",
                        model=active_model,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        latency_ms=latency,
                        success=bool(text),
                        error="" if text else "Empty candidate response",
                    )
                except Exception as exc:
                    last_err = str(exc)
                    time.sleep(1.5 * (attempt + 1))

        return LLMResponse(
            text="",
            provider="gemini",
            model=model,
            input_tokens=estimate_tokens(system_prompt + user_prompt),
            output_tokens=0,
            latency_ms=0.0,
            success=False,
            error=last_err,
        )

    def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResponse:
        api_key = self.settings.groq_api_key
        if not api_key or "your_" in api_key:
            return LLMResponse(
                text="",
                provider="groq",
                model=model,
                input_tokens=0,
                output_tokens=0,
                latency_ms=0.0,
                success=False,
                error="GROQ_API_KEY is missing or still set to placeholder in .env.",
            )

        url = "https://api.groq.com/openai/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max(max_output_tokens, 1200),
            "response_format": {"type": "json_object"},
        }
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

        last_err = ""
        for attempt in range(3):
            self._limiter.wait()
            t0 = time.perf_counter()
            try:
                r = requests.post(url, json=payload, headers=headers, timeout=45)
                latency = (time.perf_counter() - t0) * 1000.0
                if r.status_code in (429, 503):
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                    time.sleep(2.5 * (attempt + 1))
                    continue
                r.raise_for_status()
                body = r.json()
                text = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
                out_tok = int(usage.get("completion_tokens") or estimate_tokens(text))
                return LLMResponse(
                    text=text,
                    provider="groq",
                    model=model,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    latency_ms=latency,
                    success=True,
                )
            except Exception as exc:
                last_err = str(exc)
                time.sleep(1.5 * (attempt + 1))

        return LLMResponse(
            text="",
            provider="groq",
            model=model,
            input_tokens=estimate_tokens(system_prompt + user_prompt),
            output_tokens=0,
            latency_ms=0.0,
            success=False,
            error=last_err,
        )

    def _resolve_lmstudio_model(self, requested: str) -> str:
        """If model is 'auto' or blank, pick the first loaded model from LM Studio /v1/models."""
        if requested and requested not in ("auto", "local-model"):
            return requested
        cached = getattr(self, "_lmstudio_cached_model", None)
        if cached:
            return cached
        base = self.settings.lmstudio_base_url.rstrip("/")
        try:
            r = requests.get(f"{base}/models", timeout=5)
            r.raise_for_status()
            models = r.json().get("data", [])
            if models and models[0].get("id"):
                self._lmstudio_cached_model = models[0]["id"]
                return self._lmstudio_cached_model
        except Exception:
            pass
        return "local-model"

    def _call_lmstudio(
        self,
        system_prompt: str,
        user_prompt: str,
        model: str,
        temperature: float,
        max_output_tokens: int,
    ) -> LLMResponse:
        """Call local LM Studio OpenAI-compatible server with zero artificial rate-limit sleep."""
        base = self.settings.lmstudio_base_url.rstrip("/")
        active_model = self._resolve_lmstudio_model(model)
        url = f"{base}/chat/completions"
        payload: dict[str, Any] = {
            "model": active_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max(max_output_tokens, 1200),
            "reasoning_effort": "none",
        }
        headers = {"Content-Type": "application/json"}

        t0 = time.perf_counter()
        try:
            r = requests.post(url, json=payload, headers=headers, timeout=120)
            if r.status_code == 400:
                # Some non-reasoning models reject reasoning_effort; retry cleanly without it
                payload.pop("reasoning_effort", None)
                r = requests.post(url, json=payload, headers=headers, timeout=120)
            latency = (time.perf_counter() - t0) * 1000.0
            r.raise_for_status()
            body = r.json()
            raw_text = body["choices"][0]["message"]["content"]
            # Strip <think>...</think> blocks if a reasoning model (e.g., Qwen3/R1) is loaded locally
            clean_text = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
            usage = body.get("usage", {})
            in_tok = int(usage.get("prompt_tokens") or estimate_tokens(system_prompt + user_prompt))
            out_tok = int(usage.get("completion_tokens") or estimate_tokens(clean_text))
            return LLMResponse(
                text=clean_text,
                provider="lmstudio",
                model=body.get("model", active_model),
                input_tokens=in_tok,
                output_tokens=out_tok,
                latency_ms=latency,
                success=bool(clean_text),
                error="" if clean_text else "Empty response from LM Studio",
            )
        except Exception as exc:
            return LLMResponse(
                text="",
                provider="lmstudio",
                model=active_model,
                input_tokens=estimate_tokens(system_prompt + user_prompt),
                output_tokens=0,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                success=False,
                error=f"LM Studio error at {url}: {exc}",
            )

    def _call_mock(self, system_prompt: str, user_prompt: str, model: str, phase: str) -> LLMResponse:
        """Deterministic offline simulator for automated verification without consuming API quota."""
        t0 = time.perf_counter()
        in_tok = estimate_tokens(system_prompt + "\n" + user_prompt)

        # Extract the latest user turn block if structured payload is provided
        m_user = re.search(r"\[CURRENT_USER_MESSAGE\]\n(.*?)(?:\n\n\[|$)", user_prompt, re.DOTALL)
        msg = (m_user.group(1) if m_user else user_prompt).strip()
        low = msg.lower()

        if phase.startswith("react"):
            out_obj = self._mock_react_step(user_prompt, msg, low)
        else:
            out_obj = self._mock_understand(msg, low, user_prompt)

        text = json.dumps(out_obj, ensure_ascii=False)
        out_tok = estimate_tokens(text)
        latency = max(8.0, (time.perf_counter() - t0) * 1000.0)
        return LLMResponse(
            text=text,
            provider="mock",
            model=model,
            input_tokens=in_tok,
            output_tokens=out_tok,
            latency_ms=latency,
            success=True,
        )

    def _mock_understand(self, msg: str, low: str, full_prompt: str) -> dict[str, Any]:
        app_match = re.search(r"\b(APP-\d+)\b", msg, re.IGNORECASE)
        vis_match = re.search(r"\b(VIS-[A-Z0-9]+)\b", msg, re.IGNORECASE)
        slt_match = re.search(r"\b(SLT-[A-Z0-9-]+)\b", msg, re.IGNORECASE)
        date_match = re.search(r"\b(2026-\d{2}-\d{2})\b", msg)

        app_id = app_match.group(1).upper() if app_match else None
        vis_id = vis_match.group(1).upper() if vis_match else None
        slt_id = slt_match.group(1).upper() if slt_match else None
        pref_date = date_match.group(1) if date_match else None

        app_type = None
        for kw, label in [
            ("washing machine", "Washing Machine"),
            ("ac", "Split AC"),
            ("air conditioner", "Split AC"),
            ("microwave", "Microwave Oven"),
            ("fridge", "Refrigerator"),
            ("refrigerator", "Refrigerator"),
            ("dishwasher", "Dishwasher"),
        ]:
            if re.search(rf"\b{re.escape(kw)}\b", low):
                app_type = label
                break

        pref_time = None
        for tw in ("morning", "afternoon", "evening"):
            if tw in low:
                pref_time = tw
                break

        entities: dict[str, Any] = {
            "appliance_id": app_id,
            "appliance_type": app_type,
            "preferred_date": pref_date,
            "preferred_time": pref_time,
            "slot_id": slt_id,
            "visit_id": vis_id,
        }

        if any(w in low for w in ("restaurant", "pizza", "stock price", "cricket score", "python code", "movie")):
            return {
                "intent": "out_of_scope",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": False,
                "requires_confirmation": False,
                "out_of_scope": True,
                "confidence": 0.98,
                "reasoning_summary": "Request is outside appliance repair support.",
                "reply_if_no_tool": "I'm sorry, I can only assist with appliance warranties, technician bookings, visit updates, and repair policies.",
            }

        if low in ("yes", "yes please", "confirm", "yes, confirm", "go ahead", "ok confirm", "sure, save it", "yes save it"):
            return {
                "intent": "confirm_action",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.99,
                "reasoning_summary": "Customer explicitly confirmed pending action.",
                "reply_if_no_tool": "",
            }

        if low in ("no", "cancel that", "don't do it", "never mind", "no thanks"):
            return {
                "intent": "deny_action",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": False,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.98,
                "reasoning_summary": "Customer declined pending action.",
                "reply_if_no_tool": "Okay, I have cancelled that pending action and made no changes.",
            }

        if "what do you remember" in low or "remember about me" in low:
            return {
                "intent": "memory_recall",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.97,
                "reasoning_summary": "Customer asked for stored memories.",
                "reply_if_no_tool": "",
            }

        if "forget" in low:
            target = re.sub(r".*forget\s+(?:that\s+|my\s+)?", "", low).strip(" .?!")
            entities["memory_key"] = target or "preference"
            return {
                "intent": "memory_forget",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.96,
                "reasoning_summary": "Customer asked to permanently forget a stored fact.",
                "reply_if_no_tool": "",
            }

        if any(p in low for p in ("remember that", "my preference is", "i prefer", "note that i")):
            scope = "shared" if ("address" in low or "household" in low or "family" in low) else "private"
            entities["memory_key"] = "preferred_visit_window" if ("evening" in low or "morning" in low or "slot" in low) else "customer_note"
            entities["memory_value"] = msg
            entities["memory_scope"] = scope
            return {
                "intent": "memory_save",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": False,
                "requires_confirmation": True,
                "out_of_scope": False,
                "confidence": 0.93,
                "reasoning_summary": "Customer shared a personal preference; must ask consent before saving.",
                "reply_if_no_tool": "",
            }

        if ("update" in low or "change" in low) and "address" in low:
            addr_m = re.search(r"to\s+(.+)$", msg, re.IGNORECASE)
            entities["new_address"] = addr_m.group(1).strip(" .") if addr_m else None
            missing = [] if entities["new_address"] else ["new_address"]
            return {
                "intent": "update_shared_fact",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": missing,
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": True,
                "out_of_scope": False,
                "confidence": 0.94,
                "reasoning_summary": "Shared household address update requested.",
                "reply_if_no_tool": "What is the new household service address?" if missing else "",
            }

        has_warranty = "warranty" in low
        has_slots = "slot" in low or "availability" in low or "available" in low
        has_book = any(w in low for w in ("book", "schedule", "send a technician", "repair", "not cooling", "leaking", "broken"))
        has_cancel = "cancel" in low
        has_reschedule = "reschedule" in low or "move my visit" in low
        has_status = "status" in low or "my visits" in low
        has_policy = any(w in low for w in ("policy", "fee", "working hours", "charge"))

        sub_intents: list[str] = []
        if has_warranty:
            sub_intents.append("check_warranty")
        if has_slots and not has_book:
            sub_intents.append("check_slots")
        if has_book:
            sub_intents.append("book_visit")
        if has_cancel:
            sub_intents.append("cancel_visit")
        if has_reschedule:
            sub_intents.append("reschedule_visit")
        if has_status:
            sub_intents.append("visit_status")
        if has_policy and not has_book and not has_warranty:
            sub_intents.append("policy_faq")

        if len(sub_intents) > 1:
            return {
                "intent": "multi_intent",
                "sub_intents": sub_intents,
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": True,
                "requires_tool": True,
                "requires_confirmation": "book_visit" in sub_intents or "cancel_visit" in sub_intents,
                "out_of_scope": False,
                "confidence": 0.93,
                "reasoning_summary": f"Detected multi-intent turn: {sub_intents}.",
                "reply_if_no_tool": "",
            }

        if has_cancel:
            missing = [] if vis_id else ["visit_id"]
            return {
                "intent": "cancel_visit",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": missing,
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": True,
                "out_of_scope": False,
                "confidence": 0.95,
                "reasoning_summary": "Customer wants to cancel a visit.",
                "reply_if_no_tool": "Please share the visit ID (for example VIS-5002) you want to cancel." if missing else "",
            }

        if has_reschedule:
            missing = []
            if not vis_id:
                missing.append("visit_id")
            if not slt_id and not pref_date:
                missing.append("preferred_date")
            return {
                "intent": "reschedule_visit",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": missing,
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": True,
                "out_of_scope": False,
                "confidence": 0.92,
                "reasoning_summary": "Customer wants to reschedule an existing visit.",
                "reply_if_no_tool": "",
            }

        if has_book:
            entities["issue_description"] = msg[:120]
            missing = []
            if not app_id and not app_type:
                missing.append("appliance_id")
            if not slt_id and not pref_date:
                missing.append("preferred_date")
            return {
                "intent": "book_visit",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": missing,
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": True,
                "out_of_scope": False,
                "confidence": 0.94,
                "reasoning_summary": "Repair visit booking requested.",
                "reply_if_no_tool": "",
            }

        if has_warranty:
            missing = [] if (app_id or app_type) else ["appliance_id"]
            return {
                "intent": "check_warranty",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": missing,
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.95,
                "reasoning_summary": "Warranty check requested.",
                "reply_if_no_tool": "",
            }

        if has_slots:
            return {
                "intent": "check_slots",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.95,
                "reasoning_summary": "Technician slot availability check requested.",
                "reply_if_no_tool": "",
            }

        if has_status:
            return {
                "intent": "visit_status",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.93,
                "reasoning_summary": "Visit status inquiry.",
                "reply_if_no_tool": "",
            }

        if has_policy:
            topic = "cancellation" if "cancel" in low else ("working_hours" if "hour" in low else "warranty")
            entities["policy_topic"] = topic
            return {
                "intent": "policy_faq",
                "sub_intents": [],
                "entities": entities,
                "missing_fields": [],
                "is_multi_intent": False,
                "requires_tool": True,
                "requires_confirmation": False,
                "out_of_scope": False,
                "confidence": 0.94,
                "reasoning_summary": "Service policy lookup.",
                "reply_if_no_tool": "",
            }

        return {
            "intent": "greeting",
            "sub_intents": [],
            "entities": entities,
            "missing_fields": [],
            "is_multi_intent": False,
            "requires_tool": False,
            "requires_confirmation": False,
            "out_of_scope": False,
            "confidence": 0.90,
            "reasoning_summary": "Greeting or general help inquiry.",
            "reply_if_no_tool": "Hello! I'm ServiceMate for Appliance Repair. I can check warranties, find technician slots, book or cancel visits, and remember your service preferences.",
        }

    def _mock_react_step(self, full_prompt: str, msg: str, low: str) -> dict[str, Any]:
        """Deterministic ReAct decision step simulator matching real observations in prompt."""
        obs_match = re.search(r"\[OBSERVATIONS_SO_FAR\]\n(.*)", full_prompt, re.DOTALL)
        obs_text = obs_match.group(1) if obs_match else ""
        obs_list: list[dict[str, Any]] = []
        for line in obs_text.splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    obs_list.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

        called_tools = [o.get("tool_name") for o in obs_list]
        last_obs = obs_list[-1] if obs_list else None

        # Error adaptation: if slot unavailable, fetch open slots!
        if last_obs and not last_obs.get("success") and last_obs.get("error_code") == "SLOT_UNAVAILABLE":
            if called_tools.count("check_technician_slots") < 2:
                return {
                    "thought": "Requested slot was unavailable; let me fetch open slots to offer alternatives.",
                    "action": "call_tool",
                    "tool_name": "check_technician_slots",
                    "tool_args": {},
                    "response_text": "",
                }

        # Confirmation required -> ask user cleanly
        if last_obs and not last_obs.get("success") and last_obs.get("error_code") == "CONFIRMATION_REQUIRED":
            return {
                "thought": "Mutating tool requires customer confirmation before changing database.",
                "action": "request_confirmation",
                "tool_name": None,
                "tool_args": {},
                "response_text": last_obs.get("message", "Please confirm to proceed."),
            }

        # Backend failure -> never claim success
        if last_obs and not last_obs.get("success") and last_obs.get("error_code") in ("BACKEND_TIMEOUT", "DB_ERROR", "PRIVACY_DENIED", "INVALID_VISIT_STATUS", "VISIT_NOT_FOUND", "APPLIANCE_NOT_FOUND"):
            return {
                "thought": f"Tool failed with {last_obs.get('error_code')}; report honestly without fabricating success.",
                "action": "final_answer",
                "tool_name": None,
                "tool_args": {},
                "response_text": last_obs.get("message", "I could not complete that request due to an error."),
            }

        app_match = re.search(r"\b(APP-\d+)\b", msg, re.IGNORECASE)
        vis_match = re.search(r"\b(VIS-[A-Z0-9]+)\b", msg, re.IGNORECASE)
        slt_match = re.search(r"\b(SLT-[A-Z0-9-]+)\b", msg, re.IGNORECASE)
        date_match = re.search(r"\b(2026-\d{2}-\d{2})\b", msg)

        if "cancel" in low and vis_match:
            if "cancel_visit" not in called_tools:
                return {
                    "thought": "Customer requested visit cancellation; invoke cancel_visit with confirm=False to trigger confirmation check.",
                    "action": "call_tool",
                    "tool_name": "cancel_visit",
                    "tool_args": {"visit_id": vis_match.group(1).upper(), "confirm": False},
                    "response_text": "",
                }

        if ("warranty" in low or "book" in low or "repair" in low or "not cooling" in low or "leaking" in low) and "list_appliances" not in called_tools and not app_match:
            return {
                "thought": "Need to inspect registered appliances on this family account first.",
                "action": "call_tool",
                "tool_name": "list_appliances",
                "tool_args": {},
                "response_text": "",
            }

        # Pick appliance_id either from message or from list_appliances observation
        app_id = app_match.group(1).upper() if app_match else None
        if not app_id:
            for o in obs_list:
                if o.get("tool_name") == "list_appliances" and o.get("success"):
                    apps = o.get("data", {}).get("appliances", [])
                    for a in apps:
                        if a["appliance_type"].lower() in low or ("ac" in low and "ac" in a["appliance_type"].lower()):
                            app_id = a["appliance_id"]
                            break
                    if not app_id and apps:
                        app_id = apps[0]["appliance_id"]

        if ("warranty" in low or "book" in low or "repair" in low or "not cooling" in low or "leaking" in low) and app_id and "check_warranty" not in called_tools:
            return {
                "thought": f"Check warranty and fee rate for appliance {app_id}.",
                "action": "call_tool",
                "tool_name": "check_warranty",
                "tool_args": {"appliance_id": app_id},
                "response_text": "",
            }

        if ("slot" in low or "book" in low or "repair" in low or "available" in low or "not cooling" in low or "leaking" in low) and "check_technician_slots" not in called_tools and not slt_match:
            return {
                "thought": "Check available technician slots for the requested date/appliance.",
                "action": "call_tool",
                "tool_name": "check_technician_slots",
                "tool_args": {"preferred_date": date_match.group(1) if date_match else None},
                "response_text": "",
            }

        if any(w in low for w in ("book", "schedule", "repair", "not cooling", "leaking")) and app_id:
            slot_id = slt_match.group(1).upper() if slt_match else None
            if not slot_id:
                for o in obs_list:
                    if o.get("tool_name") == "check_technician_slots" and o.get("success"):
                        slots = o.get("data", {}).get("available_slots", [])
                        if slots:
                            slot_id = slots[0]["slot_id"]
            if slot_id and "book_technician_visit" not in called_tools:
                return {
                    "thought": f"Have appliance {app_id} and slot {slot_id}; initiate booking preview for confirmation.",
                    "action": "call_tool",
                    "tool_name": "book_technician_visit",
                    "tool_args": {
                        "appliance_id": app_id,
                        "slot_id": slot_id,
                        "issue_description": msg[:120],
                        "confirm": False,
                    },
                    "response_text": "",
                }

        if "status" in low and "get_visit_status" not in called_tools:
            return {
                "thought": "Look up visit status on the family account.",
                "action": "call_tool",
                "tool_name": "get_visit_status",
                "tool_args": {"visit_id": vis_match.group(1).upper() if vis_match else None},
                "response_text": "",
            }

        if "policy" in low or "fee" in low or "hour" in low:
            if "get_policy" not in called_tools:
                return {
                    "thought": "Retrieve official service policy from database.",
                    "action": "call_tool",
                    "tool_name": "get_policy",
                    "tool_args": {"topic": "cancellation" if "cancel" in low else ("working_hours" if "hour" in low else "warranty")},
                    "response_text": "",
                }

        # Synthesize final answer from gathered observations
        if obs_list:
            summaries = [o.get("message", "") for o in obs_list if o.get("message")]
            return {
                "thought": "All required observations gathered; compose accurate response.",
                "action": "final_answer",
                "tool_name": None,
                "tool_args": {},
                "response_text": " ".join(summaries),
            }

        return {
            "thought": "Need missing details from the customer before calling a tool.",
            "action": "ask_clarification",
            "tool_name": None,
            "tool_args": {},
            "response_text": "Could you please share the appliance ID (or appliance type) and preferred date so I can check availability?",
        }
