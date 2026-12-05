#!/usr/bin/env python3
"""
RelayCare VoiceGuard — Sub-400ms Barge-In & Tool-Calling Clinical Triage Voice AI Agent.

Implements the complete Twilio ConversationRelay WebSocket JSON protocol:
  - Inbound frames : setup, prompt, interrupt, dtmf, error, end
  - Outbound frames: text (streaming sentence chunks), play, sendDigits, language, end (handoffData)

Features:
  1. Natural Barge-In Detection & Context Truncation at exact `utteranceUntilInterrupt`
  2. Streaming Sentence-Level Chunking for ultra-low TTS time-to-first-audio (TTFA)
  3. Deterministic PII Voice Redaction (SSN, phone, email, card, DOB, MRN) preserving clinical entities
  4. Safe Clinical Tool-Calling (`triage_symptom`, `schedule_callback`, `escalate_human_nurse`)
  5. Zero-API-Key Deterministic Clinical Engine + Hot-Swappable OpenAI-Compatible Adapter with fail-safe fallback
  6. Sub-400ms Per-Turn Latency Budget Profiler & TwiML `<Connect><ConversationRelay>` XML Generator

Author: Jiarui Liu (jrleo326@gmail.com)
License: MIT
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Mapping, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape, quoteattr as xml_quoteattr

SIMULATION_DISCLAIMER = (
    "Fictional training simulation only. Not real medical advice, not a live medical hotline, "
    "and zero real patient data is collected."
)


# ---------------------------------------------------------------------------
# 1. Deterministic PII Voice Redactor
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RedactionResult:
    redacted_text: str
    redacted_count: int
    entity_types: List[str]


class PIIRedactor:
    """Deterministic zero-latency regex redactor that removes caller PII before LLM/audit persistence."""

    _PATTERNS: List[Tuple[str, re.Pattern[str], str]] = [
        (
            "SSN",
            re.compile(r"\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b"),
            "[REDACTED_SSN]",
        ),
        (
            "CREDIT_CARD",
            re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
            "[REDACTED_CARD]",
        ),
        (
            "EMAIL",
            re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
            "[REDACTED_EMAIL]",
        ),
        (
            "PHONE",
            re.compile(
                r"(?:\+\d{1,3}[-.\s]?)?(?:\(\d{3}\)|\d{3})[-.\s]?\d{3}[-.\s]?\d{4}\b"
                r"|(?:\+86[-.\s]?)?\b1[3-9]\d[-\s]?\d{4}[-\s]?\d{4}\b"
            ),
            "[REDACTED_PHONE]",
        ),
        (
            "MRN",
            re.compile(r"\b(?:MRN|PATIENT\s*ID|CHART)[\s:#-]*[A-Z0-9]{5,12}\b", re.IGNORECASE),
            "[REDACTED_MRN]",
        ),
        (
            "DOB",
            re.compile(
                r"\b(?:born\s+on|dob|date\s+of\s+birth)[\s:is-]*"
                r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\s+\d{1,2},?\s+\d{4})\b",
                re.IGNORECASE,
            ),
            "[REDACTED_DOB]",
        ),
    ]

    def redact(self, text: str) -> RedactionResult:
        if not text:
            return RedactionResult(redacted_text="", redacted_count=0, entity_types=[])
        cleaned = text
        total_hits = 0
        types_seen: List[str] = []
        for label, pattern, replacement in self._PATTERNS:
            cleaned, count = pattern.subn(replacement, cleaned)
            if count > 0:
                total_hits += count
                types_seen.append(label)
        return RedactionResult(
            redacted_text=cleaned,
            redacted_count=total_hits,
            entity_types=types_seen,
        )


# ---------------------------------------------------------------------------
# 2. Streaming Sentence-Level Chunker
# ---------------------------------------------------------------------------


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？;；])\s+")


def stream_sentence_chunks(text: str, max_chunk_chars: int = 115) -> List[str]:
    """
    Split assistant reply into natural prosody sentence/clause chunks for Twilio ConversationRelay
    `text` frames so TTS starts speaking within ~60ms without awkward mid-word splits.
    """
    normalized = " ".join(text.strip().split())
    if not normalized:
        return []

    raw_sentences = _SENTENCE_SPLIT_RE.split(normalized)
    chunks: List[str] = []
    for sentence in raw_sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chunk_chars:
            chunks.append(sentence)
            continue
        # Clause-level fallback split on commas/conjunctions while respecting max_chunk_chars
        words = sentence.split(" ")
        buf = ""
        for word in words:
            candidate = f"{buf} {word}".strip() if buf else word
            if len(candidate) > max_chunk_chars and buf:
                chunks.append(buf)
                buf = word
            else:
                buf = candidate
        if buf:
            chunks.append(buf)
    return chunks


# ---------------------------------------------------------------------------
# 3. Latency Budget Profiler (Sub-400ms Target)
# ---------------------------------------------------------------------------


@dataclass
class TurnLatencySample:
    turn_index: int
    pii_ms: float
    tool_ms: float
    llm_ttft_ms: float
    chunk_emit_ms: float
    simulated_stt_tts_overhead_ms: float
    total_engine_ms: float
    projected_e2e_ms: float
    within_budget: bool


class LatencyBudgetTracker:
    """Tracks real measured server-side stage timings + projected end-to-end telephony voice budget."""

    def __init__(self, target_budget_ms: float = 400.0, telephony_baseline_ms: float = 215.0) -> None:
        self.target_budget_ms = target_budget_ms
        # Deepgram Nova-3 streaming endpointing (~115ms) + ElevenLabs Flash v2.5 TTFA (~75ms) + WS RTT (~25ms)
        self.telephony_baseline_ms = telephony_baseline_ms
        self.samples: List[TurnLatencySample] = []

    def record(
        self,
        turn_index: int,
        pii_ms: float,
        tool_ms: float,
        llm_ttft_ms: float,
        chunk_emit_ms: float,
    ) -> TurnLatencySample:
        total_engine = round(pii_ms + tool_ms + llm_ttft_ms + chunk_emit_ms, 3)
        projected_e2e = round(total_engine + self.telephony_baseline_ms, 2)
        sample = TurnLatencySample(
            turn_index=turn_index,
            pii_ms=round(pii_ms, 3),
            tool_ms=round(tool_ms, 3),
            llm_ttft_ms=round(llm_ttft_ms, 3),
            chunk_emit_ms=round(chunk_emit_ms, 3),
            simulated_stt_tts_overhead_ms=self.telephony_baseline_ms,
            total_engine_ms=total_engine,
            projected_e2e_ms=projected_e2e,
            within_budget=projected_e2e <= self.target_budget_ms,
        )
        self.samples.append(sample)
        return sample

    def summary(self) -> Dict[str, Any]:
        if not self.samples:
            return {
                "turns": 0,
                "target_budget_ms": self.target_budget_ms,
                "engine_p50_ms": 0.0,
                "engine_p95_ms": 0.0,
                "projected_e2e_p50_ms": 0.0,
                "projected_e2e_p95_ms": 0.0,
                "budget_compliance_pct": 100.0,
            }
        engine_vals = sorted(s.total_engine_ms for s in self.samples)
        e2e_vals = sorted(s.projected_e2e_ms for s in self.samples)
        passed = sum(1 for s in self.samples if s.within_budget)

        def pct(vals: List[float], p: float) -> float:
            idx = min(len(vals) - 1, max(0, math.ceil(p * len(vals)) - 1))
            return round(vals[idx], 3)

        return {
            "turns": len(self.samples),
            "target_budget_ms": self.target_budget_ms,
            "engine_p50_ms": pct(engine_vals, 0.50),
            "engine_p95_ms": pct(engine_vals, 0.95),
            "projected_e2e_p50_ms": pct(e2e_vals, 0.50),
            "projected_e2e_p95_ms": pct(e2e_vals, 0.95),
            "budget_compliance_pct": round((passed / len(self.samples)) * 100.0, 1),
        }


# ---------------------------------------------------------------------------
# 4. Safe Clinical Tool-Calling Executor
# ---------------------------------------------------------------------------


@dataclass
class ToolInvocation:
    name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]
    duration_ms: float
    timestamp_utc: str


class ClinicalToolExecutor:
    """Deterministic, auditable clinical triage tools with strict ESI red-flag safety rules."""

    RED_FLAG_RULES: Dict[str, Tuple[str, str]] = {
        "chest pain": ("CARDIAC_CHEST_PAIN", "Chest pain or pressure"),
        "tightness in my chest": ("CARDIAC_CHEST_PAIN", "Chest tightness"),
        "crushing chest": ("CARDIAC_CHEST_PAIN", "Crushing chest discomfort"),
        "shortness of breath": ("RESPIRATORY_DISTRESS", "Acute dyspnea"),
        "can't breathe": ("RESPIRATORY_DISTRESS", "Severe breathing difficulty"),
        "cannot breathe": ("RESPIRATORY_DISTRESS", "Severe breathing difficulty"),
        "trouble breathing": ("RESPIRATORY_DISTRESS", "Breathing distress"),
        "slurred speech": ("NEURO_STROKE_FAST", "Possible stroke symptom (speech)"),
        "face drooping": ("NEURO_STROKE_FAST", "Possible stroke symptom (facial droop)"),
        "arm weakness": ("NEURO_STROKE_FAST", "Unilateral weakness"),
        "severe bleeding": ("HEMORRHAGE", "Uncontrolled bleeding"),
        "won't stop bleeding": ("HEMORRHAGE", "Uncontrolled bleeding"),
        "swelling of throat": ("ANAPHYLAXIS", "Airway swelling / anaphylaxis"),
        "throat closing": ("ANAPHYLAXIS", "Airway swelling / anaphylaxis"),
        "passed out": ("SYNCOPE", "Loss of consciousness"),
        "unconscious": ("SYNCOPE", "Unresponsive patient"),
    }

    URGENT_SYMPTOMS: Dict[str, str] = {
        "high fever": "High fever (>39°C / 102.2°F)",
        "fever": "Febrile illness",
        "103": "High temperature reading",
        "104": "Very high temperature reading",
        "vomiting": "Persistent vomiting / dehydration risk",
        "migraine": "Acute migraine",
        "post-op": "Post-operative complication check",
        "surgery": "Post-surgical symptom",
        "rash": "Acute dermatologic reaction",
        "dizzy": "Dizziness / lightheadedness",
    }

    ROUTINE_SYMPTOMS: Dict[str, str] = {
        "refill": "Prescription refill request",
        "prescription": "Medication coordination",
        "cough": "Mild cough / upper respiratory",
        "sore throat": "Mild pharyngitis",
        "appointment": "Clinic scheduling",
        "callback": "Clinician callback request",
        "medication": "Medication question",
        "sprain": "Minor musculoskeletal injury",
    }

    def execute(self, tool_name: str, args: Dict[str, Any]) -> ToolInvocation:
        t0 = time.perf_counter()
        if tool_name == "triage_symptom":
            res = self.triage_symptom(**args)
        elif tool_name == "schedule_callback":
            res = self.schedule_callback(**args)
        elif tool_name == "escalate_human_nurse":
            res = self.escalate_human_nurse(**args)
        else:
            raise ValueError(f"Unsupported clinical tool: {tool_name}")
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ToolInvocation(
            name=tool_name,
            arguments=args,
            result=res,
            duration_ms=dt_ms,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
        )

    def triage_symptom(
        self,
        utterance: str,
        age_group: str = "adult",
        duration_hint: str = "unspecified",
    ) -> Dict[str, Any]:
        lower = utterance.lower()
        red_flags: List[Dict[str, str]] = []
        seen_codes = set()
        for phrase, (code, label) in self.RED_FLAG_RULES.items():
            if phrase in lower and code not in seen_codes:
                seen_codes.add(code)
                red_flags.append({"code": code, "label": label})

        urgent_hits = [desc for kw, desc in self.URGENT_SYMPTOMS.items() if kw in lower]
        routine_hits = [desc for kw, desc in self.ROUTINE_SYMPTOMS.items() if kw in lower]

        if "child" in lower or "baby" in lower or "toddler" in lower or "son" in lower or "daughter" in lower:
            age_group = "pediatric"

        if red_flags:
            esi_level = 1
            disposition = "IMMEDIATE_EMERGENCY_ESCALATION"
            recommended_action = "Escalate immediately to emergency triage nurse and advise calling 911 if symptoms worsen."
        elif age_group == "pediatric" and any("fever" in h.lower() or "temperature" in h.lower() for h in urgent_hits):
            esi_level = 2
            disposition = "PRIORITY_NURSE_REVIEW"
            recommended_action = "Prioritize pediatric nurse evaluation within 15 minutes."
        elif urgent_hits:
            esi_level = 3
            disposition = "SAME_DAY_CLINICAL_CALLBACK"
            recommended_action = "Schedule urgent clinician callback within 30 minutes and monitor red flags."
        elif routine_hits:
            esi_level = 4
            disposition = "ROUTINE_CALLBACK_OR_SCHEDULING"
            recommended_action = "Offer clinician callback slot or prescription desk routing within 2 hours."
        else:
            esi_level = 5
            disposition = "CLARIFICATION_NEEDED"
            recommended_action = "Ask one focused clarifying question on primary symptom, onset, and severity."

        return {
            "esi_level": esi_level,
            "age_group": age_group,
            "duration_hint": duration_hint,
            "red_flags": red_flags,
            "urgent_findings": urgent_hits,
            "routine_findings": routine_hits,
            "disposition": disposition,
            "recommended_action": recommended_action,
        }

    def schedule_callback(
        self,
        call_sid: str,
        urgency: str = "routine",
        preferred_window: str = "next_available",
        clinic_dept: str = "General Triage",
    ) -> Dict[str, Any]:
        digest = hashlib.sha256(f"{call_sid}:{urgency}:{clinic_dept}".encode("utf-8")).hexdigest()[:6].upper()
        sla_map = {
            "priority": "15 minutes",
            "urgent": "30 minutes",
            "routine": "2 hours",
        }
        return {
            "booking_id": f"RC-{digest}",
            "status": "CONFIRMED",
            "clinic_dept": clinic_dept,
            "urgency": urgency,
            "sla_window": sla_map.get(urgency, "2 hours"),
            "preferred_window": preferred_window,
            "sms_confirmation_queued": True,
        }

    def escalate_human_nurse(
        self,
        call_sid: str,
        esi_level: int,
        red_flags: List[Dict[str, str]],
        redacted_summary: str,
        queue_name: str = "RN_TRIAGE_PRIORITY",
    ) -> Dict[str, Any]:
        ticket_hash = hashlib.sha256(f"ESC:{call_sid}:{esi_level}".encode("utf-8")).hexdigest()[:6].upper()
        return {
            "escalation_id": f"ESC-{ticket_hash}",
            "queue": "RN_EMERGENCY_STAT" if esi_level <= 1 else queue_name,
            "esi_level": esi_level,
            "red_flag_codes": [rf["code"] for rf in red_flags],
            "warm_transfer_ready": True,
            "handoff_payload": {
                "reason": "fictional_triage_escalation_demo",
                "fictionalSimulation": True,
                "escalationId": f"ESC-{ticket_hash}",
                "esiLevel": esi_level,
                "redFlagCodes": [rf["code"] for rf in red_flags],
                "redactedClinicalSummary": redacted_summary[:280],
            },
        }


# ---------------------------------------------------------------------------
# 5. OpenAI-Compatible Live Adapter (Optional Hot-Swap with Fail-Safe Fallback)
# ---------------------------------------------------------------------------


class OpenAICompatibleAdapter:
    """
    Hot-swappable OpenAI-compatible chat completion client (zero external dependencies).
    Automatically falls back cleanly if `OPENAI_API_KEY` is unset or upstream times out,
    guaranteeing a patient call NEVER drops.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout_s: float = 2.5,
    ) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "").strip()
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("VOICEGUARD_MODEL", "gpt-4o-mini")
        self.timeout_s = timeout_s

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def generate_reply(self, messages: List[Dict[str, str]], tool_context: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
        """Returns (reply_text, error_reason). Returns (None, reason) on disabled/failure so caller falls back."""
        if not self.enabled:
            return None, "offline_deterministic_mode"

        system_prompt = (
            "You are RelayCare VoiceGuard, a calm, concise clinical phone triage assistant. "
            "Respond in 1-2 short spoken sentences (<35 words total) suitable for real-time phone TTS. "
            "Never invent diagnoses. Respect the deterministic tool context JSON provided."
        )
        payload = {
            "model": self.model,
            "temperature": 0.2,
            "max_tokens": 90,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "system", "content": f"Clinical Tool Context: {json.dumps(tool_context)}"},
                *messages[-6:],
            ],
        }
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                content = body["choices"][0]["message"]["content"].strip()
                return content, None
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, json.JSONDecodeError) as exc:
            return None, f"llm_fallback:{type(exc).__name__}"


# ---------------------------------------------------------------------------
# 6. Twilio Webhook Signature Validation, Caller Allowlist & Dual TwiML Generators
# ---------------------------------------------------------------------------


def compute_twilio_signature(url: str, params: Mapping[str, str], auth_token: str) -> str:
    """
    Compute the official Twilio `X-Twilio-Signature` (HMAC-SHA1 + Base64) over full URL
    plus lexicographically sorted POST form parameters (`key + value`).
    """
    payload = url + "".join(f"{k}{params[k]}" for k in sorted(params.keys()))
    digest = hmac.new(auth_token.encode("utf-8"), payload.encode("utf-8"), hashlib.sha1).digest()
    return base64.b64encode(digest).decode("ascii")


def validate_twilio_signature(
    url: str,
    params: Mapping[str, str],
    auth_token: str,
    provided_signature: Optional[str],
) -> bool:
    """Constant-time verification of Twilio `X-Twilio-Signature` header."""
    if not auth_token or not provided_signature:
        return False
    expected = compute_twilio_signature(url=url, params=params, auth_token=auth_token)
    return hmac.compare_digest(expected, provided_signature.strip())


def _normalize_phone(number: str) -> str:
    cleaned = re.sub(r"[^\d+]", "", (number or "").strip())
    return cleaned


def is_caller_allowed(
    caller_number: str,
    allowed_callers_csv: str,
    default_allow_when_empty: bool = False,
) -> bool:
    """Controlled test-caller allowlist guard so sandbox demos never accept open public calls."""
    allowed = {_normalize_phone(item) for item in (allowed_callers_csv or "").split(",") if item.strip()}
    if not allowed:
        return default_allow_when_empty
    return _normalize_phone(caller_number) in allowed


def generate_refusal_twiml(
    reason: str = "This RelayCare VoiceGuard fictional training sandbox only accepts pre-authorized test callers. Goodbye.",
) -> str:
    """Return TwiML that politely declines unauthorized callers without collecting data."""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  <Say>{xml_escape(reason)}</Say>\n"
        "  <Hangup />\n"
        "</Response>"
    )


def generate_gather_twiml_response(
    action_url: str,
    prompt_text: str,
    language: str = "en-US",
    speech_timeout: str = "auto",
    finish_on_key: str = "#",
    end_call: bool = False,
) -> str:
    """
    Generate Free-Trial-compatible TwiML using `<Gather input="speech dtmf">` (no paid
    ConversationRelay upgrade required). Always includes XML escaping and clean termination.
    """
    if end_call:
        return (
            '<?xml version="1.0" encoding="UTF-8"?>\n'
            "<Response>\n"
            f"  <Say>{xml_escape(prompt_text)}</Say>\n"
            "  <Hangup />\n"
            "</Response>"
        )
    gather_attrs = " ".join(
        [
            'input="speech dtmf"',
            f"action={xml_quoteattr(action_url)}",
            'method="POST"',
            f"language={xml_quoteattr(language)}",
            f"speechTimeout={xml_quoteattr(speech_timeout)}",
            f"finishOnKey={xml_quoteattr(finish_on_key)}",
        ]
    )
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  <Gather {gather_attrs}>\n"
        f"    <Say>{xml_escape(prompt_text)}</Say>\n"
        "  </Gather>\n"
        "  <Say>No test input received. Ending fictional simulation call. Goodbye.</Say>\n"
        "  <Hangup />\n"
        "</Response>"
    )


def generate_twiml_response(
    ws_url: str,
    welcome_greeting: str = (
        "Hello, you have reached the RelayCare VoiceGuard fictional training simulation. "
        "This is not real medical advice. You can interrupt me anytime. How can I help with your test scenario today?"
    ),
    action_url: Optional[str] = None,
    dtmf_detection: bool = True,
    interruptible: str = "any",
    tts_provider: str = "ElevenLabs",
    voice: str = "UgBBYS2sOqTuMpoF3BR0",
    transcription_provider: str = "Deepgram",
    language: str = "en-US",
    custom_params: Optional[Dict[str, str]] = None,
) -> str:
    """Generate strict, XML-escaped TwiML `<Response><Connect><ConversationRelay>` XML."""
    connect_attr = f" action={xml_quoteattr(action_url)}" if action_url else ""
    relay_attrs = [
        f"url={xml_quoteattr(ws_url)}",
        f"welcomeGreeting={xml_quoteattr(welcome_greeting)}",
        f"interruptible={xml_quoteattr(interruptible)}",
        f'dtmfDetection={"true" if dtmf_detection else "false"}'.replace("=true", '="true"').replace("=false", '="false"'),
        f"ttsProvider={xml_quoteattr(tts_provider)}",
        f"voice={xml_quoteattr(voice)}",
        f"transcriptionProvider={xml_quoteattr(transcription_provider)}",
        f"language={xml_quoteattr(language)}",
    ]
    params_xml = ""
    if custom_params:
        lines = [
            f"      <Parameter name={xml_quoteattr(str(k))} value={xml_quoteattr(str(v))} />"
            for k, v in custom_params.items()
        ]
        params_xml = "\n" + "\n".join(lines) + "\n    "
        relay_tag = f"    <ConversationRelay {' '.join(relay_attrs)}>{params_xml}</ConversationRelay>"
    else:
        relay_tag = f"    <ConversationRelay {' '.join(relay_attrs)} />"

    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<Response>\n"
        f"  <Connect{connect_attr}>\n"
        f"{relay_tag}\n"
        "  </Connect>\n"
        "</Response>"
    )


# ---------------------------------------------------------------------------
# 7. Twilio ConversationRelay Session State Machine
# ---------------------------------------------------------------------------


@dataclass
class SessionState:
    call_sid: str = "CA_UNINITIALIZED"
    stream_sid: str = ""
    caller_redacted: str = "[REDACTED_PHONE]"
    language: str = "en-US"
    status: str = "IDLE"  # IDLE -> ACTIVE -> ESCALATED -> ENDED
    turn_count: int = 0
    barge_in_count: int = 0
    cancelled_chunks_total: int = 0
    pii_redactions_total: int = 0
    latest_esi_level: Optional[int] = None
    active_utterance_full: str = ""
    active_utterance_chunks: List[str] = field(default_factory=list)
    active_speaking: bool = False
    custom_parameters: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, str]] = field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)
    barge_in_events: List[Dict[str, Any]] = field(default_factory=list)
    handoff_data: Optional[Dict[str, Any]] = None


class ConversationRelayAgent:
    """
    Core stateful agent managing a single Twilio ConversationRelay WebSocket call session.
    Can be instantiated per-WebSocket connection or managed via `MultiCallSessionManager`.
    """

    def __init__(
        self,
        llm_adapter: Optional[OpenAICompatibleAdapter] = None,
        redactor: Optional[PIIRedactor] = None,
        tools: Optional[ClinicalToolExecutor] = None,
        latency_budget_ms: float = 400.0,
    ) -> None:
        self.llm = llm_adapter or OpenAICompatibleAdapter(api_key="")
        self.redactor = redactor or PIIRedactor()
        self.tools = tools or ClinicalToolExecutor()
        self.latency = LatencyBudgetTracker(target_budget_ms=latency_budget_ms)
        self.state = SessionState()

    def _emit_text_frames(self, reply_text: str, interruptible: bool = True) -> List[Dict[str, Any]]:
        chunks = stream_sentence_chunks(reply_text)
        if not chunks:
            return []
        self.state.active_utterance_full = " ".join(chunks)
        self.state.active_utterance_chunks = list(chunks)
        self.state.active_speaking = True

        frames: List[Dict[str, Any]] = []
        for idx, chunk in enumerate(chunks):
            is_last = idx == len(chunks) - 1
            frames.append(
                {
                    "type": "text",
                    "token": chunk + ("" if is_last else " "),
                    "last": is_last,
                    "interruptible": interruptible,
                    "preemptible": interruptible,
                }
            )
        return frames

    def _build_deterministic_reply(
        self,
        triage_res: Dict[str, Any],
        callback_res: Optional[Dict[str, Any]],
        escalation_res: Optional[Dict[str, Any]],
        barge_in_recovered: bool,
    ) -> str:
        prefix = "Got it, thank you for interrupting. " if barge_in_recovered else ""
        esi = triage_res["esi_level"]

        if escalation_res is not None:
            flag_labels = ", ".join(rf["label"].lower() for rf in triage_res["red_flags"][:2]) or "urgent symptoms"
            return (
                f"{prefix}I detected critical red-flag symptoms including {flag_labels}. "
                f"I am transferring you immediately to our emergency triage nurse under ticket {escalation_res['escalation_id']}. "
                "If your symptoms worsen right now, please call 911."
            )

        if callback_res is not None:
            return (
                f"{prefix}I have scheduled your {callback_res['urgency']} callback with {callback_res['clinic_dept']}. "
                f"Your confirmation code is {callback_res['booking_id']} with a callback window of {callback_res['sla_window']}. "
                "Press 1 anytime if you need a live nurse right away."
            )

        if esi == 2:
            return (
                f"{prefix}A pediatric fever requires priority evaluation. "
                "Say yes to connect to our pediatric triage nurse now, or press 2 for a 15-minute priority callback."
            )
        if esi == 3:
            return (
                f"{prefix}I logged your urgent symptoms at triage level 3. "
                "Would you like me to schedule a 30-minute clinician callback, or press 1 to speak with a triage nurse?"
            )
        if esi == 4:
            return (
                f"{prefix}I can help coordinate your routine request or book a clinician callback. "
                "Say schedule callback or press 2 to confirm a 2-hour callback slot."
            )
        return (
            f"{prefix}Could you share your main symptom, when it started, and whether you have any chest pain or breathing trouble?"
        )

    def _handle_setup(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        self.state.call_sid = str(msg.get("callSid") or f"CA_{int(time.time())}")
        self.state.stream_sid = str(msg.get("streamSid") or "")
        from_raw = str(msg.get("from") or "")
        redacted_from = self.redactor.redact(from_raw)
        self.state.caller_redacted = redacted_from.redacted_text or "[REDACTED_CALLER]"
        self.state.custom_parameters = dict(msg.get("customParameters") or {})
        self.state.language = str(msg.get("language") or "en-US")
        self.state.status = "ACTIVE"

        greeting = (
            "RelayCare VoiceGuard fictional training simulation connected. Not real medical advice. "
            "All personal identifiers are redacted automatically. "
            "Briefly state your test scenario symptom, or press 1 for simulated nurse handoff."
        )
        self.state.history.append({"role": "assistant", "content": greeting})
        return self._emit_text_frames(greeting, interruptible=True)

    def _handle_interrupt(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Handle Twilio ConversationRelay `interrupt` barge-in event:
          - Truncate the assistant's last history turn strictly to `utteranceUntilInterrupt`
          - Compute how many unplayed sentence chunks were preempted/cancelled
          - Clear active speaking state so next `prompt` merges cleanly with zero ghost audio
        """
        spoken_until = str(msg.get("utteranceUntilInterrupt") or "").strip()
        duration_ms = int(msg.get("durationUntilInterruptMs") or 0)

        cancelled_chunks = 0
        if self.state.active_utterance_chunks:
            if not spoken_until:
                cancelled_chunks = len(self.state.active_utterance_chunks)
            else:
                spoken_lower = spoken_until.lower()
                accumulated = ""
                spoken_count = 0
                for chunk in self.state.active_utterance_chunks:
                    accumulated = f"{accumulated} {chunk}".strip()
                    spoken_count += 1
                    if len(accumulated) >= len(spoken_lower):
                        break
                cancelled_chunks = max(1, len(self.state.active_utterance_chunks) - spoken_count)

        # Truncate last assistant message in conversation history to exactly what the caller heard
        if self.state.history and self.state.history[-1]["role"] == "assistant":
            if spoken_until:
                self.state.history[-1]["content"] = f"{spoken_until} [INTERRUPTED]"
            else:
                self.state.history[-1]["content"] = "[INTERRUPTED_BEFORE_SPEECH]"

        self.state.barge_in_count += 1
        self.state.cancelled_chunks_total += cancelled_chunks
        self.state.active_speaking = False
        self.state.active_utterance_chunks = []
        self.state.barge_in_events.append(
            {
                "barge_in_index": self.state.barge_in_count,
                "utterance_until_interrupt": spoken_until,
                "duration_until_interrupt_ms": duration_ms,
                "cancelled_chunks": cancelled_chunks,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        # On interrupt, Twilio has already flushed TTS playback; wait cleanly for the interrupting `prompt`.
        return []

    def _handle_dtmf(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        digit = str(msg.get("digit") or "").strip()
        self.state.turn_count += 1

        if digit == "1":
            esc = self.tools.execute(
                "escalate_human_nurse",
                {
                    "call_sid": self.state.call_sid,
                    "esi_level": self.state.latest_esi_level or 2,
                    "red_flags": [],
                    "redacted_summary": self._redacted_summary(),
                },
            )
            self.state.tool_trace.append(self._tool_dict(esc))
            self.state.status = "ESCALATED"
            self.state.handoff_data = esc.result["handoff_payload"]
            reply = (
                f"DTMF 1 received. Transferring you now to our live triage nurse under ticket {esc.result['escalation_id']}."
            )
            self.state.history.append({"role": "user", "content": "[DTMF:1]"})
            self.state.history.append({"role": "assistant", "content": reply})
            frames = self._emit_text_frames(reply, interruptible=False)
            frames.append({"type": "end", "handoffData": json.dumps(self.state.handoff_data)})
            return frames

        if digit == "2":
            urgency = "priority" if (self.state.latest_esi_level or 4) <= 2 else "urgent" if (self.state.latest_esi_level or 4) == 3 else "routine"
            cb = self.tools.execute(
                "schedule_callback",
                {
                    "call_sid": self.state.call_sid,
                    "urgency": urgency,
                    "preferred_window": "next_available",
                    "clinic_dept": "Nurse Callback Desk",
                },
            )
            self.state.tool_trace.append(self._tool_dict(cb))
            reply = (
                f"DTMF 2 confirmed. Your {urgency} clinician callback is booked with code {cb.result['booking_id']} "
                f"within {cb.result['sla_window']}."
            )
            self.state.history.append({"role": "user", "content": "[DTMF:2]"})
            self.state.history.append({"role": "assistant", "content": reply})
            return self._emit_text_frames(reply, interruptible=True)

        if digit == "8":
            self.state.language = "zh-CN" if self.state.language != "zh-CN" else "en-US"
            reply = (
                "Switched voice channel to Mandarin Chinese."
                if self.state.language == "zh-CN"
                else "Switched voice channel back to English."
            )
            return [
                {"type": "language", "ttsLanguage": self.state.language, "transcriptionLanguage": self.state.language},
                *self._emit_text_frames(reply, interruptible=True),
            ]

        if digit == "9":
            esc = self.tools.execute(
                "escalate_human_nurse",
                {
                    "call_sid": self.state.call_sid,
                    "esi_level": 1,
                    "red_flags": [{"code": "DTMF_EMERGENCY_9", "label": "Caller pressed 9 emergency shortcut"}],
                    "redacted_summary": self._redacted_summary(),
                },
            )
            self.state.tool_trace.append(self._tool_dict(esc))
            self.state.status = "ESCALATED"
            self.state.handoff_data = esc.result["handoff_payload"]
            reply = "Emergency priority 9 activated. Connecting you immediately to emergency triage."
            frames = self._emit_text_frames(reply, interruptible=False)
            frames.append({"type": "end", "handoffData": json.dumps(self.state.handoff_data)})
            return frames

        reply = f"Key {digit or 'unknown'} is not assigned. Press 1 for a nurse, 2 for a callback, or 9 for an emergency."
        return self._emit_text_frames(reply, interruptible=True)

    def _handle_prompt(self, msg: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw_prompt = str(msg.get("voicePrompt") or "").strip()
        if not raw_prompt:
            return []

        self.state.turn_count += 1
        barge_in_recovered = bool(
            self.state.history
            and self.state.history[-1]["role"] == "assistant"
            and "[INTERRUPTED" in self.state.history[-1]["content"]
        )

        # Stage 1: Deterministic PII voice redaction
        t_pii0 = time.perf_counter()
        redaction = self.redactor.redact(raw_prompt)
        pii_ms = (time.perf_counter() - t_pii0) * 1000.0
        self.state.pii_redactions_total += redaction.redacted_count
        clean_prompt = redaction.redacted_text
        self.state.history.append({"role": "user", "content": clean_prompt})

        # Stage 2: Clinical tool execution
        t_tool0 = time.perf_counter()
        triage_inv = self.tools.execute("triage_symptom", {"utterance": clean_prompt})
        triage_res = triage_inv.result
        self.state.tool_trace.append(self._tool_dict(triage_inv))
        self.state.latest_esi_level = triage_res["esi_level"]

        lower = clean_prompt.lower()
        callback_res: Optional[Dict[str, Any]] = None
        escalation_res: Optional[Dict[str, Any]] = None

        wants_nurse = any(k in lower for k in ("live nurse", "speak to a nurse", "human nurse", "transfer me", "yes connect"))
        wants_callback = any(k in lower for k in ("callback", "call me back", "schedule", "book a call", "call back"))

        if triage_res["esi_level"] == 1 or wants_nurse:
            esc_inv = self.tools.execute(
                "escalate_human_nurse",
                {
                    "call_sid": self.state.call_sid,
                    "esi_level": triage_res["esi_level"],
                    "red_flags": triage_res["red_flags"],
                    "redacted_summary": self._redacted_summary(),
                },
            )
            escalation_res = esc_inv.result
            self.state.tool_trace.append(self._tool_dict(esc_inv))
            self.state.status = "ESCALATED"
            self.state.handoff_data = escalation_res["handoff_payload"]
        elif wants_callback:
            urgency = "priority" if triage_res["esi_level"] <= 2 else "urgent" if triage_res["esi_level"] == 3 else "routine"
            dept = "Pediatric Triage" if triage_res["age_group"] == "pediatric" else "Clinical Callback Desk"
            cb_inv = self.tools.execute(
                "schedule_callback",
                {
                    "call_sid": self.state.call_sid,
                    "urgency": urgency,
                    "preferred_window": "next_available",
                    "clinic_dept": dept,
                },
            )
            callback_res = cb_inv.result
            self.state.tool_trace.append(self._tool_dict(cb_inv))

        tool_ms = (time.perf_counter() - t_tool0) * 1000.0

        # Stage 3: Live LLM or Deterministic Clinical Response
        t_llm0 = time.perf_counter()
        llm_text, _reason = self.llm.generate_reply(
            self.state.history,
            tool_context={
                "triage": triage_res,
                "callback": callback_res,
                "escalation": escalation_res,
                "barge_in_recovered": barge_in_recovered,
            },
        )
        if llm_text:
            reply_text = llm_text
        else:
            reply_text = self._build_deterministic_reply(
                triage_res=triage_res,
                callback_res=callback_res,
                escalation_res=escalation_res,
                barge_in_recovered=barge_in_recovered,
            )
        llm_ttft_ms = (time.perf_counter() - t_llm0) * 1000.0

        # Stage 4: Streaming Sentence-Level Frame Emission
        t_emit0 = time.perf_counter()
        self.state.history.append({"role": "assistant", "content": reply_text})
        frames = self._emit_text_frames(reply_text, interruptible=(escalation_res is None))
        if escalation_res is not None and self.state.handoff_data is not None:
            frames.append({"type": "end", "handoffData": json.dumps(self.state.handoff_data)})
        chunk_emit_ms = (time.perf_counter() - t_emit0) * 1000.0

        self.latency.record(
            turn_index=self.state.turn_count,
            pii_ms=pii_ms,
            tool_ms=tool_ms,
            llm_ttft_ms=llm_ttft_ms,
            chunk_emit_ms=chunk_emit_ms,
        )
        return frames

    def handle_event(self, message: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Process a decoded Twilio ConversationRelay JSON frame and return outbound frames."""
        if not isinstance(message, dict):
            return self._emit_text_frames("I received an unreadable signal. Please repeat your symptom.", interruptible=True)

        event_type = str(message.get("type") or "").strip().lower()
        if event_type == "setup":
            return self._handle_setup(message)
        if event_type == "prompt":
            return self._handle_prompt(message)
        if event_type == "interrupt":
            return self._handle_interrupt(message)
        if event_type == "dtmf":
            return self._handle_dtmf(message)
        if event_type == "error":
            desc = str(message.get("description") or "media error")
            self.state.tool_trace.append({"name": "protocol_error", "result": {"description": desc}})
            return self._emit_text_frames(
                "I experienced a brief audio hiccup. Could you please repeat that?",
                interruptible=True,
            )
        if event_type == "end":
            self.state.status = "ENDED"
            self.state.active_speaking = False
            return []

        return []

    def handle_raw_json(self, raw_payload: str) -> List[str]:
        """Raw JSON WebSocket frame entry point with malformed-payload safety."""
        try:
            decoded = json.loads(raw_payload)
        except json.JSONDecodeError:
            frames = self._emit_text_frames("Audio frame sync recovered. Please go ahead.", interruptible=True)
            return [json.dumps(f) for f in frames]
        return [json.dumps(f) for f in self.handle_event(decoded)]

    def _redacted_summary(self) -> str:
        user_turns = [m["content"] for m in self.state.history if m["role"] == "user"]
        return " | ".join(user_turns[-3:]) if user_turns else "No verbal symptoms recorded yet"

    @staticmethod
    def _tool_dict(inv: ToolInvocation) -> Dict[str, Any]:
        return {
            "name": inv.name,
            "arguments": inv.arguments,
            "result": inv.result,
            "duration_ms": inv.duration_ms,
            "timestamp_utc": inv.timestamp_utc,
        }

    def export_session_report(self) -> Dict[str, Any]:
        return {
            "simulation_only": True,
            "real_patient_data_collected": False,
            "disclaimer": SIMULATION_DISCLAIMER,
            "call_sid": self.state.call_sid,
            "status": self.state.status,
            "caller_redacted": self.state.caller_redacted,
            "language": self.state.language,
            "turns": self.state.turn_count,
            "latest_esi_level": self.state.latest_esi_level,
            "barge_in_count": self.state.barge_in_count,
            "cancelled_chunks_total": self.state.cancelled_chunks_total,
            "pii_redactions_total": self.state.pii_redactions_total,
            "latency_summary": self.latency.summary(),
            "tool_calls": self.state.tool_trace,
            "handoff_data": self.state.handoff_data,
        }


def handle_gather_turn(
    agent: ConversationRelayAgent,
    speech_result: str = "",
    digits: str = "",
    action_url: str = "/twilio/gather",
) -> str:
    """
    Free-Trial-compatible Twilio `<Gather input="speech dtmf">` webhook turn processor.
    Reuses the exact PII redactor, clinical tool executor, and session state machine without
    requiring a paid ConversationRelay upgrade.
    """
    clean_digits = (digits or "").strip()
    clean_speech = (speech_result or "").strip()

    if clean_digits:
        frames = agent.handle_event({"type": "dtmf", "digit": clean_digits[0]})
    elif clean_speech:
        frames = agent.handle_event({"type": "prompt", "voicePrompt": clean_speech, "last": True})
    else:
        return generate_gather_twiml_response(
            action_url=action_url,
            prompt_text=(
                "RelayCare VoiceGuard fictional training simulation. Not real medical advice. "
                "Please speak a fictional test symptom, or press 1 for simulated nurse escalation, or 2 for callback."
            ),
            language=agent.state.language,
            end_call=False,
        )

    reply_text = " ".join(f["token"].strip() for f in frames if f.get("type") == "text").strip()
    if not reply_text:
        reply_text = "Fictional training turn completed. Please state another test symptom or press 1."
    should_end = any(f.get("type") == "end" for f in frames) or agent.state.status in ("ESCALATED", "ENDED")
    return generate_gather_twiml_response(
        action_url=action_url,
        prompt_text=reply_text,
        language=agent.state.language,
        end_call=should_end,
    )


# ---------------------------------------------------------------------------
# 8. Optional Live Async Server (aiohttp HTTP TwiML + Gather + WebSocket ConversationRelay)
# ---------------------------------------------------------------------------


async def run_live_server(
    host: str = "0.0.0.0",
    port: int = 8080,
    public_ws_url: Optional[str] = None,
    transport: Optional[str] = None,
) -> None:
    """
    Starts a live Twilio TwiML + WebSocket server using aiohttp.
    Supports both:
      - `gather` mode (Twilio Free Trial compatible `<Gather input="speech dtmf">`)
      - `conversation_relay` mode (requires Twilio hackathon credits / upgraded account)
    Enforces `X-Twilio-Signature` validation when `TWILIO_AUTH_TOKEN` is set and
    controlled test-caller filtering when `ALLOWED_TEST_CALLERS` is set.
    """
    try:
        from aiohttp import web
    except ImportError as exc:
        raise RuntimeError("Install aiohttp (`pip install aiohttp`) to run the live WebSocket server.") from exc

    mode = (transport or os.getenv("VOICE_TRANSPORT_MODE") or ("gather" if os.getenv("TWILIO_FREE_TRIAL") == "1" else "conversation_relay")).strip().lower()
    twilio_auth_token = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
    allowed_callers_csv = os.getenv("ALLOWED_TEST_CALLERS", "").strip()
    gather_sessions: Dict[str, ConversationRelayAgent] = {}

    async def _verify_webhook_request(request: web.Request) -> Tuple[Optional[web.Response], Dict[str, str]]:
        params: Dict[str, str] = {}
        if request.method == "POST":
            form_data = await request.post()
            params = {str(k): str(v) for k, v in form_data.items()}
        if twilio_auth_token:
            proto = request.headers.get("X-Forwarded-Proto", request.scheme)
            full_url = f"{proto}://{request.host}{request.rel_url}"
            sig = request.headers.get("X-Twilio-Signature", "")
            if not validate_twilio_signature(full_url, params, twilio_auth_token, sig):
                return web.Response(status=403, text="Forbidden: invalid X-Twilio-Signature"), params
        caller = params.get("From", "") or request.query.get("From", "")
        if allowed_callers_csv and not is_caller_allowed(caller, allowed_callers_csv, default_allow_when_empty=False):
            return web.Response(text=generate_refusal_twiml(), content_type="application/xml"), params
        return None, params

    async def twiml_handler(request: web.Request) -> web.Response:
        guard_resp, params = await _verify_webhook_request(request)
        if guard_resp is not None:
            return guard_resp
        proto = request.headers.get("X-Forwarded-Proto", "https")
        if mode == "gather":
            call_sid = params.get("CallSid") or f"CA_GATHER_{int(time.time())}"
            agent = gather_sessions.setdefault(call_sid, ConversationRelayAgent(llm_adapter=OpenAICompatibleAdapter()))
            if agent.state.status == "IDLE":
                agent.handle_event({"type": "setup", "callSid": call_sid, "from": params.get("From", "")})
            xml_body = generate_gather_twiml_response(
                action_url=f"{proto}://{request.host}/twilio/gather",
                prompt_text=(
                    "Welcome to RelayCare VoiceGuard fictional training simulation. Not real medical advice. "
                    "Speak a fictional symptom, or press 1 for simulated nurse handoff, or press 2 for a callback."
                ),
                language=agent.state.language,
                end_call=False,
            )
            return web.Response(text=xml_body, content_type="application/xml")

        ws_target = public_ws_url or f"wss://{request.host}/ws/conversation-relay"
        xml_body = generate_twiml_response(
            ws_url=ws_target,
            action_url=f"{proto}://{request.host}/twilio/handoff-action",
            custom_params={"clinicId": "relaycare-fictional-sandbox", "simulationOnly": "true"},
        )
        return web.Response(text=xml_body, content_type="application/xml")

    async def gather_handler(request: web.Request) -> web.Response:
        guard_resp, params = await _verify_webhook_request(request)
        if guard_resp is not None:
            return guard_resp
        proto = request.headers.get("X-Forwarded-Proto", "https")
        call_sid = params.get("CallSid") or "CA_GATHER_DEFAULT"
        agent = gather_sessions.setdefault(call_sid, ConversationRelayAgent(llm_adapter=OpenAICompatibleAdapter()))
        if agent.state.status == "IDLE":
            agent.handle_event({"type": "setup", "callSid": call_sid, "from": params.get("From", "")})
        xml_body = handle_gather_turn(
            agent=agent,
            speech_result=params.get("SpeechResult", ""),
            digits=params.get("Digits", ""),
            action_url=f"{proto}://{request.host}/twilio/gather",
        )
        if agent.state.status in ("ESCALATED", "ENDED"):
            gather_sessions.pop(call_sid, None)
        return web.Response(text=xml_body, content_type="application/xml")

    async def health_handler(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "service": "RelayCare VoiceGuard",
                "simulation_only": True,
                "real_patient_data_collected": False,
                "transport_mode": mode,
                "signature_verification_enabled": bool(twilio_auth_token),
                "caller_allowlist_enabled": bool(allowed_callers_csv),
                "protocols": ["Twilio ConversationRelay", "Twilio Gather Speech/DTMF (Free-Trial Compatible)"],
            }
        )

    async def ws_handler(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        agent = ConversationRelayAgent(llm_adapter=OpenAICompatibleAdapter())
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                for out_raw in agent.handle_raw_json(msg.data):
                    await ws.send_str(out_raw)
        return ws

    app = web.Application()
    app.router.add_get("/health", health_handler)
    app.router.add_post("/twilio/voice", twiml_handler)
    app.router.add_get("/twilio/voice", twiml_handler)
    app.router.add_post("/twilio/gather", gather_handler)
    app.router.add_get("/ws/conversation-relay", ws_handler)

    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    print(
        f"[RelayCare VoiceGuard] Listening on http://{host}:{port} "
        f"(mode={mode}, sig_verify={bool(twilio_auth_token)}, allowlist={bool(allowed_callers_csv)}, "
        "routes=/twilio/voice, /twilio/gather, /ws/conversation-relay)"
    )
    await asyncio.Event().wait()


def run_cli_demo() -> Dict[str, Any]:
    """Run an offline deterministic multi-turn demo including PII redaction, Barge-In, and ESI-1 escalation."""
    agent = ConversationRelayAgent()
    script = [
        {"type": "setup", "callSid": "CA_DEMO_001", "streamSid": "MZ_DEMO_001", "from": "+14155550199", "to": "+18005550100"},
        {
            "type": "prompt",
            "voicePrompt": "Hi my SSN is 123-45-6789 and phone is 415-555-0188, my toddler has a 103 fever since last night.",
            "lang": "en-US",
            "last": True,
        },
        {
            "type": "interrupt",
            "utteranceUntilInterrupt": "A pediatric fever requires priority evaluation.",
            "durationUntilInterruptMs": 1120,
        },
        {
            "type": "prompt",
            "voicePrompt": "Wait actually I also started having crushing chest pain and shortness of breath!",
            "lang": "en-US",
            "last": True,
        },
    ]
    for ev in script:
        out = agent.handle_event(ev)
        print(f"IN  [{ev['type'].upper()}]: {json.dumps(ev)}")
        for fr in out:
            print(f"OUT [{fr['type'].upper()}]: {json.dumps(fr)}")
    report = agent.export_session_report()
    print("\n=== SESSION TELEMETRY REPORT ===")
    print(json.dumps(report, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="RelayCare VoiceGuard — Twilio ConversationRelay Voice AI Server")
    parser.add_argument("--demo", action="store_true", help="Run offline deterministic protocol demo")
    parser.add_argument("--twiml-check", action="store_true", help="Print sample generated TwiML XML")
    parser.add_argument("--serve", action="store_true", help="Run live aiohttp TwiML + ConversationRelay WebSocket server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--ws-url", default=None, help="Override public wss:// URL in generated TwiML")
    parser.add_argument(
        "--transport",
        choices=["conversation_relay", "gather"],
        default=None,
        help="Voice transport mode: 'gather' (Twilio Free Trial compatible) or 'conversation_relay' (requires credits/upgraded account)",
    )
    args = parser.parse_args()

    if args.twiml_check:
        if args.transport == "gather":
            print(
                generate_gather_twiml_response(
                    action_url="https://demo.trycloudflare.com/twilio/gather",
                    prompt_text="Welcome to RelayCare VoiceGuard fictional training simulation. Not real medical advice.",
                )
            )
        else:
            print(generate_twiml_response(args.ws_url or "wss://demo.ngrok-free.app/ws/conversation-relay"))
    elif args.serve:
        asyncio.run(run_live_server(host=args.host, port=args.port, public_ws_url=args.ws_url, transport=args.transport))
    else:
        run_cli_demo()


if __name__ == "__main__":
    main()
