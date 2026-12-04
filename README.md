# RelayCare VoiceGuard

**Hackathon prototype. Use fictional scenarios only. No calls are routed to a real nurse or emergency service. Not for patient care.**

> **Sub-400ms Barge-In & Tool-Calling Clinical Triage Voice AI Agent for Twilio ConversationRelay**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](server/relay_agent.py)
[![Tests: 18/18 PASS](https://img.shields.io/badge/Tests-18%2F18%20PASS-brightgreen.svg)](tests/test_relay_agent.py)

**Builder**: Jiarui Liu (`jrleo326@gmail.com`) · Kunming University of Science and Technology (B.Eng. Computer Science & Technology, Junior)

---

## Why RelayCare VoiceGuard?

Clinical after-hours phone triage breaks down when voice bots talk over anxious callers, leak caller PII into third-party LLM logs, or stall when an upstream LLM experiences latency spikes.

**RelayCare VoiceGuard** solves all four telephony engineering challenges on top of **Twilio `<Connect><ConversationRelay>`**:

1. **Full Twilio ConversationRelay WebSocket State Machine (`server/relay_agent.py`)**:
   - Handles inbound `setup`, `prompt`, `interrupt`, `dtmf`, `error`, and `end` JSON frames.
   - Emits sentence-chunked `text` frames (`interruptible` / `preemptible`), `language` switches, and `end` warm-handoff frames with structured `handoffData`.
2. **True Natural Barge-In Truncation**:
   - On `interrupt`, immediately truncates assistant conversation history to exact `utteranceUntilInterrupt`, counts preempted TTS chunks, prevents hallucinated context from unplayed audio, and cleanly acknowledges the caller's interruption on the next `prompt`.
3. **Deterministic Zero-Latency PII Voice Redaction**:
   - Strips `SSN`, `PHONE`, `EMAIL`, `CREDIT_CARD`, `MRN`, and `DOB` *before* LLM routing, tool execution, or audit persistence while leaving clinical symptoms untouched.
4. **Safe Clinical Tool-Calling + Zero-Drop Dual-Mode Engine**:
   - Deterministic `triage_symptom` (ESI Levels 1–5 + 16 cardiac/stroke/airway red-flag rules), `schedule_callback`, and `escalate_human_nurse`.
   - Runs **100% offline with zero API keys** in deterministic clinical mode, or hot-swaps any **OpenAI-compatible LLM** (`OPENAI_API_KEY` / `OPENAI_BASE_URL` / `VOICEGUARD_MODEL`) with automatic 2.5s timeout fallback so a patient call **never drops**.

---

## Repository Structure

```text
repo/
├── LICENSE                      # MIT License
├── requirements.txt             # Optional aiohttp/websockets for live Twilio server
├── server/
│   ├── __init__.py
│   ├── relay_agent.py           # Full ConversationRelay state machine, tools, PII redactor, TwiML & live server
│   └── twiml_templates.xml      # Production <Connect><ConversationRelay> & handoff TwiML templates
├── tests/
│   └── test_relay_agent.py      # 18-case unit test suite (100% PASS)
├── demo/
│   └── voice_console.html       # Zero-CDN interactive voice simulator, WS frame inspector & latency histogram
└── README.md
```

---

## Quick Start & Verification (Zero API Keys Required)

### 1. Run the 18-Case Unit Test Suite
```bash
python tests/test_relay_agent.py
```
**Verified Benchmark Output**:
- **Tests**: `18/18 PASS` in `0.321s`
- **Engine Latency**: `P50 = 0.069 ms`, `P95 = 0.091 ms`
- **Projected E2E Telephony Latency** (Deepgram Nova-3 + ElevenLabs Flash v2.5 + WSS RTT): `P95 = 215.1 ms` (**100% within `<400 ms` budget**)
- **Raw PII Retained in Audit Trail**: `0`

### 2. Run the Offline CLI Protocol Demo
```bash
python server/relay_agent.py --demo
python server/relay_agent.py --twiml-check
```

### 3. Open the Zero-CDN Interactive Voice Console
Open `demo/voice_console.html` directly in Chrome / Edge / Firefox:
- Click **Scenario A (Chest Pain ESI-1)**, **Scenario B (Pediatric Fever + Barge-In)**, or **Scenario C (PII Redaction + Callback)**
- Click **⚡ Trigger Barge-In (interrupt)** mid-stream or use the **DTMF Keypad** (`1`, `2`, `8`, `9`)
- Toggle **🔊 Web Speech TTS** to hear live browser voice synthesis

---

## Codex 5-Minute Live Twilio Deployment Playbook (Free Trial + Tunnel)

1. **Install live server dependency**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Start RelayCare VoiceGuard locally** (optional: export `OPENAI_API_KEY` for live LLM responses):
   ```bash
   python server/relay_agent.py --serve --host 0.0.0.0 --port 8080
   ```
3. **Expose HTTPS + WSS via Cloudflare Tunnel or ngrok**:
   ```bash
   # Option A: Cloudflare Quick Tunnel (no account required)
   cloudflared tunnel --url http://localhost:8080

   # Option B: ngrok
   ngrok http 8080
   ```
4. **Configure Twilio Free Trial Phone Number**:
   - In Twilio Console → **Phone Numbers → Manage → Active Numbers → Select Trial Number**
   - Under **Voice Configuration → A call comes in**:
     - Method: `Webhook` (`HTTP POST`)
     - URL: `https://<YOUR-TUNNEL-HOST>/twilio/voice`
   - Ensure **ConversationRelay** is enabled in Twilio Console (Voice → Settings → General).
5. **Dial Your Twilio Number**:
   - Speak a symptom (e.g., *"My toddler has a 103 fever"*), **interrupt the bot mid-sentence** to verify natural Barge-In recovery, or press `1` / `2` / `9` on the phone keypad!
6. **Verify Health Endpoint**:
   ```bash
   curl https://<YOUR-TUNNEL-HOST>/health
   ```
