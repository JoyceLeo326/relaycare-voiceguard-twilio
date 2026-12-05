# RelayCare VoiceGuard

> **⚠️ Hackathon Prototype — Fictional Training Simulation Only**: Use fictional test scenarios only. No calls are routed to any real nurse, clinician, or emergency service; zero real patient data (PHI) is collected or stored; **not for real medical care or public medical triage**.

> **Sub-400ms Barge-In, Twilio Signature-Verified & Dual-Transport Voice AI Prototype (ConversationRelay + Free-Trial `<Gather>` Fallback)**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](server/relay_agent.py)
[![Tests: 24/24 PASS](https://img.shields.io/badge/Tests-24%2F24%20PASS-brightgreen.svg)](tests/test_relay_agent.py)

**Builder**: Jiarui Liu (`jrleo326@gmail.com`) · Kunming University of Science and Technology (B.Eng. Computer Science & Technology, Junior)

---

## Architecture & Twilio Compliance Highlights

1. **Dual Twilio Voice Transports (`server/relay_agent.py`)**:
   - **Path A — `<Connect><ConversationRelay>` (Hackathon Credits / Paid Twilio Account)**: Full bidirectional WebSocket state machine (`setup`, `prompt`, `interrupt`, `dtmf`, `error`, `end`) emitting sentence-chunked `text` tokens, bilingual `language` switches, and `end` frames with structured `handoffData`.
   - **Path B — `<Gather input="speech dtmf">` (Twilio Free Trial Compatible, `--transport gather`)**: Because **Twilio Free Trial accounts do not support `ConversationRelay`**, RelayCare VoiceGuard includes a first-class multi-turn `/twilio/gather` TwiML route sharing the exact same PII redactor and deterministic triage state machine—no paid account upgrade required!
2. **Official `X-Twilio-Signature` HMAC-SHA1 Verification & Controlled Test-Caller Allowlist**:
   - Validates every Twilio POST webhook with constant-time HMAC-SHA1 (`TWILIO_AUTH_TOKEN`, verified against Twilio's official documentation test vector).
   - Restricts live sandbox calls strictly to pre-authorized synthetic test callers via `ALLOWED_TEST_CALLERS` (unlisted callers receive a polite `<Hangup/>` with zero data logged).
3. **True Natural Barge-In Truncation**:
   - On `interrupt`, truncates assistant conversation history strictly to `utteranceUntilInterrupt`, cancels unplayed sentence chunks, and cleanly acknowledges interruption on the next turn.
4. **Deterministic Zero-Latency PII Voice Redaction & Fail-Safe Fallback**:
   - Strips `SSN`, `PHONE`, `EMAIL`, `CREDIT_CARD`, `MRN`, and `DOB` in `<0.05 ms` before reasoning or audit logging.
   - Runs **100% offline with zero API keys** in deterministic simulation mode, or hot-swaps any OpenAI-compatible LLM (`OPENAI_API_KEY`) with a 2.5s timeout fail-safe fallback.

---

## Repository Structure

```text
repo/
├── LICENSE                      # MIT License
├── requirements.txt             # Optional aiohttp/websockets for live Twilio webhook server
├── server/
│   ├── __init__.py
│   ├── relay_agent.py           # ConversationRelay + Free-Trial Gather server, X-Twilio-Signature, Allowlist, PII Redactor & Tools
│   └── twiml_templates.xml      # XML templates for ConversationRelay & Free-Trial <Gather> fallback
├── tests/
│   └── test_relay_agent.py      # 24-case unit test suite (100% PASS)
├── demo/
│   └── voice_console.html       # Zero-CDN fictional simulation console, WS frame inspector & latency histogram
└── README.md
```

---

## Quick Start & Verification (Zero API Keys Required)

### 1. Run the 24-Case Unit Test Suite
```bash
python tests/test_relay_agent.py
```

### 2. Run Offline CLI Demos & TwiML Checks
```bash
python server/relay_agent.py --demo
python server/relay_agent.py --twiml-check --transport gather
python server/relay_agent.py --twiml-check --transport conversation_relay
```

### 3. Open the Zero-CDN Interactive Simulation Console
Open `demo/voice_console.html` directly in Chrome / Edge / Firefox to test synthetic Scenarios A/B/C, trigger Barge-In (`interrupt`), inspect JSON frames, and verify zero-PII audit redaction.

---

## Controlled Live Twilio Sandbox Setup (No Paid Auto-Upgrade Required)

> **Important**: Do **NOT** auto-upgrade a Twilio account to paid billing unless you explicitly decide to, and **NEVER** expose a public real-patient medical hotline.

1. **Install live server dependency**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Choose your authorized transport path**:
   - **Option A (Free Trial Compatible — `<Gather input="speech dtmf">`)**:
     ```bash
     export TWILIO_AUTH_TOKEN="<YOUR_TWILIO_AUTH_TOKEN>"
     export ALLOWED_TEST_CALLERS="+1YOUR_VERIFIED_TEST_NUMBER"
     python server/relay_agent.py --serve --transport gather --host 0.0.0.0 --port 8080
     ```
   - **Option B (`ConversationRelay` — after requesting official Twilio Hackathon promo credits from organizers)**:
     ```bash
     export TWILIO_AUTH_TOKEN="<YOUR_TWILIO_AUTH_TOKEN>"
     export ALLOWED_TEST_CALLERS="+1YOUR_VERIFIED_TEST_NUMBER"
     python server/relay_agent.py --serve --transport conversation_relay --host 0.0.0.0 --port 8080
     ```
3. **Expose HTTPS via Cloudflare Tunnel or ngrok** and configure your Twilio test number's **A call comes in** webhook (`HTTP POST`) to `https://<YOUR-TUNNEL-HOST>/twilio/voice`.
4. **Verify health & security flags**:
   ```bash
   curl https://<YOUR-TUNNEL-HOST>/health
   ```
