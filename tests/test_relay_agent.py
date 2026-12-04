#!/usr/bin/env python3
"""Comprehensive 18-case unit test suite for RelayCare VoiceGuard (Twilio ConversationRelay)."""
from __future__ import annotations

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from server.relay_agent import (
    ClinicalToolExecutor,
    ConversationRelayAgent,
    LatencyBudgetTracker,
    OpenAICompatibleAdapter,
    PIIRedactor,
    generate_twiml_response,
    stream_sentence_chunks,
)


class TestRelayCareVoiceGuard(unittest.TestCase):
    def test_01_setup_handshake_and_greeting_stream(self) -> None:
        agent = ConversationRelayAgent()
        frames = agent.handle_event(
            {
                "type": "setup",
                "callSid": "CA9001",
                "streamSid": "MZ9001",
                "from": "+14155551234",
                "to": "+18005559999",
                "customParameters": {"clinicId": "relaycare-01"},
            }
        )
        self.assertEqual(agent.state.status, "ACTIVE")
        self.assertEqual(agent.state.call_sid, "CA9001")
        self.assertIn("[REDACTED_PHONE]", agent.state.caller_redacted)
        self.assertGreaterEqual(len(frames), 2)
        self.assertTrue(all(f["type"] == "text" for f in frames))
        self.assertFalse(frames[0]["last"])
        self.assertTrue(frames[-1]["last"])

    def test_02_twiml_generator_valid_xml_and_escaping(self) -> None:
        xml_str = generate_twiml_response(
            ws_url="wss://voiceguard.example.com/ws?env=prod&v=2",
            welcome_greeting='Hello & welcome to "RelayCare" <Triage>.',
            action_url="https://voiceguard.example.com/twilio/handoff?clinic=a&b=1",
            custom_params={"clinicId": "urgent-1", "hipaa": "strict"},
        )
        root = ET.fromstring(xml_str)
        self.assertEqual(root.tag, "Response")
        connect = root.find("Connect")
        self.assertIsNotNone(connect)
        relay = connect.find("ConversationRelay")
        self.assertIsNotNone(relay)
        self.assertEqual(relay.attrib["url"], "wss://voiceguard.example.com/ws?env=prod&v=2")
        self.assertEqual(relay.attrib["dtmfDetection"], "true")
        params = {p.attrib["name"]: p.attrib["value"] for p in relay.findall("Parameter")}
        self.assertEqual(params["hipaa"], "strict")

    def test_03_pii_redactor_strips_all_sensitive_entities_preserves_symptoms(self) -> None:
        redactor = PIIRedactor()
        raw = (
            "My SSN is 123-45-6789, email john.doe@clinic.org, phone (415) 555-0192, "
            "card 4532-1111-2222-3333, MRN: AB99281, DOB 04/12/1988, and I have severe chest pain."
        )
        res = redactor.redact(raw)
        self.assertGreaterEqual(res.redacted_count, 6)
        for leaked in ("123-45-6789", "john.doe@clinic.org", "555-0192", "4532-1111", "AB99281", "04/12/1988"):
            self.assertNotIn(leaked, res.redacted_text)
        self.assertIn("severe chest pain", res.redacted_text)
        self.assertIn("SSN", res.entity_types)
        self.assertIn("EMAIL", res.entity_types)
        self.assertIn("PHONE", res.entity_types)

    def test_04_sentence_chunker_respects_boundaries_and_length(self) -> None:
        text = (
            "First sentence is short. Second sentence explains that we are scheduling your priority pediatric "
            "callback with our triage nurse right away so you receive guidance safely within fifteen minutes. "
            "Press 1 anytime!"
        )
        chunks = stream_sentence_chunks(text, max_chunk_chars=95)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertEqual(chunks[0], "First sentence is short.")
        self.assertTrue(all(len(c) <= 95 for c in chunks))
        self.assertEqual(chunks[-1], "Press 1 anytime!")

    def test_05_esi1_red_flag_chest_pain_triggers_immediate_escalation_and_end_frame(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_REDFLAG"})
        frames = agent.handle_event(
            {
                "type": "prompt",
                "voicePrompt": "I suddenly have crushing chest pain and shortness of breath.",
                "last": True,
            }
        )
        self.assertEqual(agent.state.latest_esi_level, 1)
        self.assertEqual(agent.state.status, "ESCALATED")
        self.assertEqual(frames[-1]["type"], "end")
        handoff = json.loads(frames[-1]["handoffData"])
        self.assertEqual(handoff["esiLevel"], 1)
        self.assertIn("CARDIAC_CHEST_PAIN", handoff["redFlagCodes"])
        self.assertIn("RESPIRATORY_DISTRESS", handoff["redFlagCodes"])

    def test_06_routine_callback_booking_tool_invocation(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_CB01"})
        frames = agent.handle_event(
            {
                "type": "prompt",
                "voicePrompt": "I have a mild cough and would like to schedule a callback for a prescription refill.",
                "last": True,
            }
        )
        self.assertEqual(agent.state.latest_esi_level, 4)
        tool_names = [t["name"] for t in agent.state.tool_trace]
        self.assertIn("triage_symptom", tool_names)
        self.assertIn("schedule_callback", tool_names)
        joined_reply = " ".join(f["token"] for f in frames if f["type"] == "text")
        self.assertIn("RC-", joined_reply)

    def test_07_barge_in_interrupt_truncates_history_and_recovers_cleanly(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_BARGE"})
        agent.handle_event(
            {"type": "prompt", "voicePrompt": "My toddler has a high fever of 103 since midnight.", "last": True}
        )
        self.assertTrue(agent.state.active_speaking)
        interrupt_out = agent.handle_event(
            {
                "type": "interrupt",
                "utteranceUntilInterrupt": "A pediatric fever requires priority evaluation.",
                "durationUntilInterruptMs": 940,
            }
        )
        self.assertEqual(interrupt_out, [])
        self.assertFalse(agent.state.active_speaking)
        self.assertEqual(agent.state.barge_in_count, 1)
        self.assertGreaterEqual(agent.state.cancelled_chunks_total, 1)
        self.assertIn("[INTERRUPTED]", agent.state.history[-1]["content"])

        follow_frames = agent.handle_event(
            {"type": "prompt", "voicePrompt": "Please schedule a callback right away.", "last": True}
        )
        joined = " ".join(f["token"] for f in follow_frames if f["type"] == "text")
        self.assertIn("thank you for interrupting", joined.lower())
        self.assertIn("RC-", joined)

    def test_08_rapid_multi_barge_in_stress_test(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_STRESS"})
        for idx in range(3):
            agent.handle_event({"type": "prompt", "voicePrompt": f"Update {idx}: still having migraine and dizzy feeling."})
            agent.handle_event(
                {
                    "type": "interrupt",
                    "utteranceUntilInterrupt": "I logged your urgent symptoms",
                    "durationUntilInterruptMs": 420 + idx * 50,
                }
            )
        self.assertEqual(agent.state.barge_in_count, 3)
        self.assertEqual(len(agent.state.barge_in_events), 3)
        self.assertFalse(agent.state.active_speaking)

    def test_09_dtmf_routing_nurse_callback_language_emergency_and_invalid(self) -> None:
        # DTMF 2 -> callback
        a2 = ConversationRelayAgent()
        a2.handle_event({"type": "setup", "callSid": "CA_D2"})
        f2 = a2.handle_event({"type": "dtmf", "digit": "2"})
        self.assertIn("RC-", " ".join(f["token"] for f in f2 if f["type"] == "text"))

        # DTMF 8 -> bilingual language switch
        f8 = a2.handle_event({"type": "dtmf", "digit": "8"})
        self.assertEqual(f8[0]["type"], "language")
        self.assertEqual(f8[0]["ttsLanguage"], "zh-CN")

        # DTMF invalid -> helpful recovery
        finv = a2.handle_event({"type": "dtmf", "digit": "#"})
        self.assertIn("not assigned", " ".join(f["token"] for f in finv if f["type"] == "text").lower())

        # DTMF 1 -> nurse escalation
        a1 = ConversationRelayAgent()
        a1.handle_event({"type": "setup", "callSid": "CA_D1"})
        f1 = a1.handle_event({"type": "dtmf", "digit": "1"})
        self.assertEqual(f1[-1]["type"], "end")
        self.assertEqual(a1.state.status, "ESCALATED")

        # DTMF 9 -> emergency escalation ESI 1
        a9 = ConversationRelayAgent()
        a9.handle_event({"type": "setup", "callSid": "CA_D9"})
        f9 = a9.handle_event({"type": "dtmf", "digit": "9"})
        self.assertEqual(f9[-1]["type"], "end")
        self.assertEqual(json.loads(f9[-1]["handoffData"])["esiLevel"], 1)

    def test_10_malformed_json_and_error_frame_never_crash(self) -> None:
        agent = ConversationRelayAgent()
        out_bad = agent.handle_raw_json("{not valid json!!!")
        self.assertGreaterEqual(len(out_bad), 1)
        decoded = json.loads(out_bad[0])
        self.assertEqual(decoded["type"], "text")

        out_err = agent.handle_event({"type": "error", "description": "STT packet loss"})
        self.assertGreaterEqual(len(out_err), 1)
        self.assertEqual(out_err[0]["type"], "text")

    def test_11_openai_adapter_failsafe_fallback_zero_call_drop(self) -> None:
        # Invalid local endpoint triggers guaranteed network fallback without raising
        adapter = OpenAICompatibleAdapter(
            api_key="test-dummy-key",
            base_url="http://127.0.0.1:9",
            timeout_s=0.15,
        )
        reply, err = adapter.generate_reply([{"role": "user", "content": "I have a sore throat"}], {"esi": 4})
        self.assertIsNone(reply)
        self.assertTrue(err and err.startswith("llm_fallback:"))

        agent = ConversationRelayAgent(llm_adapter=adapter)
        agent.handle_event({"type": "setup", "callSid": "CA_FALLBACK"})
        frames = agent.handle_event({"type": "prompt", "voicePrompt": "I have a sore throat and mild cough."})
        self.assertGreaterEqual(len(frames), 1)
        self.assertTrue(all(f["type"] == "text" for f in frames))

    def test_12_sub_400ms_latency_budget_profiler(self) -> None:
        agent = ConversationRelayAgent(latency_budget_ms=400.0)
        agent.handle_event({"type": "setup", "callSid": "CA_PERF"})
        prompts = [
            "Hello, I have a mild cough for two days.",
            "My email is alice@test.org and I want a callback.",
            "Actually I also feel post-op dizziness.",
            "Now I have sudden slurred speech and face drooping.",
        ]
        for p in prompts:
            agent.handle_event({"type": "prompt", "voicePrompt": p})
        summary = agent.latency.summary()
        self.assertEqual(summary["turns"], 4)
        self.assertLess(summary["projected_e2e_p95_ms"], 400.0)
        self.assertEqual(summary["budget_compliance_pct"], 100.0)

    def test_13_audit_trail_contains_zero_raw_pii(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_AUDIT", "from": "+14155559876"})
        agent.handle_event(
            {
                "type": "prompt",
                "voicePrompt": "Call me back at 415-555-7777 or ssn 987-65-4321, chest pain right now!",
            }
        )
        serialized_report = json.dumps(agent.export_session_report())
        serialized_history = json.dumps(agent.state.history)
        for secret in ("4155559876", "415-555-7777", "987-65-4321"):
            self.assertNotIn(secret, serialized_report)
            self.assertNotIn(secret, serialized_history)

    def test_14_pediatric_fever_esi2_classification(self) -> None:
        tools = ClinicalToolExecutor()
        inv = tools.execute("triage_symptom", {"utterance": "My baby has a high fever of 103"})
        self.assertEqual(inv.result["age_group"], "pediatric")
        self.assertEqual(inv.result["esi_level"], 2)
        self.assertEqual(inv.result["disposition"], "PRIORITY_NURSE_REVIEW")

    def test_15_concurrent_call_session_isolation(self) -> None:
        call_a = ConversationRelayAgent()
        call_b = ConversationRelayAgent()
        call_a.handle_event({"type": "setup", "callSid": "CA_A"})
        call_b.handle_event({"type": "setup", "callSid": "CA_B"})

        call_a.handle_event({"type": "prompt", "voicePrompt": "Crushing chest pain!"})
        call_b.handle_event({"type": "prompt", "voicePrompt": "Need a prescription refill please."})

        self.assertEqual(call_a.state.latest_esi_level, 1)
        self.assertEqual(call_a.state.status, "ESCALATED")
        self.assertEqual(call_b.state.latest_esi_level, 4)
        self.assertEqual(call_b.state.status, "ACTIVE")

    def test_16_twiml_templates_xml_well_formed(self) -> None:
        tpl_path = REPO_ROOT / "server" / "twiml_templates.xml"
        self.assertTrue(tpl_path.exists())
        tree = ET.parse(tpl_path)
        root = tree.getroot()
        templates = root.findall("Template")
        self.assertGreaterEqual(len(templates), 3)
        relays = root.findall(".//ConversationRelay")
        self.assertGreaterEqual(len(relays), 2)

    def test_17_raw_json_end_event_closes_session_cleanly(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_raw_json(json.dumps({"type": "setup", "callSid": "CA_END"}))
        out = agent.handle_raw_json(json.dumps({"type": "end"}))
        self.assertEqual(out, [])
        self.assertEqual(agent.state.status, "ENDED")

    def test_18_unsupported_tool_raises_safely(self) -> None:
        tools = ClinicalToolExecutor()
        with self.assertRaises(ValueError):
            tools.execute("delete_patient_database", {})


if __name__ == "__main__":
    unittest.main(verbosity=2)
