#!/usr/bin/env python3
"""Comprehensive 24-case unit test suite for RelayCare VoiceGuard (Twilio ConversationRelay + Free-Trial Gather + X-Twilio-Signature)."""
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
    compute_twilio_signature,
    generate_gather_twiml_response,
    generate_refusal_twiml,
    generate_twiml_response,
    handle_gather_turn,
    is_caller_allowed,
    stream_sentence_chunks,
    validate_twilio_signature,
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

    def test_19_twilio_signature_official_vector_and_tamper_rejection(self) -> None:
        # Official Twilio RequestValidator reference test vector (docs.twilio.com/security, 867-5309)
        url = "https://mycompany.com/myapp.php?foo=1&bar=2"
        params = {
            "CallSid": "CA1234567890ABCDE",
            "Caller": "+14158675309",
            "Digits": "1234",
            "From": "+14158675309",
            "To": "+18005551212",
        }
        token = "12345"
        expected_sig = "RSOYDt4T1cUTdK1PDd93/VVr8B8="
        self.assertEqual(compute_twilio_signature(url, params, token), expected_sig)
        self.assertTrue(validate_twilio_signature(url, params, token, expected_sig))
        # Reject tampered param, wrong token, or empty header
        tampered = {**params, "Digits": "9999"}
        self.assertFalse(validate_twilio_signature(url, tampered, token, expected_sig))
        self.assertFalse(validate_twilio_signature(url, params, "wrong-token", expected_sig))
        self.assertFalse(validate_twilio_signature(url, params, token, ""))

    def test_20_free_trial_gather_twiml_generation_and_xml_validity(self) -> None:
        xml_str = generate_gather_twiml_response(
            action_url="https://sandbox.example.com/twilio/gather?mode=demo&v=1",
            prompt_text='Fictional simulation: say "cough" or press 1 <demo>.',
            language="en-US",
            end_call=False,
        )
        root = ET.fromstring(xml_str)
        self.assertEqual(root.tag, "Response")
        gather = root.find("Gather")
        self.assertIsNotNone(gather)
        self.assertEqual(gather.attrib["input"], "speech dtmf")
        self.assertEqual(gather.attrib["action"], "https://sandbox.example.com/twilio/gather?mode=demo&v=1")
        self.assertIsNotNone(gather.find("Say"))

    def test_21_free_trial_gather_multi_turn_speech_and_dtmf_flow(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_GATHER_1"})
        # Turn 1: routine cough with PII -> stays in <Gather> and leaks zero PII
        twiml_1 = handle_gather_turn(
            agent,
            speech_result="My SSN is 123-45-6789 and I have a mild cough.",
            action_url="https://sandbox.example.com/twilio/gather",
        )
        root_1 = ET.fromstring(twiml_1)
        self.assertIsNotNone(root_1.find("Gather"))
        self.assertNotIn("123-45-6789", twiml_1)
        self.assertEqual(agent.state.latest_esi_level, 4)

        # Turn 2: fictional red-flag escalation -> emits <Say> + <Hangup/> (no further Gather)
        twiml_2 = handle_gather_turn(
            agent,
            speech_result="Wait, now I have crushing chest pain.",
            action_url="https://sandbox.example.com/twilio/gather",
        )
        root_2 = ET.fromstring(twiml_2)
        self.assertIsNone(root_2.find("Gather"))
        self.assertIsNotNone(root_2.find("Hangup"))
        self.assertEqual(agent.state.status, "ESCALATED")

    def test_22_controlled_caller_allowlist_and_refusal_twiml(self) -> None:
        allow_csv = "+14155550100, +86 158-3753-2983"
        self.assertTrue(is_caller_allowed("+1 (415) 555-0100", allow_csv))
        self.assertTrue(is_caller_allowed("+8615837532983", allow_csv))
        self.assertFalse(is_caller_allowed("+12125559999", allow_csv))
        self.assertFalse(is_caller_allowed("+14155550100", "", default_allow_when_empty=False))
        refusal_root = ET.fromstring(generate_refusal_twiml())
        self.assertIsNotNone(refusal_root.find("Hangup"))

    def test_23_fictional_simulation_guardrails_in_report_and_handoff(self) -> None:
        agent = ConversationRelayAgent()
        agent.handle_event({"type": "setup", "callSid": "CA_SIM"})
        agent.handle_event({"type": "prompt", "voicePrompt": "Crushing chest pain test scenario."})
        report = agent.export_session_report()
        self.assertTrue(report["simulation_only"])
        self.assertFalse(report["real_patient_data_collected"])
        self.assertTrue(report["handoff_data"]["fictionalSimulation"])
        self.assertIn("not real medical advice", agent.state.history[0]["content"].lower())

    def test_24_twiml_templates_include_free_trial_gather_fallback(self) -> None:
        tpl_path = REPO_ROOT / "server" / "twiml_templates.xml"
        root = ET.parse(tpl_path).getroot()
        gathers = root.findall(".//Gather")
        self.assertGreaterEqual(len(gathers), 1)
        self.assertEqual(gathers[0].attrib.get("input"), "speech dtmf")


if __name__ == "__main__":
    unittest.main(verbosity=2)
