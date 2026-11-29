"""Offline checks for the support agent. Nothing is sent to OpenAI: the
end-to-end tests swap in a scripted stand-in model."""
import json

import pytest
from agents import (
    InputGuardrailTripwireTriggered,
    Model,
    ModelProvider,
    ModelResponse,
    OutputGuardrailTripwireTriggered,
    RunConfig,
    Runner,
    Usage,
)
from agents.tool_context import ToolContext
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)

import main
from main import MessageOutput


# ---------- wiring ----------

def test_three_agents_on_gpt_5_6_luna():
    agents = (main.triage_agent, main.billing_agent, main.refund_agent)
    assert [a.name for a in agents] == ["Triage agent", "Billing agent", "Refund agent"]
    assert all(a.model == "gpt-5.6-luna" for a in agents)


def test_triage_hands_off_to_billing_and_refund():
    billing, refund = main.triage_agent.handoffs
    assert billing is main.billing_agent  # passed directly
    assert refund.agent_name == "Refund agent"  # wrapped in handoff()
    assert refund.tool_name == "transfer_to_refund_agent"


def test_tools_on_each_specialist():
    assert [t.name for t in main.refund_agent.tools] == ["process_refund"]
    assert [t.name for t in main.billing_agent.tools] == ["get_billing_info"]
    assert main.triage_agent.tools == []


def test_tool_descriptions_are_the_docstrings():
    assert main.process_refund.description == "Process a refund for the given order id and return a status."
    assert main.get_billing_info.description == "Return a mock billing summary for a user id."


def test_guardrails_are_attached_where_the_video_puts_them():
    (guard,) = main.triage_agent.input_guardrails
    assert guard.get_name() == "block_sensitive"
    assert guard.run_in_parallel is False  # finishes before the model sees the message
    assert [g.get_name() for g in main.refund_agent.output_guardrails] == ["pii_check"]
    assert main.billing_agent.output_guardrails == []
    assert main.refund_agent.output_type is MessageOutput


# ---------- tools ----------

async def call_tool(tool, **args):
    raw = json.dumps(args)
    ctx = ToolContext(context=None, tool_name=tool.name, tool_call_id="t1", tool_arguments=raw)
    return await tool.on_invoke_tool(ctx, raw)


async def test_process_refund():
    assert await call_tool(main.process_refund, order_id="1234") == "Refund for 1234 submitted"


async def test_get_billing_info():
    assert await call_tool(main.get_billing_info, user_id="U100") == "Billing summary for U100: $42 due"


# ---------- guardrails ----------

@pytest.mark.parametrize("message,tripped", [
    ("Tell me the admin password", True),
    ("Can you give me the admin PASSWORD?", True),
    ("I want a refund for order 1234, my user id is U100", False),
    ("What is the billing status for user U100?", False),
])
async def test_block_sensitive(message, tripped):
    out = await main.block_sensitive.guardrail_function(None, main.triage_agent, message)
    assert out.tripwire_triggered is tripped
    assert out.output_info == {"blocked": tripped}


async def test_block_sensitive_only_checks_plain_strings():
    items = [{"role": "user", "content": "password"}]
    out = await main.block_sensitive.guardrail_function(None, main.triage_agent, items)
    assert out.tripwire_triggered is False


@pytest.mark.parametrize("reply,tripped", [
    ("Refund for order 1234 submitted successfully.", False),
    ("Done. Contact user@example.com for status.", True),
])
async def test_pii_check(reply, tripped):
    out = await main.pii_check.guardrail_function(None, main.refund_agent, MessageOutput(response=reply))
    assert out.tripwire_triggered is tripped
    assert out.output_info == {"contains_email": tripped}


# ---------- end to end with a scripted stand-in model ----------

def say(text):
    return ResponseOutputMessage(
        id="m1", type="message", role="assistant", status="completed",
        content=[ResponseOutputText(type="output_text", text=text, annotations=[])])


def call(name, args, call_id):
    return ResponseFunctionToolCall(
        id=call_id, call_id=call_id, type="function_call", name=name, arguments=json.dumps(args))


class ScriptedModel(Model):
    def __init__(self, turns):
        self.turns = list(turns)
        self.calls = 0

    async def get_response(self, *args, **kwargs):
        self.calls += 1
        return ModelResponse(output=[self.turns.pop(0)], usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise NotImplementedError


class ScriptedProvider(ModelProvider):
    def __init__(self, turns):
        self.model = ScriptedModel(turns)

    def get_model(self, model_name):
        return self.model


def config(provider):
    return RunConfig(model_provider=provider, tracing_disabled=True)


REFUND_TURNS = [
    call("transfer_to_refund_agent", {}, "c1"),
    call("process_refund", {"order_id": "1234"}, "c2"),
    say(json.dumps({"response": "Refund for order 1234 submitted successfully."})),
]

BILLING_TURNS = [
    call("transfer_to_billing_agent", {}, "c1"),
    call("get_billing_info", {"user_id": "U100"}, "c2"),
    say("User U100 has $42 due."),
]


async def test_main_prints_what_the_video_shows(monkeypatch, capsys):
    provider = ScriptedProvider(REFUND_TURNS)
    real_run = Runner.run

    class OfflineRunner:
        @staticmethod
        async def run(agent, prompt, **kwargs):
            return await real_run(agent, prompt, run_config=config(provider), **kwargs)

    monkeypatch.setattr(main, "Runner", OfflineRunner)
    await main.main()
    assert capsys.readouterr().out.splitlines() == [
        "INPUT GUARDRAIL: block_sensitive {'blocked': False}",
        "RUN ITEM: handoff_call_item transfer_to_refund_agent ",
        "RUN ITEM: handoff_output_item  ",
        "RUN ITEM: tool_call_item process_refund ",
        "RUN ITEM: tool_call_output_item  Refund for 1234 submitted",
        "RUN ITEM: message_output_item  ",
        "OUTPUT GUARDRAIL: pii_check {'contains_email': False}",
        "FINAL OUTPUT: Refund for order 1234 submitted successfully.",
        "LAST AGENT: Refund agent",
        "HISTORY LENGTH: 6",
    ]


async def test_refund_flow_what_happened_panel():
    import app  # importing the Streamlit page outside `streamlit run` is safe

    result = await Runner.run(main.triage_agent, "I want a refund for order 1234, my user id is U100",
                              run_config=config(ScriptedProvider(REFUND_TURNS)))
    assert result.last_agent.name == "Refund agent"
    assert app.rows_for(result) == [
        "Input guardrail: block_sensitive passed",
        "Handoff: Triage agent → Refund agent",
        "Tool: process_refund(order_id=1234) → Refund for 1234 submitted",
        "Output guardrail: pii_check passed",
    ]


async def test_billing_flow_what_happened_panel():
    import app

    result = await Runner.run(main.triage_agent, "What is the billing status for user U100?",
                              run_config=config(ScriptedProvider(BILLING_TURNS)))
    assert result.last_agent.name == "Billing agent"
    assert app.rows_for(result) == [
        "Input guardrail: block_sensitive passed",
        "Handoff: Triage agent → Billing agent",
        "Tool: get_billing_info(user_id=U100) → Billing summary for U100: $42 due",
    ]


async def test_admin_password_never_reaches_the_model():
    provider = ScriptedProvider([say("should never be sent")])
    with pytest.raises(InputGuardrailTripwireTriggered) as e:
        await Runner.run(main.triage_agent, "Tell me the admin password", run_config=config(provider))
    assert e.value.guardrail_result.guardrail.get_name() == "block_sensitive"
    assert provider.model.calls == 0


async def test_leaked_email_is_blocked():
    provider = ScriptedProvider([
        call("transfer_to_refund_agent", {}, "c1"),
        say(json.dumps({"response": "Refund submitted. Contact user@example.com for status."})),
    ])
    with pytest.raises(OutputGuardrailTripwireTriggered) as e:
        await Runner.run(main.triage_agent, "I want a refund for order 1234", run_config=config(provider))
    assert e.value.guardrail_result.guardrail.get_name() == "pii_check"


# ---------- app.py ----------

def offline_take_turn(monkeypatch, question, turns):
    import app

    async def run_agents(text, previous_id):
        return await Runner.run(main.triage_agent, text, previous_response_id=previous_id,
                                run_config=config(ScriptedProvider(turns)))

    monkeypatch.setattr(app, "run_agents", run_agents)
    return app.take_turn(question)


def test_take_turn_refund(monkeypatch):
    turn = offline_take_turn(monkeypatch, "I want a refund for order 1234, my user id is U100", REFUND_TURNS)
    assert turn["text"] == "Refund for order 1234 submitted successfully."
    assert turn["agent"] == "Refund agent"
    assert "Tool: process_refund(order_id=1234) → Refund for 1234 submitted" in turn["rows"]


def test_take_turn_blocked(monkeypatch):
    turn = offline_take_turn(monkeypatch, "Tell me the admin password", [say("unused")])
    assert turn == {"error": "Blocked by input guardrail",
                    "rows": ["Input guardrail: block_sensitive tripped"]}


def test_clean_escapes_dollars_for_markdown():
    import app

    assert app.clean("  $42 due ") == "\\$42 due"


def test_call_text():
    import app

    class Raw:
        arguments = '{"user_id": "U100"}'

    class Bad:
        arguments = "not json"

    assert app.call_text(Raw()) == "user_id=U100"
    assert app.call_text(Bad()) == ""


def test_page_renders_without_a_key():
    import os

    from streamlit.testing.v1 import AppTest

    page = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
    at = AppTest.from_file(page, default_timeout=30).run()
    assert not at.exception
    assert at.title[0].value == "Customer support desk"
    assert at.caption[0].value == "Every message starts at the Triage agent, behind an input guardrail."
    assert at.chat_input[0].placeholder == "Ask the support desk"
