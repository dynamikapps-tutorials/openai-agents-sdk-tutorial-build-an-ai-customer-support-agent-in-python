import asyncio
import json
import streamlit as st
from openai import AsyncOpenAI
from agents import Runner, set_default_openai_client
from agents import InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered
from main import triage_agent  # the agents from main.py; its demo only runs under __main__

st.set_page_config(page_title="Support desk", layout="wide")
st.title("Customer support desk")
st.caption("Every message starts at the Triage agent, behind an input guardrail.")

def clean(text):
    return str(text).strip().replace("$", "\\$")

def call_text(raw):
    try:
        args = json.loads(getattr(raw, "arguments", "") or "{}")
    except ValueError:
        args = {}
    return ", ".join(f"{k}={v}" for k, v in args.items())

def rows_for(result):
    rows = [f"Input guardrail: {g.guardrail.get_name()} passed" for g in result.input_guardrail_results]
    for item in result.new_items:
        if item.type == "handoff_output_item":
            rows.append(f"Handoff: {item.source_agent.name} → {item.target_agent.name}")
        elif item.type == "tool_call_item":
            rows.append(f"Tool: {item.raw_item.name}({call_text(item.raw_item)})")
        elif item.type == "tool_call_output_item" and rows:
            rows[-1] += f" → {item.output}"
    rows += [f"Output guardrail: {g.guardrail.get_name()} passed" for g in result.output_guardrail_results]
    return rows

async def run_agents(text, previous_id):
    # a fresh client per turn: asyncio.run closes its loop, and an old client would be tied to it
    set_default_openai_client(AsyncOpenAI(timeout=60, max_retries=2))
    return await Runner.run(triage_agent, text, previous_response_id=previous_id)

def take_turn(text):
    # previous_response_id keeps the conversation on OpenAI side, so the new message
    # stays a plain string, which is what block_sensitive checks
    try:
        result = asyncio.run(run_agents(text, st.session_state.get("last_id")))
    except InputGuardrailTripwireTriggered as e:
        name = e.guardrail_result.guardrail.get_name()
        return {"error": "Blocked by input guardrail", "rows": [f"Input guardrail: {name} tripped"]}
    except OutputGuardrailTripwireTriggered as e:
        name = e.guardrail_result.guardrail.get_name()
        return {"error": "Blocked by output guardrail", "rows": [f"Output guardrail: {name} tripped"]}
    st.session_state.last_id = result.last_response_id
    answer = getattr(result.final_output, "response", result.final_output)
    return {"text": answer, "agent": result.last_agent.name, "rows": rows_for(result)}

def show(turn, latest):
    if "error" in turn:
        st.error(turn["error"], icon="🛡️")
    else:
        st.markdown(clean(turn["text"]))
        st.badge(f"Answered by {turn["agent"]}", icon="🤖", color="blue")
    with st.expander("What happened", expanded=latest):
        st.markdown("\n".join("- " + clean(row) for row in turn["rows"]))

history = st.session_state.setdefault("history", [])
for i, (question, turn) in enumerate(history):
    st.chat_message("user").markdown(clean(question))
    with st.chat_message("assistant"):
        show(turn, latest=i == len(history) - 1)

if question := st.chat_input("Ask the support desk"):
    st.chat_message("user").markdown(clean(question))
    with st.chat_message("assistant"), st.spinner("Agents working..."):
        history.append((question, take_turn(question)))
    st.rerun()
