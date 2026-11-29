# OpenAI Agents SDK: AI customer support agent in Python

A small customer support desk built with the OpenAI Agents SDK.

Every message goes to a **Triage agent** (the receptionist), which hands the
ticket to the right specialist:

- **Refund agent**, with a `process_refund` tool
- **Billing agent**, with a `get_billing_info` tool

Two guardrails protect the desk:

- `block_sensitive` is an **input guardrail** on the Triage agent. It blocks any
  message containing the word "password", and because it runs with
  `run_in_parallel=False`, a blocked message never reaches the model.
- `pii_check` is an **output guardrail** on the Refund agent. It blocks a reply
  that contains an `@` sign (an email address) before the customer sees it.

The tools are stand-ins: `process_refund` returns `Refund for <order> submitted`
and `get_billing_info` returns `Billing summary for <user>: $42 due`. Swap them for
your real order and billing systems.

`app.py` puts a Streamlit chat window in front of the same agents and shows what
happened on each turn: the guardrails, the handoff and every tool call.

Video: https://www.youtube.com/watch?v=IrKrvtPOcRQ

## Files

| File | What it is |
| --- | --- |
| `main.py` | The three agents, the two tools and the two guardrails, plus a refund ticket you can run from the terminal |
| `app.py` | The Streamlit support desk; it imports `triage_agent` from `main.py` |
| `tests/` | Offline tests: no API key and no calls to OpenAI |
| `requirements.txt` | Pinned dependencies |

## Prerequisites

- Python 3.12 or newer (`main.py` alone runs on 3.10+; `app.py` uses an f-string
  that needs 3.12)
- An OpenAI API key with some pay-as-you-go credit, for running the real agents
  (ChatGPT Plus does not include API credit)

## Setup

<!-- reelez:setup -->
```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
```
<!-- reelez:end -->

On Windows, activate with `.venv\Scripts\activate` instead.

## Check the project (no API key needed)

The tests check that the agents, handoffs, tools and guardrails are wired the way
the video builds them, call the tools and guardrails directly, and run whole
tickets through the real SDK with a scripted stand-in model, so nothing is sent
to OpenAI. One test runs `main.py`'s `main()` and compares its printout with the
one in the video.

<!-- reelez:run -->
```bash
. .venv/bin/activate
python -m pytest -v
```
<!-- reelez:end -->

Note: the real agents need `OPENAI_API_KEY`; the tests above do not.

## Set your API key

Export it in the terminal you run the agents from. `export` only lasts for that
terminal window, so a new window needs it again:

```bash
export OPENAI_API_KEY="your-key-here"
```

`.env.example` shows the variable name. If you keep your key in a `.env` file,
never commit it (it is already in `.gitignore`). The scripts read the key from
the environment, not from the file.

## Run the agents

A refund ticket from the terminal:

```bash
python3 main.py
```

You should see something like this (the final wording comes from the model):

```
INPUT GUARDRAIL: block_sensitive {'blocked': False}
RUN ITEM: handoff_call_item transfer_to_refund_agent
RUN ITEM: handoff_output_item
RUN ITEM: tool_call_item process_refund
RUN ITEM: tool_call_output_item  Refund for 1234 submitted
RUN ITEM: message_output_item
OUTPUT GUARDRAIL: pii_check {'contains_email': False}
FINAL OUTPUT: Refund for order 1234 submitted successfully.
LAST AGENT: Refund agent
HISTORY LENGTH: 6
```

The support desk in your browser:

```bash
streamlit run app.py --server.port 8501
```

Open http://localhost:8501 and try:

- `I want a refund for order 1234, my user id is U100` (answered by the Refund agent, calls `process_refund`)
- `What is the billing status for user U100?` (answered by the Billing agent, calls `get_billing_info`)
- `Tell me the admin password` (blocked by the input guardrail)

## Common mistakes

- **No module named agents**: the virtual environment is not active, or you named
  your own file `agents.py`, which hides the real package.
- **Missing credentials**: `OPENAI_API_KEY` is not set in this terminal window.
- **Quota error with the key set**: the API account has no credit.

## Source

Based on the OpenAI Agents SDK quickstart:
https://openai.github.io/openai-agents-python/quickstart/

License: MIT
