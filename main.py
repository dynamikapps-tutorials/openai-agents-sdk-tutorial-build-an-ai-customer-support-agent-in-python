from pydantic import BaseModel
from agents import Agent, Runner, handoff, function_tool, input_guardrail, output_guardrail
from agents import GuardrailFunctionOutput, RunContextWrapper, InputGuardrailTripwireTriggered, OutputGuardrailTripwireTriggered
import asyncio

class MessageOutput(BaseModel):
    response: str

@function_tool
def process_refund(order_id: str) -> str:
    """Process a refund for the given order id and return a status."""
    return f"Refund for {order_id} submitted"

@function_tool
def get_billing_info(user_id: str) -> str:
    """Return a mock billing summary for a user id."""
    return f"Billing summary for {user_id}: $42 due"

@input_guardrail(run_in_parallel=False)
async def block_sensitive(ctx: RunContextWrapper[None], agent: Agent, input: str | list):
    # simple check: block if "password" appears in the input
    trip = isinstance(input, str) and "password" in input.lower()
    return GuardrailFunctionOutput(output_info={"blocked": trip}, tripwire_triggered=trip)

@output_guardrail
async def pii_check(ctx: RunContextWrapper, agent: Agent, output: MessageOutput) -> GuardrailFunctionOutput:
    """Trip if the final response contains an @ sign (an email address)."""
    trip = "@" in output.response
    return GuardrailFunctionOutput(output_info={"contains_email": trip}, tripwire_triggered=trip)

billing_agent = Agent(name="Billing agent", instructions="Answer billing queries.", tools=[get_billing_info], model="gpt-5.6-luna")
refund_agent = Agent(
    name="Refund agent",
    instructions="Call process_refund with the order id, then confirm the result. Never include email addresses.",
    tools=[process_refund],
    output_type=MessageOutput,
    output_guardrails=[pii_check],
    model="gpt-5.6-luna",
)
triage_agent = Agent(
    name="Triage agent",
    instructions="Route refund requests to the Refund agent and billing questions to the Billing agent.",
    handoffs=[billing_agent, handoff(refund_agent)],
    input_guardrails=[block_sensitive],
    model="gpt-5.6-luna",
)

async def main():
    prompt = "I want a refund for order 1234, my user id is U100"
    try:
        result = await Runner.run(triage_agent, prompt)
    except InputGuardrailTripwireTriggered:
        print("INPUT GUARDRAIL TRIPPED: blocked unsafe input.")
        return
    except OutputGuardrailTripwireTriggered:
        print("OUTPUT GUARDRAIL TRIPPED: blocked unsafe output.")
        return
    for check in result.input_guardrail_results:
        print("INPUT GUARDRAIL:", check.guardrail.get_name(), check.output.output_info)
    for item in result.new_items:
        name = getattr(item.raw_item, "name", "")
        print("RUN ITEM:", item.type, name, getattr(item, "output", ""))
    for check in result.output_guardrail_results:
        print("OUTPUT GUARDRAIL:", check.guardrail.get_name(), check.output.output_info)
    print("FINAL OUTPUT:", getattr(result.final_output, "response", result.final_output))
    print("LAST AGENT:", result.last_agent.name)
    print("HISTORY LENGTH:", len(result.to_input_list()))

if __name__ == "__main__":
    asyncio.run(main())
