import json
import os
import re

from dotenv import load_dotenv
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel

from prompts import SYSTEM_PROMPT
from tools import CHECK_ORDER_STATUS_SCHEMA, check_order_status

load_dotenv(override=True)

console = Console()

MODEL = "gpt-3.5-turbo"


def extract_order_id_fast(text: str) -> str | None:
    """
    Fast regex pre-check for obvious numeric order IDs.
    Reduces LLM round-trips for straightforward inputs.
    """
    match = re.search(r"\b\d{5,}\b", text)
    return match.group(0) if match else None


def run_agent(user_message: str, client: OpenAI) -> str:
    """
    Run one full turn of the returns agent.

    Flow:
      1. Send user message + system prompt to the model.
      2. If the model calls check_order_status, execute the mock CRM tool.
      3. Send the tool result back to get the final conversational response.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]

    # --- First LLM call ---
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=[CHECK_ORDER_STATUS_SCHEMA],
        tool_choice="auto",
    )

    assistant_message = response.choices[0].message

    # No tool call — model replied directly (e.g. off-topic or missing order ID)
    if not assistant_message.tool_calls:
        return assistant_message.content

    # --- Execute tool calls ---
    messages.append(assistant_message)  # keep the assistant turn with tool_calls

    for tool_call in assistant_message.tool_calls:
        args = json.loads(tool_call.function.arguments)
        order_id = args["order_id"]

        console.print(f"[dim]› Tool call: check_order_status(order_id={order_id!r})[/dim]")

        crm_result = check_order_status(order_id)

        console.print(f"[dim]› CRM result: {crm_result}[/dim]")

        messages.append(
            {
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": crm_result,
            }
        )

    # --- Second LLM call — final response ---
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
    )

    return final_response.choices[0].message.content


def main() -> None:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

    # Demo input — exact example from the assignment brief
    demo_input = "Hi, I need to return the shoes I bought, my order number is 91234."

    console.print(Panel(demo_input, title="[bold cyan]Customer[/bold cyan]", border_style="cyan"))

    # Fast path: log if regex picks up the order ID before the LLM call
    fast_id = extract_order_id_fast(demo_input)
    if fast_id:
        console.print(f"[dim]› Fast-path regex detected order ID: {fast_id}[/dim]")

    reply = run_agent(demo_input, client)

    console.print(Panel(reply, title="[bold green]Alex (Returns Agent)[/bold green]", border_style="green"))


if __name__ == "__main__":
    main()
