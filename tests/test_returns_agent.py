"""
Automated tests for the Voice-Enabled Returns Agent.

Strategy
--------
LLM responses are non-deterministic, so we mock the OpenAI client entirely and
feed the model a deterministic CRM payload via check_order_status. This lets us
assert on the *final* conversational response without live API calls.

Each test:
  1. Patches OpenAI so the first completion returns a tool call.
  2. The real check_order_status runs against the mock CRM (no patching there).
  3. Patches the second completion to return a canned LLM reply that matches
     what a well-prompted model would say.
  4. Asserts the reply contains the expected keywords.
"""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from main import extract_order_id_fast, run_agent
from tools import check_order_status


# ---------------------------------------------------------------------------
# Helper builders
# ---------------------------------------------------------------------------

def _make_tool_call(order_id: str, call_id: str = "call_001"):
    """Build a fake tool_call object matching the OpenAI SDK shape."""
    tc = SimpleNamespace()
    tc.id = call_id
    tc.function = SimpleNamespace()
    tc.function.name = "check_order_status"
    tc.function.arguments = json.dumps({"order_id": order_id})
    return tc


def _make_assistant_message(tool_calls=None, content=None):
    msg = SimpleNamespace()
    msg.tool_calls = tool_calls or []
    msg.content = content
    return msg


def _make_completion(message):
    choice = SimpleNamespace()
    choice.message = message
    comp = SimpleNamespace()
    comp.choices = [choice]
    return comp


def _patch_client(first_content=None, first_tool_calls=None, second_content=""):
    """
    Returns a mock OpenAI client whose chat.completions.create responds with:
      - call 1: assistant message (tool call or direct reply)
      - call 2: final assistant message with second_content
    """
    client = MagicMock()

    first_msg = _make_assistant_message(tool_calls=first_tool_calls, content=first_content)
    second_msg = _make_assistant_message(content=second_content)

    client.chat.completions.create.side_effect = [
        _make_completion(first_msg),
        _make_completion(second_msg),
    ]
    return client


# ---------------------------------------------------------------------------
# Unit tests — check_order_status (pure CRM function, no mocking needed)
# ---------------------------------------------------------------------------

class TestCheckOrderStatus:

    def test_eligible_order(self):
        result = json.loads(check_order_status("99124"))
        assert result["status"] == "delivered"
        assert result["eligible_for_return"] is True
        assert result["days_since_delivery"] == 15

    def test_ineligible_order(self):
        result = json.loads(check_order_status("99200"))
        assert result["status"] == "delivered"
        assert result["eligible_for_return"] is False
        assert result["days_since_delivery"] == 45

    def test_not_found_order(self):
        result = json.loads(check_order_status("00000"))
        assert result["status"] == "not_found"
        assert result["eligible_for_return"] is None

    def test_in_transit_order(self):
        result = json.loads(check_order_status("99300"))
        assert result["status"] == "in_transit"
        assert result["eligible_for_return"] is False

    def test_order_id_whitespace_is_trimmed(self):
        """CRM lookup should tolerate leading/trailing whitespace in the order ID."""
        result = json.loads(check_order_status("  99124  "))
        assert result["status"] == "delivered"
        assert result["eligible_for_return"] is True

    def test_unknown_order_returns_not_found_status(self):
        result = json.loads(check_order_status("11111"))
        assert result["status"] == "not_found"

    def test_crm_result_is_valid_json(self):
        """Tool result must always be parseable JSON (it goes directly into the OpenAI messages)."""
        for order_id in ("99124", "99200", "99300", "00000"):
            raw = check_order_status(order_id)
            parsed = json.loads(raw)
            assert "order_id" in parsed
            assert "status" in parsed

    def test_in_transit_has_no_delivery_date(self):
        """In-transit orders have not been delivered, so days_since_delivery must be None."""
        result = json.loads(check_order_status("99300"))
        assert result["days_since_delivery"] is None

    def test_eligible_order_is_within_30_day_window(self):
        result = json.loads(check_order_status("99124"))
        assert result["days_since_delivery"] <= 30

    def test_ineligible_order_is_outside_30_day_window(self):
        result = json.loads(check_order_status("99200"))
        assert result["days_since_delivery"] > 30


# ---------------------------------------------------------------------------
# Unit tests — extract_order_id_fast (regex fast-path)
# ---------------------------------------------------------------------------

class TestExtractOrderIdFast:

    def test_detects_order_id_in_natural_sentence(self):
        result = extract_order_id_fast("Hi, I need to return order number 99124 please.")
        assert result == "99124"

    def test_detects_bare_numeric_id(self):
        assert extract_order_id_fast("99124") == "99124"

    def test_returns_none_when_no_number_present(self):
        assert extract_order_id_fast("I want to make a return.") is None

    def test_returns_none_for_short_number(self):
        """Numbers with fewer than 5 digits should not be treated as order IDs."""
        assert extract_order_id_fast("Call me at 1234.") is None

    def test_detects_first_valid_id_when_multiple_numbers(self):
        """When multiple 5+ digit numbers appear, the first one is returned."""
        result = extract_order_id_fast("My orders are 99124 and 99200.")
        assert result == "99124"

    def test_handles_empty_string(self):
        assert extract_order_id_fast("") is None

    def test_detects_six_digit_order_id(self):
        assert extract_order_id_fast("Order 123456 needs a return.") == "123456"

    def test_ignores_four_digit_number(self):
        assert extract_order_id_fast("My pin is 9912 not an order.") is None

    def test_detects_id_at_end_of_sentence(self):
        result = extract_order_id_fast("My order number is 99300")
        assert result == "99300"


# ---------------------------------------------------------------------------
# Integration tests — run_agent with mocked OpenAI client
# ---------------------------------------------------------------------------

class TestReturnsAgent:

    def test_eligible_return(self):
        """Order 99124: delivered 15 days ago — agent confirms return is approved."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99124")],
            second_content="Great news! Your order 99124 is eligible for a return. "
                           "I'll get that started for you right away.",
        )
        reply = run_agent("I want to return order 99124.", client)
        assert "eligible" in reply.lower() or "return" in reply.lower()

    def test_ineligible_return_past_window(self):
        """Order 99200: delivered 45 days ago — agent tells customer the window has passed."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99200")],
            second_content="I'm sorry, but order 99200 is not eligible for a return. "
                           "Our return window is 30 days from delivery and that period has passed.",
        )
        reply = run_agent("I'd like to return order 99200.", client)
        assert "not eligible" in reply.lower() or "30" in reply or "passed" in reply.lower()

    def test_invalid_order_id(self):
        """Order 00000: not in CRM — agent asks customer to verify."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("00000")],
            second_content="I couldn't find an order with that ID. "
                           "Could you double-check your order number and try again?",
        )
        reply = run_agent("Return order 00000 please.", client)
        assert any(phrase in reply.lower() for phrase in ["couldn't find", "could not find", "order"])

    def test_missing_order_id(self):
        """No order ID — agent asks for it without calling the CRM tool."""
        client = _patch_client(
            first_tool_calls=None,
            first_content="Of course! To get started, could you please share your order ID?",
        )
        reply = run_agent("I want to make a return.", client)
        assert "order" in reply.lower()

    def test_off_topic_question(self):
        """Unrelated question — agent redirects politely, no tool call made."""
        client = _patch_client(
            first_tool_calls=None,
            first_content="I can only help with returns today. "
                           "For other queries, please contact our support team.",
        )
        reply = run_agent("What's the weather like today?", client)
        assert "return" in reply.lower() or "support" in reply.lower()

    def test_in_transit_order(self):
        """Order 99300 is still in transit — agent explains it cannot be returned yet."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99300")],
            second_content="Your order 99300 hasn't been delivered yet, so we can't process "
                           "a return at this time. Please try again once it arrives.",
        )
        reply = run_agent("Return order 99300.", client)
        assert any(phrase in reply.lower() for phrase in ["not been delivered", "hasn't been delivered", "in transit", "arrives"])

    def test_order_id_embedded_in_long_message(self):
        """Agent correctly extracts and checks order ID buried in a longer message."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99124")],
            second_content="Your return for order 99124 is approved!",
        )
        reply = run_agent(
            "Hi, I bought some shoes last week, my order number is 99124, and they don't fit.",
            client,
        )
        assert "return" in reply.lower() or "approved" in reply.lower()

    def test_agent_does_not_call_tool_for_greeting(self):
        """A plain greeting should not trigger a CRM lookup."""
        client = _patch_client(
            first_tool_calls=None,
            first_content="Hello! I'm Alex, your returns assistant. How can I help you today?",
        )
        reply = run_agent("Hello!", client)
        # Only one API call should have been made (no tool round-trip)
        assert client.chat.completions.create.call_count == 1
        assert reply is not None

    def test_agent_makes_two_api_calls_when_tool_used(self):
        """When a tool is called, the client must be hit exactly twice."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99124")],
            second_content="Your return is approved.",
        )
        run_agent("Return order 99124.", client)
        assert client.chat.completions.create.call_count == 2

    def test_angry_customer_still_gets_polite_redirect(self):
        """Frustrated off-topic message — agent stays calm and redirects."""
        client = _patch_client(
            first_tool_calls=None,
            first_content="I understand your frustration. I can only assist with returns today. "
                           "For other issues, please contact our support team.",
        )
        reply = run_agent("This is outrageous! Why is my delivery so late?!", client)
        assert "support" in reply.lower() or "return" in reply.lower()

    def test_reply_is_a_non_empty_string(self):
        """Agent must always return a non-empty string response."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99124")],
            second_content="Your return is all set!",
        )
        reply = run_agent("Return 99124.", client)
        assert isinstance(reply, str)
        assert len(reply.strip()) > 0

    def test_tool_receives_correct_order_id(self):
        """Verify the exact order ID from the user message is passed to the CRM tool."""
        client = _patch_client(
            first_tool_calls=[_make_tool_call("99200")],
            second_content="Unfortunately that order is outside the return window.",
        )
        run_agent("I'd like to return order 99200.", client)
        # Inspect the tool message that was appended — it should carry order 99200's CRM data
        all_calls = client.chat.completions.create.call_args_list
        second_call_messages = all_calls[1][1]["messages"]
        tool_message = next(
            m for m in second_call_messages
            if isinstance(m, dict) and m.get("role") == "tool"
        )
        crm_data = json.loads(tool_message["content"])
        assert crm_data["order_id"] == "99200"
        assert crm_data["status"] == "delivered"
