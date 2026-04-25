import json
from schemas import OrderStatus

# Mock CRM database
_MOCK_CRM: dict[str, dict] = {
    "99124": {
        "status": "delivered",
        "days_since_delivery": 15,
        "eligible_for_return": True,
    },
    "99200": {
        "status": "delivered",
        "days_since_delivery": 45,
        "eligible_for_return": False,
    },
    "99300": {
        "status": "in_transit",
        "days_since_delivery": None,
        "eligible_for_return": False,
    },
}

# Tool schema for OpenAI function calling
CHECK_ORDER_STATUS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_order_status",
        "description": (
            "Look up an order in the CRM to get its delivery status, "
            "how many days since delivery, and whether it is eligible for a return."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "order_id": {
                    "type": "string",
                    "description": "The customer's order ID (numeric string, e.g. '99124').",
                }
            },
            "required": ["order_id"],
        },
    },
}


def check_order_status(order_id: str) -> str:
    """Mock CRM lookup. Returns a JSON string so it can be sent directly as a tool result."""
    data = _MOCK_CRM.get(order_id.strip())

    if data is None:
        result = OrderStatus(order_id=order_id, status="not_found")
    else:
        result = OrderStatus(order_id=order_id, **data)

    return json.dumps(result.model_dump())
