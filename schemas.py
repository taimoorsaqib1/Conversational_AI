from pydantic import BaseModel


class OrderStatus(BaseModel):
    order_id: str
    status: str
    days_since_delivery: int | None = None
    eligible_for_return: bool | None = None
