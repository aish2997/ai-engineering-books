"""Helpline's redesigned tool set: one tool per thing the agent needs to do.

Each tool has a Pydantic model for its arguments. The model gives the JSON
Schema the agent sees and validates what the agent sends; a failed validation
becomes an error message written for the agent to act on.
"""

from __future__ import annotations

from typing import Annotated, Any, Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentkit import Tool, ToolError
from worlds.helpline import REFUND_LIMIT, RESTOCKING_FEE, RETURN_WINDOW_DAYS, HelplineWorld

# --- argument models ---------------------------------------------------------

OrderId = Annotated[str, Field(
    pattern=r"^A-\d{4}$",
    description="Order id exactly as printed on the customer's confirmation, for example A-1003.",
)]


class Args(BaseModel):
    """Base for tool arguments: unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(extra="forbid")


class FindOrdersArgs(Args):
    customer_email: str = Field(description="The customer's email address, for example maya@example.com.")
    status: Literal["any", "processing", "shipped", "delivered", "cancelled"] = Field(
        default="any", description="Only return orders with this status.")


class GetOrderArgs(Args):
    order_id: OrderId


class GetPolicyArgs(Args):
    topic: Literal["returns", "refunds", "shipping", "warranty", "orders"]


class RefundItemArgs(Args):
    order_id: OrderId
    sku: str = Field(description="SKU of the item to refund, copied from get_order, for example SPK-12.")
    reason: Literal["changed_mind", "defective", "wrong_item", "arrived_late", "other"]


class CancelOrderArgs(Args):
    order_id: OrderId


class ChangeAddressArgs(Args):
    order_id: OrderId
    address: str = Field(min_length=10, description="Full new delivery address on one line: street, city, state or province.")


class EscalateArgs(Args):
    order_id: OrderId
    reason: str = Field(min_length=10, description="One or two sentences a human agent can act on without reading the chat.")


# --- validation errors the agent can act on ------------------------------------


def explain(exc: ValidationError, model: type[BaseModel]) -> str:
    """Turn a Pydantic error into one line per bad argument, with what was expected."""
    lines = []
    for err in exc.errors():
        name = str(err["loc"][0]) if err["loc"] else "arguments"
        field = model.model_fields.get(name)
        if err["type"] == "extra_forbidden":
            lines.append(f"{name}: not an argument of this tool; the arguments are {', '.join(model.model_fields)}")
        elif err["type"] == "literal_error":
            lines.append(f"{name}: got {err['input']!r}; must be one of {err['ctx']['expected']}")
        elif field is not None and field.description:
            lines.append(f"{name}: got {err['input']!r}. Expected: {field.description}")
        else:
            lines.append(f"{name}: got {err['input']!r}; {err['msg'].lower()}")
    return "invalid arguments, nothing was done. " + " | ".join(lines)


def pydantic_tool(name: str, description: str, args_model: type[BaseModel], fn: Callable[[Any], Any]) -> Tool:
    """A `Tool` whose schema and validation both come from one Pydantic model."""

    def run(**raw: Any) -> Any:
        # Under strict mode an omitted optional argument arrives as null; treat it as "not given".
        raw = {key: value for key, value in raw.items() if value is not None}
        try:
            args = args_model(**raw)
        except ValidationError as exc:
            raise ToolError(explain(exc, args_model)) from None
        return fn(args)

    return Tool(name, description, args_model.model_json_schema(), run)


# --- the tools -----------------------------------------------------------------


class HelplineTools:
    """The redesigned tools, bound to one `HelplineWorld`."""

    def __init__(self, world: HelplineWorld) -> None:
        self.world = world
        self._refunded: dict[tuple[str, str], dict[str, Any]] = {}  # (order id, sku) -> refund already paid

    # read tools

    def find_orders(self, a: FindOrdersArgs) -> dict[str, Any]:
        orders = self.world.list_orders(a.customer_email)
        if a.status != "any":
            orders = [o for o in orders if o["status"] == a.status]
        if not orders:
            return {"orders": [], "note": f"no orders found for {a.customer_email}; check the spelling of the email with the customer"}
        return {"orders": [{"order_id": o["id"], "status": o["status"], "total": o["total"], "items": o["items"]} for o in orders]}

    def get_order(self, a: GetOrderArgs) -> dict[str, Any]:
        o = self.world.lookup_order(a.order_id)
        days = o["days_since_delivery"]
        returnable = o["status"] == "delivered" and days is not None and days <= RETURN_WINDOW_DAYS
        return {
            "order_id": o["id"], "status": o["status"], "delivered_on": o["delivered_on"],
            "days_since_delivery": days, "return_window_open": returnable,
            "items": [{"sku": i["sku"], "name": i["name"], "price": i["price"], "opened": i["opened"],
                       "refund_if_returned": self._refund_amount(i) if returnable else None} for i in o["items"]],
            "total": o["total"], "address": o["address"],
        }

    def get_policy(self, a: GetPolicyArgs) -> str:
        return self.world.get_policy(a.topic)

    # write tools

    def refund_item(self, a: RefundItemArgs) -> dict[str, Any]:
        o = self.world.lookup_order(a.order_id)
        item = next((i for i in o["items"] if i["sku"] == a.sku), None)
        if item is None:
            listing = ", ".join(f"{i['sku']} ({i['name']})" for i in o["items"])
            raise ToolError(f"order {a.order_id} has no item with sku {a.sku!r}. Its items are: {listing}. Nothing was refunded.")
        if (a.order_id, a.sku) in self._refunded:
            return {**self._refunded[(a.order_id, a.sku)], "already_refunded": True}
        if o["status"] != "delivered":
            hint = "Use cancel_order instead." if o["status"] == "processing" else "Tell the customer a return is possible once it arrives."
            raise ToolError(f"order {a.order_id} is {o['status']}, and only delivered items can be refunded. {hint} Nothing was refunded.")
        if o["days_since_delivery"] > RETURN_WINDOW_DAYS:
            raise ToolError(
                f"order {a.order_id} was delivered {o['days_since_delivery']} days ago, outside the {RETURN_WINDOW_DAYS}-day return window. "
                "Nothing was refunded. If the item is defective this is a warranty case: call escalate_to_human.")
        amount = self._refund_amount(item)
        if amount > REFUND_LIMIT:
            raise ToolError(
                f"a refund of ${amount:.2f} is over the ${REFUND_LIMIT:.0f} limit and needs a human's approval. "
                "Nothing was refunded. Call escalate_to_human with this order id and the reason.")
        paid = self.world.issue_refund(a.order_id, amount, a.reason)
        result = {"refund_id": paid["refund_id"], "order_id": a.order_id, "sku": a.sku, "amount": amount,
                  "restocking_fee": round(item["price"] - amount, 2), "arrives_in_business_days": paid["arrives_in_business_days"]}
        self._refunded[(a.order_id, a.sku)] = result
        return result

    def cancel_order(self, a: CancelOrderArgs) -> dict[str, Any]:
        o = self.world.lookup_order(a.order_id)
        if o["status"] == "cancelled":
            return {"order_id": a.order_id, "status": "cancelled", "already_cancelled": True}
        if o["status"] != "processing":
            raise ToolError(
                f"order {a.order_id} is {o['status']} and can no longer be cancelled. Nothing was changed. "
                "The customer can return it after delivery; use refund_item then.")
        return self.world.cancel_order(a.order_id)

    def change_address(self, a: ChangeAddressArgs) -> dict[str, Any]:
        return self.world.update_address(a.order_id, a.address)

    def escalate_to_human(self, a: EscalateArgs) -> dict[str, Any]:
        return self.world.escalate_to_human(a.order_id, a.reason)

    @staticmethod
    def _refund_amount(item: dict[str, Any]) -> float:
        fee = RESTOCKING_FEE if item["opened"] else 0.0
        return round(item["price"] * (1 - fee), 2)

    def tools(self) -> list[Tool]:
        return [
            pydantic_tool("find_orders", FIND_ORDERS, FindOrdersArgs, self.find_orders),
            pydantic_tool("get_order", GET_ORDER, GetOrderArgs, self.get_order),
            pydantic_tool("get_policy", GET_POLICY, GetPolicyArgs, self.get_policy),
            pydantic_tool("refund_item", REFUND_ITEM, RefundItemArgs, self.refund_item),
            pydantic_tool("cancel_order", CANCEL_ORDER, CancelOrderArgs, self.cancel_order),
            pydantic_tool("change_address", CHANGE_ADDRESS, ChangeAddressArgs, self.change_address),
            pydantic_tool("escalate_to_human", ESCALATE, EscalateArgs, self.escalate_to_human),
        ]


# --- descriptions: what the tool does, when to use it, what comes back ------------

FIND_ORDERS = (
    "Read-only. List a customer's orders by email address: order id, status, total and item names. "
    "Use this when the customer has not given an order id. To see prices, delivery date or whether "
    "an item can be returned, call get_order with one of the ids."
)
GET_ORDER = (
    "Read-only. Get one order by its id: status, delivery date, days since delivery, address, and each "
    "item's sku, price and whether it was opened. `return_window_open` says whether a return is still "
    "allowed, and `refund_if_returned` is the exact amount refund_item would pay for that item, with "
    "the restocking fee already deducted. Call this before any refund, cancellation or address change."
)
GET_POLICY = (
    "Read-only. Get the shop's policy text on one topic. Use it to answer a policy question in the "
    "shop's own words; you do not need it to work out a refund amount."
)
REFUND_ITEM = (
    "WRITES: pays money back to the customer for one item of a delivered order. Cannot be undone. "
    "The tool works out the amount itself (item price, minus the 15% restocking fee if opened) and "
    "returns it; never state an amount before this tool has returned one. It refuses, and tells you "
    "what to do next, when the order is outside the 30-day window or the amount is over $200. "
    "Safe to repeat: a second call for the same item returns the first refund and pays nothing more."
)
CANCEL_ORDER = (
    "WRITES: cancels a whole order. Only possible while the order's status is 'processing'. "
    "Safe to repeat. Only cancel when the customer has asked for it."
)
CHANGE_ADDRESS = (
    "WRITES: replaces the delivery address of an order. Only possible while the order's status is "
    "'processing'. Repeat the new address back to the customer in your answer."
)
ESCALATE = (
    "WRITES: opens a ticket for a human support agent and returns its number. Use it for refunds over "
    "$200, warranty claims and anything the other tools refuse. Tell the customer the ticket number."
)
