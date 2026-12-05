"""Triage router with human-in-the-loop approval for a sensitive action.

A router classifies each ticket and dispatches it to one specialist. The
billing agent can issue refunds, but `issue_refund` is marked
``requires_approval=True``: every call is put to a reviewer callback (a human in
production; an auto-policy here) before it executes.

    python examples/support_router.py
"""

import asyncio

from _common import args, finish, llm, tracer

from agent_orchestra import Agent, ApprovalPolicy, Router, tool
from agent_orchestra.llm import call


@tool(requires_approval=True)
def issue_refund(invoice_id: str, amount: float, reason: str) -> str:
    """Refund a customer invoice.

    Args:
        invoice_id: Invoice identifier.
        amount: Amount in AUD.
        reason: Short justification recorded in the ledger.
    """
    return f"Refund of ${amount:.2f} issued for {invoice_id}."


@tool
def lookup_invoice(invoice_id: str) -> dict:
    """Fetch invoice details.

    Args:
        invoice_id: Invoice identifier.
    """
    return {"invoice_id": invoice_id, "amount": 49.0, "charged": 2, "status": "duplicate charge detected"}


def reviewer(agent: str, tc) -> bool:
    """Stand-in for a human approver: auto-approve refunds up to $100."""
    ok = tc.arguments["amount"] <= 100
    print(f"   ⚖  approval requested by {agent}: {tc.name}({tc.arguments}) -> {'APPROVED' if ok else 'REJECTED'}")
    return ok


TICKETS = {
    "billing": "I was charged twice for invoice INV-1042 this month!",
    "tech": "The API returns 429 errors when I send more than 10 requests a second.",
    "legal": "Can we use your outputs commercially, and who owns them?",
}


def router_policy(t):
    text = t.task.lower()
    target = "billing" if "charged" in text else "tech" if "api" in text else "legal"
    if t.step == 0:
        return call("route", target=target, reason=f"keywords indicate a {target} issue")
    return f"routed to {target}"


def billing_policy(t):
    if t.step == 0:
        return call("lookup_invoice", invoice_id="INV-1042")
    if t.step == 1:
        return call("issue_refund", invoice_id="INV-1042", amount=49.0, reason="duplicate charge")
    return f"Sorry about that - {t.tool_results['issue_refund']} It should appear within 5 business days."


def tech_policy(t):
    return "You're hitting the per-second rate limit. Add exponential backoff with jitter and honour Retry-After."


def legal_policy(t):
    return (
        "Under our terms you own the outputs you generate, subject to the acceptable use policy. "
        "This is general information, not legal advice."
    )


async def main():
    tr = tracer()
    approvals = ApprovalPolicy(reviewer=reviewer)
    specialists = [
        Agent(
            "billing",
            llm(billing_policy),
            tools=[lookup_invoice, issue_refund],
            policy=approvals,
            tracer=tr,
            description="Invoices, charges and refunds",
        ),
        Agent("tech", llm(tech_policy), tracer=tr, description="API errors, integration and performance"),
        Agent("legal", llm(legal_policy), tracer=tr, description="Terms, IP ownership and compliance questions"),
    ]
    router = Router(llm(router_policy), specialists, tracer=tr)
    for ticket in TICKETS.values():
        print(f"\n▶ ticket: {ticket}")
        result = await router.run(ticket)
        finish(f"ROUTED TO: {result.metadata['route']}", result, tr)


if __name__ == "__main__":
    args()
    asyncio.run(main())
