"""Technology M&A due-diligence workflow (DAG pattern with conditional branching).

Three specialist reviewers inspect a virtual data room in parallel. A
deterministic scoring node aggregates their severities; an escalation node only
fires if overall risk is HIGH; a partner-style memo is produced at the end.

    input ─┬─ ip_review ───────┐
           ├─ privacy_review ──┼─ risk_score ─┬─ escalation? ─┐
           └─ security_review ─┘              └───────────────┴─ final_memo

    python examples/due_diligence_dag.py
"""

import asyncio
import re

from _common import args, finish, llm, tracer

from agent_orchestra import Agent, Workflow, tool
from agent_orchestra.llm import call

DATA_ROOM = {
    "ip": "Core model weights were trained by two contractors; only one signed an IP assignment deed. "
    "The product embeds a GPL-3.0 library in the shipped desktop client.",
    "privacy": "Customer support transcripts (incl. EU users) are used to fine-tune models. Privacy policy "
    "last updated 2023 and does not mention model training. No DPIA on file.",
    "security": "SOC 2 Type II report current. Penetration test 2026 found no critical issues; two medium "
    "findings remediated. MFA enforced for all staff.",
}


@tool
def search_data_room(folder: str) -> str:
    """Retrieve documents from a folder of the virtual data room.

    Args:
        folder: One of 'ip', 'privacy', 'security'.
    """
    return DATA_ROOM.get(folder, "folder not found")


FINDINGS = {
    "ip": "SEVERITY: HIGH\n- Missing IP assignment from one model-training contractor: chain of title to "
    "core model weights is defective. Require assignment deed as a condition precedent.\n"
    "- GPL-3.0 component in distributed client may trigger copyleft obligations; obtain remediation plan.",
    "privacy": "SEVERITY: HIGH\n- Training on EU customer transcripts without notice or documented lawful "
    "basis; no DPIA. GDPR exposure. Seek specific indemnity and pre-completion remediation.",
    "security": "SEVERITY: LOW\n- Mature controls (SOC 2 Type II, recent pentest, MFA). No action beyond "
    "standard warranties.",
}


def reviewer(area: str) -> Agent:
    def policy(t):
        if t.step == 0:
            return call("search_data_room", folder=area)
        return FINDINGS[area]

    return Agent(
        f"{area}_reviewer",
        llm(policy),
        tools=[search_data_room],
        instructions=f"You are a {area} due-diligence specialist. Search the data room folder '{area}', then "
        "report findings starting with 'SEVERITY: LOW|MEDIUM|HIGH'.",
    )


def risk_score(outputs: dict[str, str]) -> str:
    """Pure-Python node: deterministic aggregation, no LLM needed."""
    weights = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}
    found = {
        k: re.search(r"SEVERITY:\s*(LOW|MEDIUM|HIGH)", outputs[k]).group(1)
        for k in ("ip_review", "privacy_review", "security_review")
    }
    score = sum(weights[v] for v in found.values())
    level = "HIGH" if score >= 7 or list(found.values()).count("HIGH") >= 2 else "MEDIUM" if score >= 5 else "LOW"
    return f"OVERALL: {level} (score {score}/9) " + ", ".join(f"{k}={v}" for k, v in found.items())


def escalation_policy(t):
    return (
        "ESCALATION TO DEAL PARTNER: two HIGH-severity issues (IP chain of title; GDPR training basis). "
        "Recommend price-protection mechanism (escrow/holdback) and conditions precedent before signing."
    )


def memo_policy(t):
    return (
        "# Due Diligence Memo - Project Atlas (Target: AI SaaS)\n\n"
        "## Recommendation\nProceed, subject to conditions precedent and specific indemnities.\n\n"
        "## Key risks\n1. **IP (HIGH)** - missing contractor assignment over core model weights; GPL-3.0 "
        "component in shipped client.\n2. **Privacy (HIGH)** - model training on EU support data without "
        "notice/DPIA.\n3. **Security (LOW)** - mature controls.\n\n"
        "## Deal protections\n- CP: executed IP assignment deed; open-source remediation plan.\n"
        "- Specific indemnity for pre-completion data-protection breaches; 10% holdback for 18 months.\n"
        "- Updated privacy notice and DPIA before completion."
    )


async def main():
    tr = tracer()
    wf = Workflow(output="final_memo", tracer=tr)
    for area in ("ip", "privacy", "security"):
        agent = reviewer(area)
        agent.tracer = tr
        wf.add(f"{area}_review", agent, prompt=f"Review the {area} position of this target: {{input}}")
    wf.add("risk_score", risk_score, deps=["ip_review", "privacy_review", "security_review"])
    wf.add(
        "escalation",
        Agent("escalation", llm(escalation_policy), tracer=tr, instructions="Draft a partner escalation note."),
        deps=["risk_score", "ip_review", "privacy_review"],
        prompt="Risk: {risk_score}\n\nIP:\n{ip_review}\n\nPrivacy:\n{privacy_review}",
        when=lambda o: o["risk_score"].startswith("OVERALL: HIGH"),
    )
    wf.add(
        "final_memo",
        Agent("memo_writer", llm(memo_policy), tracer=tr, instructions="You are a senior M&A lawyer."),
        deps=["ip_review", "privacy_review", "security_review", "risk_score"],
        prompt="Write the DD memo.\n{risk_score}\n\n{ip_review}\n\n{privacy_review}\n\n{security_review}",
    )

    print("Workflow layers:", wf.order())
    print("\nMermaid:\n" + wf.mermaid() + "\n")
    result = await wf.run("Project Atlas - acquisition of an AI SaaS company")
    finish("DUE DILIGENCE OUTPUT", result, tr)
    print("risk:", result.metadata["outputs"]["risk_score"])
    print("escalation:", result.metadata["outputs"].get("escalation", "(not triggered)"))
    print("skipped nodes:", result.metadata["skipped"] or "none")


if __name__ == "__main__":
    args()
    asyncio.run(main())
