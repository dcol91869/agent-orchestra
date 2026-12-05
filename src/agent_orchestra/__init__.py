"""agent-orchestra: a compact, dependency-free framework for agentic AI and multi-agent orchestration."""

from .agent import Agent, AgentResult
from .guardrails import ApprovalPolicy, Budget, BudgetExceeded, GuardrailViolation
from .memory import Blackboard
from .messages import LLMResponse, Message, Role, ToolCall, Usage
from .orchestration import (
    Debate,
    OrchestrationResult,
    Parallel,
    Reflection,
    Router,
    Sequential,
    Supervisor,
    Workflow,
    WorkflowError,
)
from .tools import Tool, ToolError, ToolRegistry, tool
from .tracing import Tracer

__version__ = "0.1.0"

__all__ = [
    "Agent",
    "AgentResult",
    "ApprovalPolicy",
    "Blackboard",
    "Budget",
    "BudgetExceeded",
    "Debate",
    "GuardrailViolation",
    "LLMResponse",
    "Message",
    "OrchestrationResult",
    "Parallel",
    "Reflection",
    "Role",
    "Router",
    "Sequential",
    "Supervisor",
    "Tool",
    "ToolCall",
    "ToolError",
    "ToolRegistry",
    "Tracer",
    "Usage",
    "Workflow",
    "WorkflowError",
    "tool",
]
