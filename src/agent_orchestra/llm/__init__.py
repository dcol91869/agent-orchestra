from .base import LLM
from .mock import FunctionLLM, ScriptedLLM, Turn, call, calls

__all__ = ["LLM", "FunctionLLM", "ScriptedLLM", "Turn", "call", "calls", "AnthropicLLM", "OpenAILLM"]


def __getattr__(name: str):
    # Provider adapters import their SDKs lazily so the core has zero dependencies.
    if name == "AnthropicLLM":
        from .anthropic import AnthropicLLM

        return AnthropicLLM
    if name == "OpenAILLM":
        from .openai import OpenAILLM

        return OpenAILLM
    raise AttributeError(name)
