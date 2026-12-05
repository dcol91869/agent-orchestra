"""Typed tools: JSON-schema generation from Python signatures, validation and execution."""

from __future__ import annotations

import asyncio
import inspect
import json
import re
import types
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, Union, get_args, get_origin, get_type_hints

from .messages import ToolCall

_PRIMITIVES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_for(annotation: Any) -> dict[str, Any]:
    """Translate a Python type annotation into a JSON-schema fragment."""
    if annotation is inspect.Parameter.empty or annotation is Any:
        return {}
    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}
    origin, args = get_origin(annotation), get_args(annotation)
    if origin is Literal:
        return {"enum": list(args)}
    if origin in (Union, types.UnionType):
        non_null = [a for a in args if a is not type(None)]
        return _schema_for(non_null[0]) if len(non_null) == 1 else {"anyOf": [_schema_for(a) for a in non_null]}
    if origin in (list, tuple, set, frozenset) or annotation in (list, tuple, set):
        schema: dict[str, Any] = {"type": "array"}
        if args:
            schema["items"] = _schema_for(args[0])
        return schema
    if origin is dict or annotation is dict:
        return {"type": "object"}
    return {"type": "string"}


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Return (summary, {param: description}) from a Google-style docstring."""
    if not doc:
        return "", {}
    doc = inspect.cleandoc(doc)
    summary, _, rest = doc.partition("\n\n")
    params: dict[str, str] = {}
    in_args = False
    for line in rest.splitlines():
        if re.match(r"^(Args|Arguments|Parameters):\s*$", line.strip()):
            in_args = True
            continue
        if in_args:
            m = re.match(r"^\s+(\w+)(?:\s*\(.*?\))?:\s*(.+)$", line)
            if m:
                params[m.group(1)] = m.group(2).strip()
            elif line.strip() and not line.startswith(" "):
                in_args = False
    return " ".join(summary.split()), params


class ToolError(Exception):
    """Raised when a tool call is malformed or the tool itself fails."""


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    fn: Callable[..., Any] | Callable[..., Awaitable[Any]]
    requires_approval: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def spec(self) -> dict[str, Any]:
        """Neutral spec consumed by LLM adapters."""
        return {"name": self.name, "description": self.description, "parameters": self.parameters}

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        props = self.parameters.get("properties", {})
        missing = [r for r in self.parameters.get("required", []) if r not in arguments]
        if missing:
            raise ToolError(f"{self.name}: missing required argument(s) {missing}")
        unknown = [k for k in arguments if k not in props]
        if unknown:
            raise ToolError(f"{self.name}: unknown argument(s) {unknown}")
        for key, value in arguments.items():
            enum = props[key].get("enum")
            if enum is not None and value not in enum:
                raise ToolError(f"{self.name}: {key!r} must be one of {enum}, got {value!r}")
        return arguments

    async def invoke(self, arguments: dict[str, Any]) -> str:
        args = self.validate(dict(arguments))
        if inspect.iscoroutinefunction(self.fn):
            result = await self.fn(**args)
        else:
            result = await asyncio.to_thread(self.fn, **args)
        if isinstance(result, str):
            return result
        try:
            return json.dumps(result, default=str)
        except TypeError:
            return str(result)


def tool(
    fn: Callable[..., Any] | None = None,
    *,
    name: str | None = None,
    description: str | None = None,
    requires_approval: bool = False,
) -> Any:
    """Decorator that turns a typed, documented function into a :class:`Tool`.

    >>> @tool
    ... def add(a: int, b: int) -> int:
    ...     '''Add two integers.'''
    ...     return a + b
    >>> add.parameters["required"]
    ['a', 'b']
    """

    def wrap(f: Callable[..., Any]) -> Tool:
        summary, param_docs = _parse_docstring(f.__doc__)
        hints = get_type_hints(f)
        properties: dict[str, Any] = {}
        required: list[str] = []
        for pname, param in inspect.signature(f).parameters.items():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
                continue
            schema = _schema_for(hints.get(pname, param.annotation))
            if pname in param_docs:
                schema["description"] = param_docs[pname]
            if param.default is inspect.Parameter.empty:
                required.append(pname)
            else:
                schema["default"] = param.default
            properties[pname] = schema
        return Tool(
            name=name or f.__name__,
            description=description or summary or f.__name__,
            parameters={"type": "object", "properties": properties, "required": required},
            fn=f,
            requires_approval=requires_approval,
        )

    return wrap(fn) if fn is not None else wrap


class ToolRegistry:
    """Name-indexed collection of tools available to an agent."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for t in tools:
            self.register(t)

    def register(self, t: Tool) -> None:
        if t.name in self._tools:
            raise ValueError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise ToolError(f"unknown tool {name!r}; available: {sorted(self._tools)}") from None

    @property
    def specs(self) -> list[dict[str, Any]]:
        return [t.spec for t in self._tools.values()]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())


async def execute(registry: ToolRegistry, call: ToolCall) -> str:
    return await registry.get(call.name).invoke(call.arguments)
