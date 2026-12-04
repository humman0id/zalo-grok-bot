from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class IncomingMessage:
    message_id: str
    chat_id: str
    user_id: str
    is_group: bool
    text: str | None = None
    timestamp_ms: int | None = None
    display_name: str | None = None


@dataclass(frozen=True)
class OutgoingMessage:
    chat_id: str
    text: str


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class LLMResponse:
    text: str
    elapsed_s: float
    completion_tokens: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str
