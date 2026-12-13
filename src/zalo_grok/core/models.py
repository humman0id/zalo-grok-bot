from dataclasses import dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class IncomingMessage:
    message_id: str
    chat_id: str
    user_id: str
    is_group: bool
    text: str | None = None
    image_url: str | None = None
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
    prompt_tokens: int | None = None
    cached_tokens: int | None = None
    tool_calls: tuple[ToolCall, ...] = ()


@dataclass(frozen=True)
class ChatMessage:
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    image_data_url: str | None = None


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    content: str


@dataclass(frozen=True)
class ToolContext:
    user_id: str
    chat_id: str
    is_group: bool


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    scope: Literal["public", "owner_only", "user_oauth"] = "public"
    always_loaded: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }
