from dataclasses import dataclass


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
class LLMResponse:
    text: str
    elapsed_s: float
    completion_tokens: int | None = None
