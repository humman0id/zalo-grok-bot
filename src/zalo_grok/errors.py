class BotError(Exception):
    pass


class ConfigError(BotError):
    pass


class TransportError(BotError):
    pass


class AuthError(TransportError):
    pass


class LLMError(BotError):
    pass


class ToolError(BotError):
    pass


class SearchError(ToolError):
    pass
