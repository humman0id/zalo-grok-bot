from zalo_grok.core.dedupe import MessageDeduplicator
from zalo_grok.core.echo import handle_echo
from zalo_grok.core.models import IncomingMessage, OutgoingMessage


def test_valid_echo():
    msg = IncomingMessage("msg_13337", "chat_1234", "user_67", False, "Hello World!")
    dedupe = MessageDeduplicator(1000)
    assert handle_echo(msg, dedupe) == OutgoingMessage(
        "chat_1234", "Echoing: Hello World!"
    )


def test_duplicate_message():
    msg = IncomingMessage("msg_13337", "chat_1234", "user_67", False, "Hello World!")
    dedupe = MessageDeduplicator(1000)
    handle_echo(msg, dedupe)
    assert handle_echo(msg, dedupe) == None


def test_none_text():
    msg = IncomingMessage("msg_13337", "chat_1234", "user_67", False)
    dedupe = MessageDeduplicator(1000)
    assert handle_echo(msg, dedupe) == OutgoingMessage(
        "chat_1234", "Pictures are unsupported for now."
    )


def test_eviction():
    msg1 = IncomingMessage("1", "chat_67", "user_1337", False, "Hello World!")
    msg2 = IncomingMessage("2", "chat_67", "user_1337", False, "Hello World!")
    msg3 = IncomingMessage("3", "chat_67", "user_1337", False, "Hello World!")
    dedupe = MessageDeduplicator(2)
    handle_echo(msg1, dedupe)
    handle_echo(msg2, dedupe)
    handle_echo(msg3, dedupe)
    assert dedupe.is_duplicate("2") is True
    assert dedupe.is_duplicate("3") is True
    assert dedupe.is_duplicate("1") is False
