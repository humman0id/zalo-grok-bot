from zalo_grok.core.models import IncomingMessage
from zalo_grok.transport.zalo import parse_update, split_text


def test_valid_msg():
    assert parse_update(
        {
            "ok": True,
            "result": {
                "message": {
                    "chat": {"id": "2600caf5bbbe52e00baf", "chat_type": "PRIVATE"},
                    "text": "Hi",
                    "message_id": "0c68feac60274d7e1431",
                    "date": 1795939121972,
                    "message_type": "CHAT_TEXT",
                    "from": {
                        "id": "2600caf5bbbe52e00baf",
                        "is_bot": False,
                        "display_name": "BÌnh",
                    },
                },
                "event_name": "message.text.received",
            },
            "error_code": 0,
        }
    ) == IncomingMessage(
        message_id="0c68feac60274d7e1431",
        chat_id="2600caf5bbbe52e00baf",
        user_id="2600caf5bbbe52e00baf",
        is_group=False,
        text="Hi",
        timestamp_ms=1795939121972,
        display_name="BÌnh",
    )


def test_sticker_is_ignored_silently():
    assert (
        parse_update(
            {
                "ok": True,
                "result": {
                    "message": {
                        "chat": {"id": "2600caf5bbbe52e00baf", "chat_type": "PRIVATE"},
                        "message_id": "c0d7499bdb10f649af06",
                        "date": 1795939127197,
                        "message_type": "CHAT_STICKER",
                        "from": {
                            "id": "2600caf5bbbe52e00baf",
                            "is_bot": False,
                            "display_name": "BÌnh",
                        },
                        "sticker": "9ec74b6b772e9e70c73f",
                        "sticker_url": "https://zalo-api.zadn.vn/api/emoticon/oasticker?eid=707930643590402814&size=130",
                    },
                    "event_name": "message.sticker.received",
                },
                "error_code": 0,
            }
        )
        is None
    )


def test_photo_without_and_with_caption():
    photo_url = "https://photo-stal-32.zdn.vn/no/jpg/abc/test.jpg"
    uncaptioned = parse_update(
        {
            "ok": True,
            "result": {
                "message": {
                    "chat": {"id": "2600caf5bbbe52e00baf", "chat_type": "PRIVATE"},
                    "message_id": "84c0bf586d9454cd0d82",
                    "date": 1797128743460,
                    "message_type": "CHAT_PHOTO",
                    "from": {
                        "id": "2600caf5bbbe52e00baf",
                        "is_bot": False,
                        "display_name": "BÌnh",
                    },
                    "photo_url": photo_url,
                    "caption": "",
                },
                "event_name": "message.image.received",
            },
            "error_code": 0,
        }
    )
    assert uncaptioned == IncomingMessage(
        message_id="84c0bf586d9454cd0d82",
        chat_id="2600caf5bbbe52e00baf",
        user_id="2600caf5bbbe52e00baf",
        is_group=False,
        text=None,
        image_url=photo_url,
        timestamp_ms=1797128743460,
        display_name="BÌnh",
    )

    captioned = parse_update(
        {
            "ok": True,
            "result": {
                "message": {
                    "chat": {"id": "zgr-1", "chat_type": "GROUP"},
                    "message_id": "m2",
                    "date": 1797128743461,
                    "message_type": "CHAT_PHOTO",
                    "from": {"id": "u1", "is_bot": False, "display_name": "Bình"},
                    "photo_url": photo_url,
                    "caption": "@Bot AI Agent Grok what is this?",
                },
                "event_name": "message.image.received",
            },
            "error_code": 0,
        },
        bot_name="Bot AI Agent Grok",
    )
    assert captioned == IncomingMessage(
        message_id="m2",
        chat_id="zgr-1",
        user_id="u1",
        is_group=True,
        text="what is this?",
        image_url=photo_url,
        timestamp_ms=1797128743461,
        display_name="Bình",
    )


def test_timeout():
    assert (
        parse_update({"ok": False, "description": "Request timeout", "error_code": 408})
        == None
    )


def test_malformed():
    assert parse_update({"ok": True, "result": {}}) is None


def test_split_text_short_unchanged():
    assert split_text("hello world", limit=2000) == ["hello world"]


def test_split_text_prefers_paragraph_or_word_boundary():
    text = ("para one " * 10).strip() + "\n\n" + ("para two " * 10).strip()
    chunks = split_text(text, limit=100)
    assert len(chunks) == 2
    assert all(len(c) <= 100 for c in chunks)
    assert chunks[0].startswith("para one")
    assert chunks[1].startswith("para two")


def test_split_text_hard_cuts_when_no_whitespace():
    chunks = split_text("a" * 4500, limit=2000)
    assert [len(c) for c in chunks] == [2000, 2000, 500]


def test_group_mention_stripped_for_commands_and_prompts():
    payload = {
        "ok": True,
        "result": {
            "message": {
                "chat": {"id": "zgr-ed31ca8083ee6ab033ff", "chat_type": "GROUP"},
                "text": "@Bot AI Agent Grok /reset",
                "message_id": "6b15e66c53b572ec2ba3",
                "date": 1796303877177,
                "message_type": "CHAT_TEXT",
                "from": {
                    "id": "2600caf5bbbe52e00baf",
                    "is_bot": False,
                    "display_name": "BÌnh",
                },
            },
            "event_name": "message.text.received",
        },
        "error_code": 0,
    }
    msg = parse_update(payload, bot_name="Bot AI Agent Grok")
    assert msg == IncomingMessage(
        message_id="6b15e66c53b572ec2ba3",
        chat_id="zgr-ed31ca8083ee6ab033ff",
        user_id="2600caf5bbbe52e00baf",
        is_group=True,
        text="/reset",
        timestamp_ms=1796303877177,
        display_name="BÌnh",
    )


def test_bare_group_mention_returns_none():
    payload = {
        "ok": True,
        "result": {
            "message": {
                "chat": {"id": "zgr-ed31ca8083ee6ab033ff", "chat_type": "GROUP"},
                "text": "@Bot AI Agent Grok",
                "message_id": "6b15e66c53b572ec2ba3",
                "date": 1796303877177,
                "message_type": "CHAT_TEXT",
                "from": {
                    "id": "2600caf5bbbe52e00baf",
                    "is_bot": False,
                    "display_name": "BÌnh",
                },
            },
            "event_name": "message.text.received",
        },
        "error_code": 0,
    }
    assert parse_update(payload, bot_name="Bot AI Agent Grok") is None


def test_group_mention_stripped_anywhere_in_message():
    def _group_payload(text: str) -> dict:
        return {
            "ok": True,
            "result": {
                "message": {
                    "chat": {"id": "zgr-ed31ca8083ee6ab033ff", "chat_type": "GROUP"},
                    "text": text,
                    "message_id": "6b15e66c53b572ec2ba3",
                    "date": 1796303877177,
                    "message_type": "CHAT_TEXT",
                    "from": {
                        "id": "2600caf5bbbe52e00baf",
                        "is_bot": False,
                        "display_name": "BÌnh",
                    },
                },
                "event_name": "message.text.received",
            },
            "error_code": 0,
        }

    trailing = parse_update(
        _group_payload("Hi @Bot AI Agent Grok"), bot_name="Bot AI Agent Grok"
    )
    middle = parse_update(
        _group_payload("Hey @Bot AI Agent Grok what time is it?"),
        bot_name="Bot AI Agent Grok",
    )
    assert trailing is not None and trailing.text == "Hi"
    assert middle is not None and middle.text == "Hey what time is it?"
