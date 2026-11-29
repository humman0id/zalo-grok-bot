from zalo_grok.core.models import IncomingMessage
from zalo_grok.transport.zalo import parse_update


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


def test_unsupported():
    assert parse_update(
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
    ) == IncomingMessage(
        message_id="c0d7499bdb10f649af06",
        chat_id="2600caf5bbbe52e00baf",
        user_id="2600caf5bbbe52e00baf",
        is_group=False,
        text=None,
        timestamp_ms=1795939127197,
        display_name="BÌnh",
    )


def test_timeout():
    assert (
        parse_update({"ok": False, "description": "Request timeout", "error_code": 408})
        == None
    )


def test_malformed():
    assert parse_update({"ok": True, "result": {}}) == None
