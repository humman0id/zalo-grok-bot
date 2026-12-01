import logging


def setup_logging(level: str) -> None:  # returns nothing
    logging.basicConfig(
        # configures Python's global logger once
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
