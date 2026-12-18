"""Compact deployment logs shared by the web server and MQTT callbacks."""

from datetime import datetime
import json
import logging
import os
import sys
from zoneinfo import ZoneInfo

LOGGER = logging.getLogger("agri_vla.deploy")
LOCAL_TZ = ZoneInfo("Asia/Bangkok")


def configure():
    color = sys.stderr.isatty() and "NO_COLOR" not in os.environ

    class TerminalFormatter(logging.Formatter):
        def format(self, record):
            timestamp = datetime.fromtimestamp(record.created, LOCAL_TZ).isoformat(
                sep=" ", timespec="milliseconds")
            level = record.levelname.ljust(7)
            if color:
                palette = {logging.INFO: "36", logging.WARNING: "33", logging.ERROR: "31"}
                level = f"\x1b[{palette.get(record.levelno, '0')}m{level}\x1b[0m"
            return f"{timestamp} {level} {record.getMessage()}"

    handler = logging.StreamHandler()
    handler.setFormatter(TerminalFormatter())
    LOGGER.handlers[:] = [handler]
    LOGGER.propagate = False
    LOGGER.setLevel(logging.INFO)


def log(component, event, *, level=logging.INFO, **fields):
    values = " ".join(
        f"{key}={json.dumps(value, ensure_ascii=False, separators=(',', ':'))}"
        for key, value in fields.items()
    )
    LOGGER.log(level, "%-6s %-17s %s", component, event, values)
