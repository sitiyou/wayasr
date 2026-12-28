from contextlib import contextmanager
import logging
import os
import sys


class StdoutHandler(logging.StreamHandler):
    def emit(self, record):
        # Rich Live redirects stdout while the terminal display is active.
        self.stream = sys.stdout
        super().emit(record)


@contextmanager
def live_logging():
    level = os.environ.get("WAYASR_LOG", "WARNING").upper()
    if level not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        raise ValueError("WAYASR_LOG must be DEBUG, INFO, WARNING, ERROR or CRITICAL")

    logger = logging.getLogger("wayasr")
    handler = StdoutHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s [%(threadName)s] %(message)s"))
    previous_level, propagate = logger.level, logger.propagate
    logger.setLevel(level)
    logger.propagate = False
    logger.addHandler(handler)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        logger.propagate = propagate
        handler.close()
