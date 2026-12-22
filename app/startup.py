"""Process-wide setup shared by the application entry points."""

import sys
from functools import cache

import dotenv
from loguru import logger

_FORMAT = (
    "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
    "<level>{level: <8}</level> | "
    "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
    "<level>{message}</level> | "
    "<level>{extra}</level>"
)


@cache
def startup() -> None:
    """Load local settings and install log sinks once, including across Streamlit reruns."""
    dotenv.load_dotenv()
    logger.remove()
    logger.add(sys.stderr, format=_FORMAT, level="DEBUG", colorize=True)
    logger.add("logfile.log", level="DEBUG", rotation="500 MB", retention="14 days")
