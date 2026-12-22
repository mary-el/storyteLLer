import subprocess
import sys

from langsmith.utils import tracing_is_enabled


def test_imports_are_passive_and_startup_runs_once(tmp_path):
    # A fresh interpreter avoids both the test runner's imports and its log sinks.
    script = """
import os
import sys
from unittest.mock import patch

sys.path.insert(0, os.getcwd())
os.chdir(sys.argv[1])
with patch("dotenv.load_dotenv") as load:
    import app.graph
    load.assert_not_called()
    assert not os.path.exists("logfile.log")

    from app.startup import startup
    from loguru import logger

    startup()
    startup()
    load.assert_called_once()
    logger.info("startup check")
"""
    subprocess.run([sys.executable, "-c", script, str(tmp_path)], check=True)
    assert (tmp_path / "logfile.log").read_text(encoding="utf-8").count("startup check") == 1


def test_tracing_is_disabled_during_tests():
    assert not tracing_is_enabled()
