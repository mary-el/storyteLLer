import subprocess
import sys
from runpy import run_module
from unittest.mock import patch

from langchain_openai import ChatOpenAI
from langsmith.utils import tracing_is_enabled

from app.story_workflow import build_story_graph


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


def test_dev_entry_point_builds_one_model_and_one_story_graph(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    with (
        patch("app.startup.startup") as startup,
        patch.object(ChatOpenAI, "__init__", autospec=True, side_effect=ChatOpenAI.__init__) as llm,
        patch("app.graph.build_story_graph", wraps=build_story_graph) as build,
    ):
        graph = run_module("app.main_dev")["storyteller_graph"]

    startup.assert_called_once_with()
    llm.assert_called_once()
    build.assert_called_once()
    assert graph.checkpointer is None
