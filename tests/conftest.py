"""Isolate the suite before collection imports application entry points."""

import os

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
for prefix in ("LANGSMITH", "LANGCHAIN"):
    os.environ[f"{prefix}_TRACING"] = "false"
    os.environ[f"{prefix}_TRACING_V2"] = "false"
