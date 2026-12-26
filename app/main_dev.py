"""LangGraph development entry point. The server supplies the checkpointer."""

from app.graph import Storyteller
from app.startup import startup

startup()
storyteller_graph = Storyteller(langdev=True).graph
