"""The tool contract every capability implements, and the permission-checking registry."""

from .base import BaseTool, ToolInputError
from .registry import DecisionRecorder, ToolRegistry

__all__ = ["BaseTool", "DecisionRecorder", "ToolInputError", "ToolRegistry"]
