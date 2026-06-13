from typing import Any
from pydantic import BaseModel, Field


class SceneDecision(BaseModel):
    scene_name: str = Field(description="Scene name to use, or 'none'")
    reason: str = Field(default="")


class ToolDecision(BaseModel):
    tool_name: str = Field(description="Tool name to call, or 'none'")
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(default="")