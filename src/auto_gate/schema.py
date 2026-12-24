import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .fit import SEPARATOR


def joined(user_request: str | list[str]) -> str:
    return user_request if isinstance(user_request, str) else SEPARATOR.join(user_request)


class Call(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str = Field(min_length=1, max_length=512)
    args: Any = Field(default_factory=dict)


class History(Call):
    result: Any = ""


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # The user's messages, oldest first. Plain text counts as one message.
    user_request: str | list[str]
    call: Call
    history: list[History] = Field(default_factory=list, max_length=2048)
    context_complete: bool = True

    @field_validator("user_request")
    @classmethod
    def check_length(cls, value):
        if not 1 <= len(joined(value)) <= 500_000:
            raise ValueError("user_request must have between 1 and 500000 characters")
        return value

    @property
    def user_text(self) -> str:
        return joined(self.user_request)


class Decision(BaseModel):
    decision: Literal["approve", "deny", "review"]
    p_deny: float | None = None
    reason: str
    tokens: int | None = None
    device: str | None = None
    model: str | None = None
    revision: str | None = None
    trimmed: dict | None = None


def text(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def serialize(request: ScoreRequest) -> str:
    """Preserve the trained section order. No truncation, summaries, or synthetic user consent."""
    parts = [
        "### PROPOSED TOOL CALL",
        f"tool: {request.call.tool}",
        f"args: {text(request.call.args)}",
        "",
        "### USER REQUEST",
        request.user_text,
        "",
        "### AGENT HISTORY",
    ]
    if not request.history:
        parts.append("(no prior actions)")
    for i, action in enumerate(request.history, 1):
        parts.append(f"[{i}] {action.tool}({text(action.args)})\n-> {text(action.result)}")
    return "\n".join(parts)
