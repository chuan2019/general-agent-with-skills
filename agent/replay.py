"""Stands in for Bedrock: plays back scripted model turns, so the loop can run without AWS."""

import json
from pathlib import Path
from typing import Any


class ReplayClient:
    def __init__(self, path: Path) -> None:
        self.turns = iter(json.loads(path.read_text(encoding="utf-8")))
        self.requests: list[dict[str, Any]] = []

    def converse(self, **request: Any) -> dict[str, Any]:
        self.requests.append({**request, "messages": list(request["messages"])})
        turn = len(self.requests)
        content = [
            {"toolUse": {"toolUseId": f"t{turn}-{at}", "name": name, "input": arguments}}
            for at, (name, arguments) in enumerate(next(self.turns))
        ]
        return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": "tool_use"}
