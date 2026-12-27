"""The agent's tools. All of them are read-only, and none of them knows the subject."""

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from agent.skills import Skill

SCRIPT_SECONDS = 20
VERDICTS = ("change", "ok", "unsure")


class Refused(Exception):
    """A call the agent may not make. The model is told why and can try again."""


def _spec(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    schema = {"type": "object", "properties": properties, "required": list(properties)}
    return {"toolSpec": {"name": name, "description": description, "inputSchema": {"json": schema}}}


TEXT = {"type": "string"}
FINDING = {
    "type": "object",
    "properties": {
        "item": {**TEXT, "description": "What the finding is about, such as an id."},
        "verdict": {"type": "string", "enum": list(VERDICTS)},
        "skill": {**TEXT, "description": "The loaded skill whose rules were applied."},
        "file": {**TEXT, "description": "The workspace file the evidence is in."},
        "quote": {**TEXT, "description": "Words copied exactly from that file."},
        "reason": TEXT,
        "proposal": {**TEXT, "description": "The change to make. Needed when the verdict is change."},
    },
    "required": ["item", "verdict", "skill", "file", "quote", "reason"],
}
SPECS = [
    _spec("load_skill", "Read a skill's full instructions.", {"skill": TEXT}),
    _spec("read_skill_file", "Read a file that a skill refers to.", {"skill": TEXT, "path": TEXT}),
    _spec(
        "run_skill_script",
        "Run a Python script that belongs to a skill, on workspace files.",
        {"skill": TEXT, "path": TEXT, "files": {"type": "array", "items": TEXT}},
    ),
    _spec("list_files", "List the files under review.", {}),
    _spec("read_file", "Read one file under review.", {"path": TEXT}),
    _spec("submit_report", "Hand in the review and finish.", {"findings": {"type": "array", "items": FINDING}}),
]


def _inside(root: Path, path: str) -> Path:
    """The file at `path`, only if it really is under `root`."""
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise Refused(f"no such file: {path}")
    return target


def _squash(text: str) -> str:
    return " ".join(text.split())


class Toolbox:
    def __init__(self, workspace: Path, skills: dict[str, Skill]) -> None:
        self.workspace = workspace
        self.skills = skills
        self.loaded: set[str] = set()

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in {spec["toolSpec"]["name"] for spec in SPECS}:
            raise Refused(f"no such tool: {name}")
        try:
            return getattr(self, name)(**arguments)
        except TypeError as error:
            raise Refused(f"wrong arguments for {name}") from error

    def load_skill(self, skill: str) -> str:
        if skill not in self.skills:
            raise Refused(f"no such skill: {skill}")
        self.loaded.add(skill)
        return self.skills[skill].body

    def _folder(self, skill: str) -> Path:
        if skill not in self.loaded:
            raise Refused(f"load the skill {skill} first")
        return self.skills[skill].folder

    def read_skill_file(self, skill: str, path: str) -> str:
        return _inside(self._folder(skill), path).read_text(encoding="utf-8")

    def run_skill_script(self, skill: str, path: str, files: list[str]) -> str:
        script = _inside(self._folder(skill) / "scripts", path.removeprefix("scripts/"))
        inputs = [str(_inside(self.workspace, name)) for name in files]
        # The script gets no credentials: only what an interpreter needs to start.
        env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ}
        try:
            done = subprocess.run(
                [sys.executable, "-I", str(script), *inputs],
                capture_output=True, text=True, timeout=SCRIPT_SECONDS, env=env, check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise Refused(f"{path} ran out of time") from error
        if done.returncode:
            raise Refused(f"{path} failed: {done.stderr.strip()[-500:]}")
        return done.stdout

    def list_files(self) -> str:
        return "\n".join(p.relative_to(self.workspace).as_posix() for p in sorted(self.workspace.rglob("*")) if p.is_file())

    def read_file(self, path: str) -> str:
        return _inside(self.workspace, path).read_text(encoding="utf-8")

    def submit_report(self, findings: list[dict[str, Any]]) -> str:
        problems = [problem for finding in findings for problem in self._problems(finding)]
        if problems:
            raise Refused("; ".join(problems))
        return "accepted"

    def _problems(self, finding: dict[str, Any]) -> list[str]:
        """What code can check about a finding without knowing the subject."""
        missing = [key for key in FINDING["required"] if not finding.get(key)]
        if missing:
            return [f"{finding.get('item', '?')}: missing {', '.join(missing)}"]
        item, problems = finding["item"], []
        if finding["verdict"] not in VERDICTS:
            problems.append(f"{item}: unknown verdict {finding['verdict']}")
        if finding["verdict"] == "change" and not finding.get("proposal"):
            problems.append(f"{item}: a change needs a proposal")
        if finding["skill"] not in self.loaded:
            problems.append(f"{item}: skill {finding['skill']} was never loaded")
        try:
            if _squash(finding["quote"]) not in _squash(self.read_file(finding["file"])):
                problems.append(f"{item}: the quote is not in {finding['file']}")
        except Refused as refusal:
            problems.append(f"{item}: {refusal}")
        return problems
