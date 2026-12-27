"""Finds skills on disk and hands them out one level of detail at a time."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    folder: Path


def read(folder: Path) -> Skill:
    text = (folder / "SKILL.md").read_text(encoding="utf-8")
    _, header, body = text.split("---\n", 2)
    meta = yaml.safe_load(header)
    if meta["name"] != folder.name:
        raise ValueError(f"skill name {meta['name']!r} does not match its folder {folder.name!r}")
    return Skill(meta["name"], meta["description"].strip(), body.strip(), folder)


def discover(root: Path) -> dict[str, Skill]:
    found = (read(path.parent) for path in sorted(root.glob("*/SKILL.md")))
    return {skill.name: skill for skill in found}


def index(skills: dict[str, Skill]) -> str:
    """Level 1: one line per skill. This is all the model sees at the start."""
    return "\n".join(f"- {skill.name}: {skill.description}" for skill in skills.values())
