import re
from pathlib import Path

import pytest
from botocore.session import Session
from botocore.validate import ParamValidator

from agent import config, loop, skills
from agent.replay import ReplayClient
from agent.tools import Refused, Toolbox

ROOT = Path(__file__).resolve().parent.parent
SKILLS = ROOT / "skills"
EXPENSES = ROOT / "samples" / "expenses"


@pytest.fixture
def toolbox() -> Toolbox:
    return Toolbox(EXPENSES, skills.discover(SKILLS))


def replay(name: str, workspace: str):
    client = ReplayClient(ROOT / "tests" / "replays" / f"{name}.json")
    lines: list[str] = []
    found = loop.run(client, "replay", "Review this.", ROOT / "samples" / workspace, SKILLS, lines.append)
    return client, {finding["item"]: finding["verdict"] for finding in found}, lines


def test_expenses_replay_refuses_a_misquote_then_accepts():
    _, verdicts, lines = replay("expenses", "expenses")
    assert sum("the quote is not in claims.csv" in line for line in lines) == 1
    assert verdicts == {
        "C-01": "ok", "C-02": "ok", "C-03": "change", "C-08": "unsure",
        "C-04 + C-05": "ok", "C-06 + C-07": "change",
    }


def test_the_same_agent_reviews_release_notes():
    _, verdicts, _ = replay("release", "release")
    assert verdicts == {"Search sentence": "change", "Crash sentence": "ok", "Change 102": "change"}


def test_only_names_and_descriptions_are_sent_at_first():
    client, _, _ = replay("expenses", "expenses")
    first = str(client.requests[0])
    for skill in skills.discover(SKILLS).values():
        assert skill.description in first
        assert skill.body.splitlines()[0] not in first


def test_every_tool_call_gets_a_result():
    client, _, _ = replay("expenses", "expenses")
    asked, answered = client.requests[1]["messages"][1:3]
    assert [b["toolUse"]["toolUseId"] for b in asked["content"]] == [
        b["toolResult"]["toolUseId"] for b in answered["content"]
    ]


def test_the_agent_knows_no_subject():
    code = " ".join(path.read_text(encoding="utf-8") for path in (ROOT / "agent").glob("*.py")).lower()
    assert not re.search(r"\b(expenses?|meals?|receipts?|duplicates?|claims\.csv|release|changelog)\b", code)


def test_candidates_come_from_the_script(toolbox):
    toolbox.load_skill("find-duplicate-claims")
    out = toolbox.run_skill_script("find-duplicate-claims", "scripts/candidates.py", ["claims.csv"])
    assert [line.split(":")[0] for line in out.splitlines()] == ["C-04 + C-05", "C-06 + C-07"]


def test_a_skill_must_be_loaded_before_its_files(toolbox):
    with pytest.raises(Refused, match="load the skill"):
        toolbox.read_skill_file("check-meal-limits", "references/limits.md")


@pytest.mark.parametrize("path", ["../../env.example", "../release/notes.md", "/etc/hostname"])
def test_files_outside_the_workspace_are_refused(toolbox, path):
    with pytest.raises(Refused):
        toolbox.read_file(path)
    toolbox.load_skill("find-duplicate-claims")
    with pytest.raises(Refused):
        toolbox.run_skill_script("find-duplicate-claims", "candidates.py", [path])


def test_scripts_get_no_credentials(tmp_path, monkeypatch):
    folder = tmp_path / "skills" / "show-env"
    (folder / "scripts").mkdir(parents=True)
    (folder / "SKILL.md").write_text("---\nname: show-env\ndescription: d\n---\nbody\n")
    (folder / "scripts" / "env.py").write_text("import os; print(sorted(os.environ))")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "x")
    box = Toolbox(EXPENSES, skills.discover(tmp_path / "skills"))
    box.load_skill("show-env")
    assert "AWS" not in box.run_skill_script("show-env", "env.py", [])


def test_a_change_needs_a_proposal(toolbox):
    toolbox.load_skill("check-meal-limits")
    finding = {"item": "C-03", "verdict": "change", "skill": "check-meal-limits",
               "file": "claims.csv", "quote": "71.50", "reason": "over"}
    with pytest.raises(Refused, match="needs a proposal"):
        toolbox.submit_report([finding])


def test_missing_settings_are_named(tmp_path):
    path = tmp_path / ".env.local"
    path.write_text("AWS_PROFILE=secret-name\n")
    with pytest.raises(SystemExit) as stopped:
        config.load(path)
    assert "AWS_REGION, BEDROCK_MODEL_ID" in str(stopped.value) and "secret-name" not in str(stopped.value)


def test_settings_do_not_print_their_values(tmp_path):
    path = tmp_path / ".env.local"
    path.write_text("AWS_PROFILE=aaa\nAWS_REGION=bbb\nBEDROCK_MODEL_ID=ccc\n")
    assert repr(config.load(path)) == "Settings()"


def test_requests_fit_the_bedrock_api():
    """boto3 holds the Converse request shape, so it can be checked without a call or credentials."""
    shape = Session().get_service_model("bedrock-runtime").operation_model("Converse").input_shape
    for name in ("expenses", "release"):
        client, _, _ = replay(name, name)
        for request in client.requests:
            report = ParamValidator().validate(request, shape)
            assert not report.has_errors(), report.generate_report()
