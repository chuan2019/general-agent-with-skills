"""python -m agent <folder to review> "<task>" [--replay turns.json]"""

import argparse
import json
from pathlib import Path

import boto3
from botocore.exceptions import BotoCoreError, ClientError

from agent import config, loop
from agent.replay import ReplayClient

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="agent")
    parser.add_argument("workspace", type=Path)
    parser.add_argument("task")
    parser.add_argument("--replay", type=Path, help="play back scripted model turns instead of calling Bedrock")
    options = parser.parse_args()
    if not options.workspace.is_dir():
        parser.error(f"not a folder: {options.workspace}")
    try:
        if options.replay:
            print("[replay: scripted model turns, Bedrock is not called]")
            client, model_id = ReplayClient(options.replay), "replay"
        else:
            settings = config.load()
            session = boto3.Session(profile_name=settings.profile, region_name=settings.region)
            client, model_id = session.client("bedrock-runtime"), settings.model_id
        findings = loop.run(client, model_id, options.task, options.workspace, ROOT / "skills", print)
    except ClientError as error:
        # The full message can hold account ids and ARNs, so only the code is shown.
        raise SystemExit(f"Bedrock refused the call: {error.response['Error']['Code']}") from None
    except BotoCoreError as error:
        raise SystemExit(f"AWS setup problem: {type(error).__name__}") from None
    out = ROOT / "out" / "report.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding="utf-8")
    print()
    for finding in findings:
        print(f"{finding['verdict']:<7} {finding['item']}: {finding['reason']}")
        if finding["verdict"] == "change":
            print(f"        -> {finding['proposal']}")


if __name__ == "__main__":
    main()
