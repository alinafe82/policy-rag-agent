"""Exercise the committed alert script without contacting GitHub."""

import json
import os
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

FAKE_GH = """#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

args = sys.argv[1:]
scenario = json.loads(os.environ["ALERT_FIXTURE"])
if args[0] == "api":
    if any("/actions/workflows/" in arg for arg in args):
        run = {"event": "push", "id": 100, "run_attempt": 1,
               "name": "Python CI", "conclusion": scenario["conclusion"],
               "html_url": "https://example.invalid/run/100", "head_sha": "fixture"}
        runs = [dict(run, event="pull_request", id=999), run]
        print(json.dumps([{"workflow_runs": runs}] if "--slurp" in args else {"workflow_runs": runs}))
    elif any(arg.endswith("/comments") for arg in args):
        print(scenario.get("recorded", ""))
    elif any(arg.endswith("/issues") for arg in args):
        print(json.dumps([scenario["issues"]]))
    else:
        print("main")
elif args[:2] == ["issue", "view"]:
    print(scenario.get("recorded", ""))
elif args[0] == "label":
    pass
elif args[:2] in (["issue", "create"], ["issue", "comment"], ["issue", "close"]):
    with Path(os.environ["ALERT_TRACE"]).open("a") as trace:
        trace.write(json.dumps(args) + "\\n")
else:
    raise SystemExit("Unexpected fixture command: " + repr(args))
"""


class FailureAlertWorkflowTests(unittest.TestCase):
    def test_reconciliation_paths(self):
        workflow = (
            Path(__file__).resolve().parents[1] / ".github/workflows/failure-alert.yml"
        ).read_text()
        script = textwrap.dedent(workflow.split("        run: |\n", 1)[1])
        marker = "<!-- ci-failure-alert:123:100:1 -->"
        issue = {"number": 42, "body": marker}
        scenarios = [
            ("success", [], "", []),
            ("success", [issue], "", ["comment", "close"]),
            ("failure", [], "", ["create"]),
            ("failure", [issue], "", ["comment"]),
            ("failure", [issue], marker, []),
            (
                "success",
                [{"number": 42, "body": "<!-- ci-failure-alert:123 -->"}],
                "",
                ["comment", "close"],
            ),
            ("success", [{"number": 7, "body": "unrelated issue"}], "", []),
        ]
        for conclusion, issues, recorded, expected in scenarios:
            with self.subTest(conclusion=conclusion, issues=issues, recorded=recorded):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    gh = root / "gh"
                    gh.write_text(FAKE_GH)
                    gh.chmod(0o700)
                    trace = root / "trace.jsonl"
                    env = {
                        **os.environ,
                        "PATH": directory + os.pathsep + os.environ["PATH"],
                        "GH_TOKEN": "local-test-only",
                        "REPOSITORY": "fixture/project",
                        "REPOSITORY_OWNER": "fixture",
                        "REPOSITORY_OWNER_TYPE": "User",
                        "WORKFLOW_ID": "123",
                        "ALERT_LABEL": "ci-failure-alert",
                        "ALERT_TRACE": str(trace),
                        "ALERT_FIXTURE": json.dumps(
                            {
                                "conclusion": conclusion,
                                "issues": issues,
                                "recorded": recorded,
                            }
                        ),
                    }
                    result = subprocess.run(
                        ["bash", "-c", script],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=20,
                        check=False,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    commands = (
                        [json.loads(line) for line in trace.read_text().splitlines()]
                        if trace.exists()
                        else []
                    )
                    self.assertEqual([args[1] for args in commands], expected)
                    for args in commands:
                        if args[1] == "comment" and conclusion == "failure":
                            self.assertIn(marker, args[args.index("--body") + 1])


if __name__ == "__main__":
    unittest.main()
