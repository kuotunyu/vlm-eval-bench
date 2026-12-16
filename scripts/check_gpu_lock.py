"""Check the optional GPU lock for both target platforms without installing it."""

import json
import subprocess
import sys
from pathlib import Path

LOCAL = Path(__file__).resolve().parents[1] / "environments" / "local"


def check(platform: str) -> bool:
    cmd = [
        "uv",
        "audit",
        "--locked",
        "--python-version",
        "3.12",
        "--python-platform",
        platform,
        "--output-format",
        "json",
    ]
    try:
        proc = subprocess.run(cmd, cwd=LOCAL, stdout=subprocess.PIPE, timeout=120)
        report = json.loads(proc.stdout)
        summary = report["summary"]
        total = summary["audited_packages"]
        alerts = summary["vulnerabilities"]
        adverse = summary["adverse_statuses"]
        if any(type(n) is not int or n < 0 for n in (total, alerts, adverse)) or total == 0:
            raise ValueError("invalid audit summary")
        print(f"{platform} | {total} packages | {alerts} alerts | {adverse} adverse statuses")
        for issue in report["vulnerabilities"]:
            dep = issue["dependency"]
            print(f"  {dep['name']} {dep['version']} | {issue['id']}")
        return proc.returncode == 0 and not alerts and not adverse and not report["vulnerabilities"]
    except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, TypeError) as exc:
        print(f"{platform} audit unavailable ({exc})", file=sys.stderr)
        return False


def main() -> int:
    results = [check(platform) for platform in ("windows", "linux")]
    if not all(results):
        print("Defer GPU installation until both checks pass.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
