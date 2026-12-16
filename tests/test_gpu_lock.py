"""Exercise the optional GPU preflight with simulated uv reports."""

import json
import runpy
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

main = runpy.run_path(str(Path(__file__).parents[1] / "scripts/check_gpu_lock.py"))["main"]


@pytest.mark.parametrize(
    "packages,alerts,adverse,rc,expected",
    [(4, 0, 0, 0, 0), (4, 1, 0, 0, 1), (4, 0, 1, 0, 1), (4, 0, 0, 1, 1), (0, 0, 0, 0, 1)],
)
def test_check_both_targets(packages, alerts, adverse, rc, expected):
    report = {
        "summary": {
            "audited_packages": packages,
            "vulnerabilities": alerts,
            "adverse_statuses": adverse,
        },
        "vulnerabilities": [],
    }
    with patch(
        "subprocess.run", return_value=subprocess.CompletedProcess([], rc, json.dumps(report))
    ) as run:
        assert main() == expected
        commands = [call.args[0] for call in run.call_args_list]
        assert all(cmd[:3] == ["uv", "audit", "--locked"] for cmd in commands)
        assert [cmd[cmd.index("--python-platform") + 1] for cmd in commands] == ["windows", "linux"]


def test_missing_uv_blocks_installation():
    with patch("subprocess.run", side_effect=FileNotFoundError):
        assert main() == 1


def test_partial_result_blocks_installation():
    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, b"{}")):
        assert main() == 1
