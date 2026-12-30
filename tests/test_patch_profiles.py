"""Check patch integrity, rollback, isolation and run provenance."""

import json
import subprocess
from pathlib import Path

import pytest

from physika import patches

ROOT = Path(__file__).resolve().parents[1]


def _require_history(profile: str) -> None:
    commit = patches._REVISIONS[profile.split("+")[0]]
    if subprocess.run(
        ["git", "-C", str(ROOT), "cat-file", "-e", commit],
            check=False).returncode:
        pytest.skip("Replay needs the upstream history")


@pytest.mark.parametrize("profile", sorted(patches._PROFILES))
def test_round_trip(profile: str, tmp_path: Path) -> None:
    _require_history(profile)
    record = patches._replay(ROOT, tmp_path / "source", profile, True)
    assert record["profile"] == profile
    assert bool(record["patches"]) == ("+" in profile)
    if profile == "upstream+all":
        assert "references" in record["patches"]


def test_reject_changes(tmp_path: Path,
                        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(patches, "_DATA", tmp_path)
    (tmp_path / "pin.patch").write_text("changed")
    tree = tmp_path / "source"
    with pytest.raises(ValueError, match="digest mismatch"):
        patches._replay(ROOT, tree, "pin+lexer", False)
    with pytest.raises(ValueError, match="Unknown"):
        patches._replay(ROOT, tree, "../other", False)
    assert not tree.exists()


def test_control_and_treatment(tmp_path: Path,
                               capsys: pytest.CaptureFixture) -> None:
    _require_history("upstream")
    program = tmp_path / "demo.phyk"
    program.write_text("2*3**2\n")
    records = []
    for profile, value in [("upstream", 36), ("upstream+all", 18)]:
        assert patches.main(
            ["run", profile,
             str(program), "--f64", "--repo",
             str(ROOT)]) == 0
        record = json.loads(capsys.readouterr().out)
        assert record["stdout"].splitlines()[-1].startswith(f"{value} ")
        assert record["ok"] and record["f64"]
        records.append(record)
    assert records[0]["program_sha256"] == records[1]["program_sha256"]
    assert records[0]["commit"] == records[1]["commit"]
    assert records[0]["patch_sha256"] != records[1]["patch_sha256"]
    assert "references" not in records[1]["patches"]


def test_failed_run(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    _require_history("pin")
    program = tmp_path / "invalid.phyk"
    program.write_text("listing : R = 2.0\n")
    assert patches.main(["run", "pin", str(program), "--repo", str(ROOT)]) == 1
    record = json.loads(capsys.readouterr().out)
    assert not record["ok"]
    assert "SyntaxError" in record["stderr"]
