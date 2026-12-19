"""Replay reviewed Physika patches in disposable source trees."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

_DATA = Path(__file__).with_name("patch_data")
_REVISIONS = {
    "pin": "408dba31e01763dbb4b89c2c9f92ae9f5ea768c4",
    "upstream": "688d30ca8657aba86f0ffc56b08cf9d1a9de098d",
}
_PROFILES = {
    "pin": (),
    "pin+lexer": ("pin", ),
    "upstream": (),
    "upstream+lexer": ("upstream", ),
    "upstream+all":
    ("upstream", "precision", "operators", "builtins", "packaging"),
}
_HASHES = {
    "builtins":
    "4836e7a67095e9013adc86ec6160e3fe9e5b0826de80318a76d83f5879d5b7c3",
    "operators":
    "c83141ab52be24a956fd76820f2e0abb0bbc0fd7ee9a46054839fc32bb626016",
    "packaging":
    "9db90028abd9f934a42a920af884c21c0dc3524e6cad14adc20580a7e03fd221",
    "pin": "2b13a4ca71b74aa02a65202050dc60707d34475ce9c75283493bcba821be5da9",
    "precision":
    "f6d0e9a42df8d69b569ac0e4ae156361a05d4e66945af8e041a4afea8901fc09",
    "references":
    "9b87b21eedb24b3460baf4ef503c2e64e19ba155cbcf712033b812b215126cdf",
    "upstream":
    "9172987e4b7101c8e6b79d0d8c2820b86dfccd49b0003fda93f809a362c0a4e0",
}

# Start with the exported package ahead of any installed copy.
_RUN = """
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import physika
if Path(physika.__file__).resolve() != Path.cwd() / "physika/__init__.py":
    raise RuntimeError("unexpected Physika import")
from physika.execute import main
if sys.argv.pop() == "double":
    import torch
    torch.set_default_dtype(torch.float64)
main()
"""


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _files(tree: Path) -> dict[str, str]:
    return {
        str(p.relative_to(tree)): _digest(p.read_bytes())
        for p in tree.rglob("*") if p.is_file()
    }


def _replay(repo: Path, tree: Path, profile: str,
            verify: bool) -> dict[str, Any]:
    """Apply the chosen series or check its complete round trip."""
    if profile not in _PROFILES:
        raise ValueError("Unknown patch profile")
    base = _REVISIONS[profile.split("+")[0]]
    names = list(_PROFILES[profile])
    paths = ["physika", "setup.py", "pyproject.toml"]
    if verify and profile == "upstream+all":
        names.append("references")
        paths.extend([
            "examples/ast", "examples/torch_code", "tests", "tutorials/ast",
            "tutorials/torch_code"
        ])
    patches = {}
    for name in names:
        data = (_DATA / f"{name}.patch").read_bytes()
        if _digest(data) != _HASHES[name]:
            raise ValueError(f"Patch digest mismatch for {name}")
        patches[name] = data

    archive = subprocess.check_output(
        ["git", "-C",
         str(repo), "archive", "--format=zip", base, *paths])
    tree.mkdir()
    with zipfile.ZipFile(io.BytesIO(archive)) as source:
        source.extractall(tree)
    before = _files(tree) if verify else {}
    apply = ["git", "apply", "--no-index", "--whitespace=error"]
    # Do not let a temporary directory inside another checkout inherit it.
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(tree.parent.resolve()))
    for data in patches.values():
        subprocess.run(apply, input=data, cwd=tree, env=env, check=True)
    if verify:
        if patches and before == _files(tree):
            raise ValueError("No changes applied")
        for data in reversed(list(patches.values())):
            subprocess.run(apply + ["-R"],
                           input=data,
                           cwd=tree,
                           env=env,
                           check=True)
        if _files(tree) != before:
            raise ValueError("Reversal changed the original sources")
    return {
        "profile": profile,
        "commit": base,
        "patches": {
            name: _HASHES[name]
            for name in names
        },
        "patch_sha256": _digest(b"".join(patches.values())) if patches else "",
    }


def main(argv: list[str] | None = None) -> int:
    """
    Verify a patch series or run a trusted program and emit one JSON record.

    Parameters
    ----------
    argv : list of str, optional
        Command arguments without the executable name.

    Returns
    -------
    int
        Zero on successful verification or process exit, nonzero on failure.

    Examples
    --------
    >>> main(["verify", "upstream+all"])  # doctest: +SKIP
    0
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "run"])
    parser.add_argument("profile", choices=sorted(_PROFILES))
    parser.add_argument("program", type=Path, nargs="?")
    parser.add_argument("--f64", action="store_true")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    if (args.action == "run") != (args.program is not None):
        parser.error("Only run requires a program")
    if args.action == "verify" and args.f64:
        parser.error("--f64 requires run")
    start = time.monotonic()
    record: dict[str, Any] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "action": args.action,
        "profile": args.profile,
        "ok": False,
    }
    try:
        with tempfile.TemporaryDirectory() as folder:
            tree = Path(folder) / "source"
            record.update(
                _replay(args.repo, tree, args.profile,
                        args.action == "verify"))
            if args.action == "run":
                record["f64"] = args.f64
                source = args.program.read_bytes()
                record["program_sha256"] = _digest(source)
                (tree / "input.phyk").write_bytes(source)
                result = subprocess.run([
                    sys.executable, "-I", "-c", _RUN, "input.phyk",
                    "double" if args.f64 else "default"
                ],
                                        cwd=tree,
                                        check=False,
                                        capture_output=True,
                                        text=True,
                                        timeout=60)
                record.update(exit_code=result.returncode,
                              stdout=result.stdout,
                              stderr=result.stderr,
                              ok=result.returncode == 0)
            else:
                record["ok"] = True
    except (OSError, ValueError, subprocess.SubprocessError,
            zipfile.BadZipFile) as error:
        record["error"] = str(error)
    record["seconds"] = time.monotonic() - start
    print(json.dumps(record, ensure_ascii=False))
    return 0 if record["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
