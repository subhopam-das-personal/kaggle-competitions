"""Run Python in the harness container with task-container files bridged in.

The task container has the project files but only a basic environment; the
harness container has the heavy engineering libraries (pandas, openpyxl,
python-docx, PyMuPDF, ezdxf, ifcopenshell, pint, sympy, ...). This tool copies
selected task files into a temporary work directory, runs a model-supplied
script against them, and copies files the script writes under ./out/ back into
the task container.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

MAX_FILES = 100
MAX_TOTAL_BYTES = 50 * 1024 * 1024
MAX_RESULT_CHARS = 20_000


def _safe_env(work: Path) -> dict[str, str]:
    """Minimal environment for model-generated code: no harness secrets."""
    return {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": str(work),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TMPDIR": str(work / "tmp"),
    }


async def run(
    session,
    code: str,
    inputs: list[str] | str | None = None,
    output_dir: str = "/app",
    timeout_sec: int = 300,
) -> str:
    """Execute `code` locally, bridging `inputs` in and ./out/ back.

    The script runs with cwd set to a temporary directory containing:
      in/          copies of the requested task files (see inputs.json)
      out/         files placed here are written to output_dir in the task
      inputs.json  {task path: local relative path}

    Returns a clipped transcript with the exit code and the paths written back.
    """
    if not isinstance(code, str) or not code.strip():
        return "error: code must be a non-empty string"
    if isinstance(inputs, str):
        inputs = [inputs]
    inputs = [p for p in (inputs or []) if isinstance(p, str)]
    output_dir = output_dir or "/app"
    timeout_sec = max(5, min(int(timeout_sec or 300), 600))

    work = Path(tempfile.mkdtemp(prefix="ple_local_", dir="/tmp"))
    in_dir, out_dir = work / "in", work / "out"
    in_dir.mkdir()
    out_dir.mkdir()
    (work / "tmp").mkdir()
    mapping: dict[str, str] = {}
    try:
        for i, path in enumerate(inputs):
            try:
                data = await session.read_file(path)
            except Exception as exc:  # noqa: BLE001 - report to the model
                return f"error reading {path}: {type(exc).__name__}: {exc}"
            name = Path(path).name or f"input_{i}"
            local = in_dir / name
            n = 1
            while local.exists():
                local = in_dir / f"{Path(name).stem}_{n}{Path(name).suffix}"
                n += 1
            local.write_bytes(data)
            mapping[path] = str(local.relative_to(work))
        (work / "inputs.json").write_text(json.dumps(mapping, indent=2))

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-c",
            code,
            cwd=str(work),
            env=_safe_env(work),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            raw, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            rc = proc.returncode
        except asyncio.TimeoutError:
            proc.kill()
            raw, _ = await proc.communicate()
            rc = 124
        text = raw.decode("utf-8", "replace")

        written: list[str] = []
        total = 0
        for f in sorted(out_dir.rglob("*")):
            if not f.is_file():
                continue
            rel = f.relative_to(out_dir)
            data = f.read_bytes()
            total += len(data)
            if len(written) >= MAX_FILES or total > MAX_TOTAL_BYTES:
                text += "\n[output bridge stopped: file/size limit reached]"
                break
            target = str(Path(output_dir) / rel)
            try:
                await session.write_file(target, data)
                written.append(target)
            except Exception as exc:  # noqa: BLE001
                text += f"\nwrite error {target}: {type(exc).__name__}: {exc}"
        if len(text) > MAX_RESULT_CHARS:
            half = MAX_RESULT_CHARS // 2
            text = f"{text[:half]}\n[... cut ...]\n{text[-half:]}"
        msg = f"exit code {rc}\n{text}"
        if written:
            msg += "\nwrote back: " + ", ".join(written)
        else:
            msg += "\nwrote back: (nothing under ./out/)"
        return msg
    finally:
        shutil.rmtree(work, ignore_errors=True)


LOCAL_PYTHON_TOOL = {
    "type": "function",
    "function": {
        "name": "local_python",
        "description": (
            "Run Python in the harness container (pandas, numpy, scipy, openpyxl, "
            "python-docx, python-pptx, PyMuPDF, ezdxf, ifcopenshell, pint, sympy, "
            "shapely are installed). Use it for heavy parsing/computation on files "
            "from the task container. Requested inputs are copied to ./in/ and "
            "described in ./inputs.json; every file you write under ./out/ is copied "
            "back into the task container at output_dir (default /app), preserving "
            "relative paths. The task container itself has no internet."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python source to execute."},
                "inputs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Task-container paths to copy into ./in/.",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Task-container directory for ./out/ files (default /app).",
                },
            },
            "required": ["code"],
        },
    },
}
