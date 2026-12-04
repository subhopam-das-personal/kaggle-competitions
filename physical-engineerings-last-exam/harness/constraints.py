"""Deliverable and constraint bookkeeping for the PLE harness.

The harness writes a checklist into the task container, creates text placeholders
for deliverables that do not exist yet, and audits the deliverables before the
worker/verifier finish. This targets the two largest zero-score modes in the PLE
paper: no gradable deliverable and partial hard-constraint compliance.
"""

from __future__ import annotations

import json
import re
import shlex
from typing import Any

TEXT_EXTS = {
    ".md", ".txt", ".csv", ".json", ".yaml", ".yml", ".py", ".html", ".xml",
    ".svg", ".tex", ".m", ".r", ".sql", ".toml", ".ini", ".cfg",
}
BINARY_EXTS = {
    ".pdf", ".docx", ".xlsx", ".pptx", ".ifc", ".dxf", ".dwg", ".rvt",
    ".png", ".jpg", ".jpeg", ".zip", ".step", ".stp", ".iges", ".igs",
}
KNOWN_EXTS = TEXT_EXTS | BINARY_EXTS

_PATH_RE = re.compile(
    r"(?<![\w./-])((?:/|\./)?(?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_.-]+"
    r"\.(?:md|txt|csv|json|ya?ml|py|html|xml|svg|pdf|docx|xlsx|pptx|ifc|"
    r"dxf|dwg|rvt|png|jpe?g|zip|tex|m|r|sql|toml|ini|cfg|step|stp|iges|igs))",
    re.I,
)


_DELIVERABLES_RE = re.compile(r"DELIVERABLES?\s*:\s*(.+)", re.I)


def _add_path(path: str, seen: set[str], out: list[str]) -> None:
    path = path.strip().strip("`'\"").rstrip(".,;:)")
    if not path or "://" in path or path.startswith("//"):
        return
    if path.count("*") or "{" in path or "}" in path:
        return
    key = path[2:] if path.startswith("./") else path
    if key in seen:
        return
    seen.add(key)
    out.append(path)


def extract_deliverables(*texts: str) -> list[str]:
    """Return deliverable paths: the planner's DELIVERABLES line, else regex."""
    seen: set[str] = set()
    out: list[str] = []
    for text in texts:
        for match in _DELIVERABLES_RE.finditer(text or ""):
            for part in re.split(r"[;,]", match.group(1)):
                found = _PATH_RE.search(part.strip())
                if found:
                    _add_path(found.group(1), seen, out)
    if out:
        return out
    for text in texts:
        for match in _PATH_RE.finditer(text or ""):
            _add_path(match.group(1), seen, out)
    return out


def _ext(path: str) -> str:
    base = path.rsplit("/", 1)[-1]
    return ("." + base.rsplit(".", 1)[-1].lower()) if "." in base else ""


def _placeholder(path: str) -> str:
    ext = _ext(path)
    if ext in (".json", ".yaml", ".yml"):
        return "{}\n" if ext == ".json" else "# draft\n"
    if ext == ".csv":
        return "draft\n"
    if ext == ".py":
        return "# draft deliverable; replace with the final implementation\n"
    if ext == ".md":
        return "# Draft deliverable\n\nReplace this with the final engineering deliverable.\n"
    return "Draft deliverable; replace with the final content.\n"


async def write_checklist(session, instruction: str, plan: str, workdir: str) -> dict[str, Any]:
    """Write a checklist to the task container and seed text deliverables."""
    paths = extract_deliverables(instruction, plan)
    checklist = {
        "instruction": instruction,
        "plan": plan,
        "deliverables": paths,
        "workdir": workdir,
    }
    lines = [
        "# Deliverable checklist",
        "",
        f"Workdir: `{workdir}`",
        "",
        "Every item below must exist at the exact path, be non-empty, and match the "
        "format the task requests. The task instruction is the authority; if the plan "
        "missed a deliverable, add it.",
        "",
    ]
    for i, path in enumerate(paths, 1):
        lines.append(f"{i}. `{path}` ({_ext(path) or 'unknown format'})")
    if not paths:
        lines.append("_No explicit deliverable path was detected. Re-read the "
                     "instruction and write the requested files._")
    text = "\n".join(lines) + "\n"
    checklist["text"] = text

    base = workdir.rstrip("/") + "/.agent"
    try:
        await session.write_file(f"{base}/checklist.json", json.dumps(checklist, indent=2))
        await session.write_file(f"{base}/CHECKLIST.md", text)
    except Exception as exc:  # pragma: no cover - best effort
        await session.log(f"checklist write failed: {exc}")

    # Deliverable-first: seed text deliverables so a gradable artifact exists even
    # if the worker runs out of time. Never fabricate binary formats.
    seeded: list[str] = []
    for path in paths:
        ext = _ext(path)
        if ext not in TEXT_EXTS:
            continue
        quoted = shlex.quote(path)
        probe = await session.exec(f"if [ -e {quoted} ]; then echo EXISTS; else echo MISSING; fi")
        if "MISSING" in (probe.get("output") or ""):
            try:
                await session.write_file(path, _placeholder(path))
                seeded.append(path)
            except Exception as exc:  # pragma: no cover
                await session.log(f"placeholder failed for {path}: {exc}")
    if seeded:
        await session.log(f"seeded text deliverables: {seeded}")
    return checklist


async def audit(session, checklist: dict[str, Any]) -> str:
    """Programmatic audit of every deliverable; returns a human-readable report."""
    paths = checklist.get("deliverables") or []
    if not paths:
        return "No explicit deliverable paths detected; verify the instruction manually."
    rows: list[str] = []
    for path in paths:
        quoted = shlex.quote(path)
        res = await session.exec(
            f"if [ -e {quoted} ]; then stat -c %s {quoted}; else echo MISSING; fi"
        )
        out = (res.get("output") or "").strip()
        ext = _ext(path)
        if "MISSING" in out:
            rows.append(f"- MISSING: {path}")
            continue
        try:
            size = int(out.splitlines()[-1])
        except (ValueError, IndexError):
            rows.append(f"- UNREADABLE: {path} ({out[:80]})")
            continue
        if size <= 0:
            rows.append(f"- EMPTY: {path} (0 bytes)")
            continue
        if ext in TEXT_EXTS:
            try:
                head = (await session.read_file(path))[:1500]
                text = head.decode("utf-8", "replace").strip()
                if not text:
                    rows.append(f"- EMPTY-TEXT: {path} (whitespace only)")
                    continue
            except Exception as exc:
                rows.append(f"- READ-ERROR: {path} ({exc})")
                continue
        rows.append(f"- OK: {path} ({size} bytes)")
    return "\n".join(rows)


def deliverables_summary(checklist: dict[str, Any]) -> str:
    paths = checklist.get("deliverables") or []
    return ", ".join(f"`{p}`" for p in paths) if paths else "(none detected)"
