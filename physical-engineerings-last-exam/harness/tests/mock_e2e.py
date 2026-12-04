#!/usr/bin/env python3
"""End-to-end harness test without Docker.

Starts a scripted OpenAI-compatible model server, starts serve.py as the
WebSocket harness, then acts as the evaluator: sends one task, serves
exec/read_file/write_file against a temporary task directory, and checks that
the harness writes the deliverable and finishes with a useful message.
"""

from __future__ import annotations

import base64
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
TASKDIR = Path(tempfile.mkdtemp(prefix="ple_task_"))
LOG = Path(tempfile.mkdtemp(prefix="ple_log_")) / "harness.log"


def _completion(message: dict, finish: str = "stop") -> dict:
    return {
        "id": "mock-1",
        "object": "chat.completion",
        "created": 0,
        "model": "mock",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    }


def _tool_call(name: str, args: dict) -> dict:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }],
    }


class ModelHandler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        if not self.path.rstrip("/").endswith("/chat/completions"):
            self.send_error(404)
            return
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))))
        messages = body.get("messages", [])
        system = ""
        for m in messages:
            if m.get("role") == "system":
                system = m.get("content") or ""
                if isinstance(system, list):
                    system = json.dumps(system)
                break
        tool_msgs = [m for m in messages if m.get("role") == "tool"]
        tool_text = "\n".join(str(m.get("content", "")) for m in tool_msgs)

        if "You plan" in system:
            reply = _completion({
                "role": "assistant",
                "content": (
                    "Deliverable: /app/out/report.md (markdown). It must contain "
                    "the answer 42. Verify by reading the file."
                ),
            })
        elif "You are an expert engineer" in system:
            if "bytes to /app/out/report.md" in tool_text:
                reply = _completion({
                    "role": "assistant",
                    "content": "Wrote /app/out/report.md with the answer 42.",
                })
            elif "wrote back:" in tool_text:
                reply = _completion(
                    _tool_call("write_file", {
                        "path": "/app/out/report.md",
                        "content": "The answer is 42.\n",
                    }),
                    finish="tool_calls",
                )
            else:
                reply = _completion(
                    _tool_call("local_python", {
                        "code": (
                            "import os\n"
                            "os.makedirs('out', exist_ok=True)\n"
                            "open('out/answer.txt', 'w').write('42\\n')\n"
                        ),
                        "output_dir": "/app/out",
                    }),
                    finish="tool_calls",
                )
        elif "You check" in system:
            if "42" in tool_text:
                reply = _completion({"role": "assistant", "content": "PASS"})
            else:
                reply = _completion(
                    _tool_call("read_file", {"path": "/app/out/report.md"}),
                    finish="tool_calls",
                )
        else:
            reply = _completion({"role": "assistant", "content": "?"})

        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):  # silence
        pass


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _map(path: str) -> Path:
    if path.startswith("/app"):
        return Path(path.replace("/app", str(TASKDIR), 1))
    if path.startswith("/"):
        return Path(path)
    return TASKDIR / path


def run_evaluator(port: int) -> tuple[str, str]:
    from websockets.sync.client import connect

    task = {
        "type": "task",
        "protocol": 1,
        "session": "mock-session",
        "instruction": "Write the answer 42 to /app/out/report.md.",
        "workdir": "/app",
        "limits": {
            "agent_timeout_sec": 300,
            "exec_timeout_sec": 60,
            "max_output_bytes": 100000,
            "max_write_bytes": 10000000,
        },
        "mcp_servers": [],
    }
    final = ""
    error = ""
    uri = f"ws://127.0.0.1:{port}"
    for _ in range(60):
        try:
            ws = connect(uri, open_timeout=5, max_size=16 * 2**20)
            break
        except Exception:
            time.sleep(0.5)
    else:
        raise RuntimeError("harness did not accept a connection")
    with ws:
        ws.send(json.dumps(task))
        while True:
            msg = json.loads(ws.recv())
            kind = msg.get("type")
            if kind in ("log", "usage"):
                continue
            if kind == "done":
                final = msg.get("final_message", "")
                break
            if kind == "error":
                error = msg.get("message", "")
                break
            if kind not in ("exec", "read_file", "write_file", "http"):
                continue
            rid = msg.get("id")
            if kind == "exec":
                cmd = msg["command"].replace("/app", str(TASKDIR))
                proc = subprocess.run(
                    ["bash", "-c", cmd], cwd=TASKDIR, capture_output=True, text=True, timeout=60
                )
                out = {"type": "result", "id": rid, "exit_code": proc.returncode,
                       "output": proc.stdout + proc.stderr, "truncated": False,
                       "timed_out": False}
            elif kind == "read_file":
                p = _map(msg["path"])
                try:
                    data = p.read_bytes()
                    out = {"type": "result", "id": rid, "ok": True,
                           "content_b64": base64.b64encode(data).decode(),
                           "size": len(data), "truncated": False}
                except Exception as exc:
                    out = {"type": "result", "id": rid, "ok": False, "error": str(exc)}
            elif kind == "write_file":
                p = _map(msg["path"])
                p.parent.mkdir(parents=True, exist_ok=True)
                data = base64.b64decode(msg["content_b64"])
                p.write_bytes(data)
                out = {"type": "result", "id": rid, "ok": True, "size": len(data)}
            else:
                out = {"type": "result", "id": rid, "ok": False,
                       "error": "no MCP servers in this test"}
            ws.send(json.dumps(out))
    return final, error


def main() -> int:
    model_port = _free_port()
    harness_port = _free_port()
    server = ThreadingHTTPServer(("127.0.0.1", model_port), ModelHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()

    env = {
        **os.environ,
        "PORT": str(harness_port),
        "MODEL_NAME": "mock",
        "OPENAI_BASE_URL": f"http://127.0.0.1:{model_port}/v1",
        "OPENAI_API_KEY": "test",
        "REASONING_EFFORT": "high",
        "MAX_OUTPUT_TOKENS": "4096",
        "PYTHONPATH": str(HARNESS),
    }
    log = open(LOG, "w")
    proc = subprocess.Popen(
        [sys.executable, str(HARNESS / "serve.py")],
        cwd=str(HARNESS), env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    try:
        final, error = run_evaluator(harness_port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()
        server.shutdown()

    report = TASKDIR / "out" / "report.md"
    bridged = TASKDIR / "out" / "answer.txt"
    ok = (
        report.exists()
        and "42" in report.read_text(errors="replace")
        and bridged.exists()
        and "42" in bridged.read_text(errors="replace")
        and not error
        and "report.md" in final
        and "OK" in final
    )
    print("final_message:\n", final[:1500])
    print("\nfile:", report, "exists", report.exists(),
          "content:", report.read_text(errors="replace")[:200] if report.exists() else None)
    print("bridged:", bridged, "exists", bridged.exists(),
          "content:", bridged.read_text(errors="replace")[:80] if bridged.exists() else None)
    print("\nharness log:", LOG)
    print("RESULT:", "PASS" if ok else "FAIL")
    if not ok:
        print(LOG.read_text(errors="replace")[-3000:])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
