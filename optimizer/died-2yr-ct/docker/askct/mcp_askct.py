"""ask_ct: the stdio MCP server inside a died-2yr-ct reader's container (standard library only).

Spec: planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md. Claude Code starts this over stdio
(agentic-label-opt ``isolation.sidecar.McpServer``). One tool, ``ask_ct``, that asks the MerlinOnc+Qwen CT
question-answering model about THIS session's CT: the case key is read from the call folder
(``ASKCT_KEY_FILE``), never taken from the reader, so a session can ask only about its own scan. Requests go
straight to the model sidecar on the sealed internal network (``ASKCT_URL``), never through the proxy, which
would refuse them. At most ``ASKCT_MAX_CALLS`` (40) calls per session.

The tool is fixed: the optimizer edits the reader's notes and instructions, not this file.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
URL = os.environ.get("ASKCT_URL", "http://askct:8080")
KEY_FILE = Path(os.environ.get("ASKCT_KEY_FILE", "/workspace/call/ct/ask_key.txt"))
MAX_CALLS = int(os.environ.get("ASKCT_MAX_CALLS", "40"))
TIMEOUT = float(os.environ.get("ASKCT_TIMEOUT_SECONDS", "180"))
PROTOCOL = "2025-06-18"


def findings() -> list[dict]:
    return json.loads((HERE / "findings.json").read_text())["findings"]


def description() -> str:
    menu = "\n".join(
        f"- {f['finding']}: {f['question']} (VAL AUROC {f['val_auroc']:.2f}{', never trained on' if f['held_out'] else ''})"
        for f in findings())
    return f"""Ask a CT question-answering model about this patient's CT. The model (MerlinOnc image features read by
Qwen3-8B) looks at the image only: it knows nothing of the patient's history, other scans, or the question you
are answering. It ranks CTs well on the findings below but its numbers are not probabilities.

Four ways to ask (at most {MAX_CALLS} calls per session):
1. finding=<one name below>: its P(Yes) on this CT (averaged over 3 fixed wordings, as the model was scored), and
   the VAL band it falls in: of other patients' CTs with a similar score, the share whose report had the finding.
   ask_ct_bands.md in the program folder has every finding's bands. The strongest way to ask.
2. question=<a yes/no question>: the model's raw P(Yes) to your wording. No band. On VAL it got 84% of yes/no
   questions right (always answering No would get 69%).
3. question=<question> with options=[2-8 choices]: the model's chosen answer (64% right on VAL).
4. question=<any other question> (where, how big, what it looks like): a short free-text answer (25% right on
   VAL, weak: treat it as a hint).

Findings (VAL AUROC: 0.5 is chance, 1.0 perfect):
{menu}"""


SCHEMA = {
    "type": "object",
    "properties": {
        "finding": {"type": "string", "description": "one of the finding names listed above"},
        "question": {"type": "string", "description": "your own question about the CT, at most 500 characters"},
        "options": {"type": "array", "items": {"type": "string"}, "description": "2-8 answer choices"},
    },
    "additionalProperties": False,
}


def render(r: dict) -> str:
    """The model's answer as the reader sees it."""
    if r.get("kind") == "finding":
        held = " (never trained on)" if r.get("held_out") else ""
        text = f"{r['finding']}{held}: P(Yes) {r['p_yes']:.3f}."
        b = r.get("band")
        if b:
            share = f"{b['share']:.0%}" if b.get("share") is not None else "n/a"
            text += (f" On VAL, CTs scoring {b['lo']:.2f}-{b['hi']:.2f}: {share} had this finding ({b['n']} CTs); "
                     f"overall {b['finding_rate']:.0%} of {b['n_val_cts']} VAL CTs.")
        return text
    if r.get("kind") == "yes_no":
        return f"P(Yes) {r['p_yes']:.3f} (the model's raw score for your wording; no band for free questions)."
    if r.get("kind") in ("choice", "open"):
        return f"Model's answer: {r.get('answer') or '(empty)'}"
    return f"Unexpected reply: {json.dumps(r)[:300]}"


class Tool:
    def __init__(self):
        self.calls = 0

    def call(self, args: dict) -> tuple[str, bool]:
        if self.calls >= MAX_CALLS:
            return f"ask_ct limit reached: {MAX_CALLS} calls per session.", True
        body = {k: args[k] for k in ("finding", "question", "options") if args.get(k) not in (None, "", [])}
        if not body:
            return "Give finding=<name> or question=<text>.", True
        try:
            key = KEY_FILE.read_text().strip()
        except OSError:
            return "This session has no CT key; ask_ct cannot answer.", True
        self.calls += 1
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        req = urllib.request.Request(URL.rstrip("/") + "/ask", data=json.dumps({"key": key, **body}).encode(),
                                     headers={"Content-Type": "application/json"}, method="POST")
        try:
            with opener.open(req, timeout=TIMEOUT) as resp:
                return render(json.loads(resp.read())), False
        except urllib.error.HTTPError as e:
            try:
                err = json.loads(e.read())
            except ValueError:
                err = {}
            return f"ask_ct refused: {err.get('message') or err.get('error') or e.code}", True
        except (urllib.error.URLError, OSError, ValueError) as e:
            return f"ask_ct is unavailable ({type(e).__name__}); answer without it.", True


def handle(msg: dict, tool: Tool) -> dict | None:
    mid, method = msg.get("id"), msg.get("method")
    if mid is None:  # a notification
        return None
    if method == "initialize":
        want = (msg.get("params") or {}).get("protocolVersion") or PROTOCOL
        result = {"protocolVersion": want, "capabilities": {"tools": {}},
                  "serverInfo": {"name": "askct", "version": "1.0.0"}}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{"name": "ask_ct", "description": description(), "inputSchema": SCHEMA}]}
    elif method == "tools/call":
        p = msg.get("params") or {}
        if p.get("name") != "ask_ct":
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "unknown tool"}}
        text, is_error = tool.call(p.get("arguments") or {})
        result = {"content": [{"type": "text", "text": text}], "isError": is_error}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main(stdin=sys.stdin, stdout=sys.stdout) -> None:
    tool = Tool()
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            out = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            out = handle(msg, tool)
        if out is not None:
            stdout.write(json.dumps(out) + "\n")
            stdout.flush()


if __name__ == "__main__":
    main()
