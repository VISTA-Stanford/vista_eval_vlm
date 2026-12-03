"""ask_ct use counted from the readers' transcripts (spec planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md).

Per session: ask_ct calls by kind (finding, yes_no, choice, open; the same rule as contrastive_3d/vlm/ask.py
``kind_of``), how many came back as errors, and what else it used: the slice viewer (a Bash command running
view_ct.py) and image reads (Read of a .png/.jpg). Per pass: sessions, mean and median calls, sessions with any
call, and given vs used (what the arm offered against what sessions actually touched; Phil 2026-11-30: never
label an arm from what it was given). Counts only: no question or answer text leaves here.

    python askct_counts.py <program-outputs/archive> [--run <run id>] [--out counts.json]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

TOOL = "mcp__askct__ask_ct"
_AUX = re.compile(r"^(is|are|was|were|does|do|did|has|have|can|could|will|would|should|there)\b", re.I)
KINDS = ("finding", "yes_no", "choice", "open")
PASS = re.compile(r"^iter-(\d+)-(train|val)-")


def kind_of(args: dict) -> str:
    if args.get("finding"):
        return "finding"
    if args.get("options"):
        return "choice"
    q = str(args.get("question") or "").strip()
    return "yes_no" if _AUX.match(q) or q.rstrip(".").lower().endswith("answer yes or no") else "open"


def session_counts(events: Path) -> dict:
    out = {k: 0 for k in KINDS} | {"errors": 0, "viewer_runs": 0, "image_reads": 0}
    ask_ids = set()
    for line in events.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            e = json.loads(line)
        except ValueError:
            continue
        content = (e.get("message") or {}).get("content")
        if not isinstance(content, list):
            continue
        for b in content:
            if e.get("type") == "assistant" and b.get("type") == "tool_use":
                name, args = b.get("name"), b.get("input") or {}
                if name == TOOL:
                    out[kind_of(args)] += 1
                    ask_ids.add(b.get("id"))
                elif name == "Bash" and "view_ct.py" in str(args.get("command") or "") and "--help" not in str(args.get("command")):
                    out["viewer_runs"] += 1
                elif name == "Read" and re.search(r"\.(png|jpe?g)$", str(args.get("file_path") or ""), re.I):
                    out["image_reads"] += 1
            elif e.get("type") == "user" and b.get("type") == "tool_result" and b.get("tool_use_id") in ask_ids:
                out["errors"] += int(bool(b.get("is_error")))
    out["calls"] = sum(out[k] for k in KINDS)
    return out


def latest_events(call_dir: Path) -> Path | None:
    attempts = sorted(call_dir.glob("attempt*"), key=lambda p: int(p.name.removeprefix("attempt") or 0))
    found = sorted(attempts[-1].glob("*/*/events.jsonl")) if attempts else []
    return found[-1] if found else None


def pass_counts(pass_dir: Path) -> dict:
    sessions = [c for c in (latest_events(d) for d in sorted((pass_dir / "transcripts").glob("*"))) if c]
    per = [session_counts(f) for f in sessions]
    calls = [p["calls"] for p in per]
    tot = {k: sum(p[k] for p in per) for k in (*KINDS, "errors", "viewer_runs", "image_reads", "calls")}
    n = len(per)
    return {
        "pass": pass_dir.name, "sessions": n,
        "mean_calls": round(sum(calls) / n, 2) if n else None,
        "median_calls": statistics.median(calls) if n else None,
        "max_calls": max(calls) if n else None,
        "calls_by_kind": {k: tot[k] for k in KINDS}, "errors": tot["errors"],
        "used": {"ask_ct": sum(c > 0 for c in calls), "viewer": sum(p["viewer_runs"] > 0 for p in per),
                 "images_read": sum(p["image_reads"] > 0 for p in per)},
    }


def run_passes(archive: Path, run_id: str | None = None) -> list[Path]:
    out = []
    for d in sorted(Path(archive).glob("iter-*")):
        if not PASS.match(d.name) or not (d / "transcripts").is_dir():
            continue
        if run_id:
            rec = next(iter(sorted((d / "receipts").glob("*.json"))), None)
            try:
                if rec is None or json.loads(rec.read_text()).get("run_id") != run_id:
                    continue
            except (OSError, ValueError):
                continue
        out.append(d)
    return sorted(out, key=lambda d: (int(PASS.match(d.name).group(1)), d.stat().st_mtime))


def latest_val(archive: Path, run_id: str | None) -> dict | None:
    vals = [d for d in run_passes(archive, run_id) if PASS.match(d.name).group(2) == "val"]
    return pass_counts(vals[-1]) if vals else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("archive")
    ap.add_argument("--run", default=None)
    ap.add_argument("--given", default="", help="what the arm offered, e.g. 'ask_ct,viewer' (recorded beside used)")
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    res = {"given": [g for g in a.given.split(",") if g], "passes": [pass_counts(d) for d in run_passes(Path(a.archive), a.run)]}
    text = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
