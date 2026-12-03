"""Paired bootstrap by patient between two died-2yr-ct probability VAL passes (spec
planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md: each ask_ct arm's best against the notes climb's
best, prob-r2 v4 0.772, and its seed, v0 0.682).

    ANSWER=probability python scripts/compare_arms.py --a <arm answers.json> --b <baseline answers.json> \
        [--name-a askct-viewer-v3 --name-b prob-r2-v4] [--out result.json]

Each input is a pass's answers.json (or the pass folder holding it). Only patients answered in both are used, so
the score is the task's own metric (mean of the 1- and 2-year AUROCs, adapters.TaskScorer) on the same people.
Patients are resampled with replacement 2,000 times; reports the difference a - b, its 95% interval and the share
of resamples where a is not above b. Prints counts and AUROCs only.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("ANSWER", "probability")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import adapters  # noqa: E402

N_BOOT, SEED = 2000, 0


def load(path: str) -> dict:
    p = Path(path)
    if p.is_dir():
        p = p / "answers.json"
    return json.loads(p.read_text(encoding="utf-8"))["answers"]


def metric(ids, gold: dict, ans: dict) -> float:
    return sum(adapters.auroc([(gold[i][field], adapters.prob(ans[i], key)) for i in ids])
               for key, field, _w in adapters.HORIZONS) / len(adapters.HORIZONS)


def compare(a: dict, b: dict, gold: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    ids = sorted(set(a) & set(b) & set(gold))
    if not ids:
        raise SystemExit("no patient answered in both")
    ma, mb = metric(ids, gold, a), metric(ids, gold, b)
    rng = random.Random(seed)
    diffs = []
    for _ in range(n_boot):
        s = [ids[rng.randrange(len(ids))] for _ in ids]
        diffs.append(metric(s, gold, a) - metric(s, gold, b))
    diffs.sort()
    return {"n": len(ids), "only_a": len(set(a) - set(b)), "only_b": len(set(b) - set(a)),
            "a": round(ma, 4), "b": round(mb, 4), "diff": round(ma - mb, 4),
            "ci95": [round(diffs[int(0.025 * n_boot)], 4), round(diffs[int(0.975 * n_boot) - 1], 4)],
            "share_a_not_above_b": round(sum(d <= 0 for d in diffs) / n_boot, 4),
            "resamples": n_boot, "seed": seed}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--name-a", default="a")
    ap.add_argument("--name-b", default="b")
    ap.add_argument("--split", default="val")
    ap.add_argument("--resamples", type=int, default=N_BOOT)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)
    gold = {r["id"]: r for r in adapters.read_split(args.split)}
    res = {"a_name": args.name_a, "b_name": args.name_b, **compare(load(args.a), load(args.b), gold, args.resamples)}
    print(f"{args.name_a} {res['a']:.4f} vs {args.name_b} {res['b']:.4f}: diff {res['diff']:+.4f} "
          f"[{res['ci95'][0]:+.4f}, {res['ci95'][1]:+.4f}] on {res['n']} patients; "
          f"a not above b in {res['share_a_not_above_b']:.1%} of resamples")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
