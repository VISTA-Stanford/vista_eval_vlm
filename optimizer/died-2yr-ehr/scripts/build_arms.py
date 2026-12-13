"""Build one record arm's patient folders (record_arms.py) from the mount archive, for one split, and check them.

    build  write <out>/patients/<id>/ for every patient in --split (default test): the arm's tables (whole or
           row-filtered), the text it cuts from notes, meta.json; plus the answer key (splits, pools, survival)
           so run.py reads the folder as it reads the full record's; and <out>/layers.jsonl (per patient, which
           of the arm's layers it has any data in, for scoring). No BigQuery: run it on the run VM.
    prompt print the per-patient prompt, prompt tag, allowed files and guide a session gets in this arm.
    scan   check an arm's folders: every file is on the arm's list, no parquet holds a column the archive table
           lacks, no note or registry file, every patient of the split has a folder; counts per file and per
           text kind. Exits 1 on any problem.

    TASK_DATA_DIR defaults to ~/data/died-2yr-ehr-v1_7-arm-<arm>.
    uv run --with duckdb==1.5.6 --with pyarrow python scripts/build_arms.py build --arm primary
    uv run --with duckdb==1.5.6 --with pyarrow python scripts/build_arms.py scan --arm primary

Prints counts only: never an id, a date, a row or a word of a note.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))

import record_arms as ra  # noqa: E402

MOUNT = Path("/mnt/su-vista-uscentral1/chaudhari_lab/phil")
MOUNT_DATA_DIR = Path(os.environ.get("TASK_MOUNT_DATA_DIR", MOUNT / "died-2yr-ehr-v1_7"))
ARCHIVE = MOUNT_DATA_DIR / "archive" / "tables"
SPLITS = ("train", "val", "test")


def out_dir(arm: str) -> Path:
    return Path(os.environ.get("TASK_DATA_DIR", Path.home() / "data" / f"died-2yr-ehr-v1_7-arm-{arm}"))


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def split_ids(split: str) -> list[str]:
    return [r["id"] for r in read_jsonl(MOUNT_DATA_DIR / "splits" / f"{split}.jsonl")]


def connect():
    import duckdb

    con = duckdb.connect()
    con.execute("SET memory_limit = '16GB'; SET threads = 4; SET preserve_insertion_order = false")
    return con


def cmd_build(args) -> int:
    import pyarrow.parquet as pq
    from build_data import copy_answer_key

    arm, out = args.arm, out_dir(args.arm)
    pdir = out / "patients"
    if pdir.exists():
        raise SystemExit(f"{pdir} exists: delete it to rebuild")
    ids = split_ids(args.split)
    cutoffs = {r["id"]: r["cutoff"] for r in read_jsonl(MOUNT_DATA_DIR / "cutoffs.jsonl")}
    copy_answer_key(MOUNT_DATA_DIR, out)
    con = connect()
    con.execute("CREATE TEMP TABLE ids (id VARCHAR)")
    con.executemany("INSERT INTO ids VALUES (?)", [(i,) for i in ids])
    for i in ids:
        (pdir / i).mkdir(parents=True)
        (pdir / i / "meta.json").write_text(json.dumps({"id": i, "cutoff": cutoffs[i]}) + "\n")
    # Tables: filter in DuckDB, write one parquet per patient with pyarrow (id last, as the rehydrate writes it).
    for t in ra.tables(arm):
        src = ARCHIVE / f"{t}.parquet"
        cols = [c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{src}')").fetchall()]
        keep = [c for c in cols if c != "id" and c not in ra.DROP_COLUMNS.get(t, ())] + ["id"]
        cond = ra.table_condition(arm, t)
        sql = (f"SELECT {', '.join(chr(34) + c + chr(34) for c in keep)} FROM read_parquet('{src}') "
               f"WHERE id IN (SELECT id FROM ids)" + (f" AND ({cond})" if cond else "") + " ORDER BY id")
        tbl = con.execute(sql).to_arrow_table()
        total = con.execute(f"SELECT count(*) FROM read_parquet('{src}') WHERE id IN (SELECT id FROM ids)").fetchone()[0]
        pids = tbl.column("id").to_pylist()
        start, n, npat = 0, len(pids), 0
        while start < n:
            end = start
            while end < n and pids[end] == pids[start]:
                end += 1
            pq.write_table(tbl.slice(start, end - start), pdir / pids[start] / f"{t}.parquet")
            start, npat = end, npat + 1
        print(f"{t}: kept {n:,} of {total:,} rows for this split ({npat} patients)", flush=True)
    # Text cut from notes: in memory, written only into patient folders.
    cutters = ra.texts(arm)
    if cutters:
        got: dict[tuple[str, str], list[str]] = defaultdict(list)
        notes_seen = Counter()
        cur = con.execute(
            "SELECT id, note_id, coalesce(CAST(note_datetime AS VARCHAR), CAST(note_date AS VARCHAR)), "
            "coalesce(order_type, ''), coalesce(note_class_concept_name, ''), coalesce(note_type, ''), note_text "
            f"FROM read_parquet('{ARCHIVE / 'note.parquet'}') WHERE id IN (SELECT id FROM ids) "
            "ORDER BY id, note_datetime, note_id")
        while batch := cur.fetchmany(5000):
            for pid, nid, when, ot, cls, nt, tx in batch:
                if not tx:
                    continue
                for fname, label, cut, _words in cutters:
                    kept = cut(ot, cls, nt, tx)
                    if kept:
                        got[(pid, fname)].append(f"===== {label} {nid} | {when} =====\n{kept}\n")
                        notes_seen[fname] += 1
        for (pid, fname), entries in got.items():
            (pdir / pid / fname).write_text("\n".join(entries), encoding="utf-8")
        for fname, *_ in cutters:
            npat = sum(1 for (p, f) in got if f == fname)
            print(f"{fname}: {notes_seen[fname]:,} notes cut, {npat} patients", flush=True)
    else:
        got = {}
    # Which of the arm's layers each patient has any data in, for scoring "patients with this arm's data". Beside
    # patients/, never staged. Birth year and sex (person) do not count: every patient has them.
    has = {i: [] for i in ids}
    for layer in ra.layers(arm):
        with_layer = {p for (p, f) in got if f in {x[0] for x in ra.LAYER_TEXTS[layer]}}
        for t, cond in ra.LAYER_TABLES[layer].items():
            if t == "person":
                continue
            if t == "measurement":  # a row with no value (an order only) is not data in the layer
                cond = f"({cond}) AND (value_as_number IS NOT NULL OR coalesce(length(value_source_value), 0) > 0)"
            with_layer |= {r[0] for r in con.execute(
                f"SELECT DISTINCT id FROM read_parquet('{ARCHIVE / (t + '.parquet')}') WHERE id IN (SELECT id FROM ids)"
                + (f" AND ({cond})" if cond else "")).fetchall()}
        for i in ids:
            if i in with_layer:
                has[i].append(layer)
        print(f"patients with any {layer} data: {sum(layer in v for v in has.values())} of {len(ids)}")
    (out / "layers.jsonl").write_text("".join(json.dumps({"id": i, "layers": has[i]}) + "\n" for i in ids))
    for p in pdir.rglob("*"):
        p.chmod(0o755 if p.is_dir() else 0o444)
    (out / "ARM").write_text(arm + "\n")
    print(f"built arm {arm}: {len(ids)} patients in {pdir}")
    return cmd_scan(args)


def cmd_scan(args) -> int:
    import pyarrow.parquet as pq

    arm, out = args.arm, out_dir(args.arm)
    pdir = out / "patients"
    allowed = ra.files(arm)
    ids = set(split_ids(args.split))
    folders = {p.name for p in pdir.iterdir()}
    bad = []
    if folders != ids:
        bad.append(f"folders vs split: {len(folders - ids)} extra, {len(ids - folders)} missing")
    files, stray, cols_bad = Counter(), Counter(), 0
    con = connect()
    archive_cols = {t: {c[0] for c in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{ARCHIVE / (t + '.parquet')}')").fetchall()}
                    for t in ra.tables(arm)}
    for d in pdir.iterdir():
        for f in d.iterdir():
            files[f.name] += 1
            if f.is_dir() or f.name not in allowed:
                stray[f.name] += 1
                continue
            if f.suffix == ".parquet":
                t = f.stem
                cols = set(pq.read_schema(f).names)
                if not cols <= archive_cols[t] or cols & set(ra.DROP_COLUMNS.get(t, ())):
                    cols_bad += 1
    for name, n in sorted(stray.items()):
        bad.append(f"{name} not on the arm's list ({n} folders)")
    if cols_bad:
        bad.append(f"{cols_bad} parquet files with a column that should not be there")
    for forbidden in ("notes.txt", "note.parquet", "condition_occurrence.parquet", "summary.txt"):
        if files.get(forbidden):
            bad.append(f"{forbidden} present in {files[forbidden]} folders")
    if any(n.startswith("registry_") for n in files):
        bad.append("registry file present")
    # Row filters held: no measurement row of a kind this arm does not take.
    if "measurement" in ra.tables(arm):
        kinds = {"primary": "value", "actions": "billing", "observations": "gene_result"}
        want = {kinds[layer] for layer in ra.layers(arm)}
        got = dict(con.execute(f"SELECT {ra.MEASUREMENT_KIND} AS k, count(*) FROM read_parquet('{pdir}/*/measurement.parquet') "
                               "GROUP BY 1").fetchall())
        print("measurement rows by kind:", {k: f"{v:,}" for k, v in sorted(got.items())})
        if set(got) - want:
            bad.append(f"measurement rows of kinds {sorted(set(got) - want)}")
    # Checks written apart from the build's own filters (record_arms), so a slip in a filter still fails here
    # (evaluator 2026-12-13: re-running the classifier proves nothing).
    # 1. No diagnosis name in any table's source JSON.
    for t in ra.tables(arm):
        src_cols = sorted(c for c in archive_cols[t] - set(ra.DROP_COLUMNS.get(t, ())) if c.endswith("_source_value"))
        for c in src_cols:
            n = con.execute(f"SELECT count(*) FROM read_parquet('{pdir}/*/{t}.parquet') WHERE json_valid({c}) "
                            f"AND json_extract_string({c}, '$.dx_name') IS NOT NULL").fetchone()[0] if files.get(f"{t}.parquet") else 0
            if n:
                bad.append(f"{n} {t} rows carry a diagnosis name ({c})")
    # 2. A fixed keyword list over the lab table's result rows (billing rows are orders, an action): radiation course
    #    records and interpretive rows never; gene test results only when the arm has observations.
    if files.get("measurement.parquet"):
        name = ("upper(coalesce(measurement_concept_name, '') || ' ' || coalesce(json_extract_string(measurement_source_value, "
                "'$.component_name'), '') || ' ' || coalesce(json_extract_string(measurement_source_value, '$.proc_name'), ''))")
        never = r"RAD ONC|\bARIA\b|INTERPRETATION|CASE REPORT|DETERIORATION INDEX|CYTOLOGY"
        gene = r"MUTATION|REARRANGEMENT|\bFISH\b|\bSTAMP\b|\bNGS\b|EGFR GENE|\bKRAS\b|\bBRAF\b|\bROS1\b"
        n_never = con.execute(f"SELECT count(*) FROM read_parquet('{pdir}/*/measurement.parquet') "
                              f"WHERE regexp_matches({name}, '{never}') "
                              "AND measurement_type_concept_name <> 'EHR billing record'").fetchone()[0]
        # a billed gene test (no result) is an order, which the actions layer has; a result row is not
        n_gene = con.execute(f"SELECT count(*) FROM read_parquet('{pdir}/*/measurement.parquet') "
                             f"WHERE regexp_matches({name}, '{gene}') AND NOT regexp_matches({name}, 'ALLERG') "  # fish allergen
                             "AND measurement_type_concept_name <> 'EHR billing record'").fetchone()[0]
        print(f"lab-table keyword check: radiation/interpretive rows {n_never:,}, gene-test result rows {n_gene:,}")
        if n_never:
            bad.append(f"{n_never} radiation-course or interpretive rows in the lab table")
        if n_gene and "observations" not in ra.layers(arm):
            bad.append(f"{n_gene} gene-test rows in an arm without observations")
    # 3. Observation rows are flowsheet entries (they carry a flowsheet id, a key the filter does not use).
    if files.get("observation.parquet"):
        n0 = con.execute(f"SELECT count(*) FROM read_parquet('{pdir}/*/observation.parquet') WHERE NOT list_contains("
                         "json_keys(observation_source_value), 'flo_meas_id')").fetchone()[0]
        if n0:
            bad.append(f"{n0} observation rows that are not flowsheet entries (no flowsheet id)")
    # 4. Cut text: no entry holds the header of the part that was cut away, at a line start.
    removed = {"pft_reports.txt": r"(?:PHYSICIAN )?INTERPRETATION|IMPRESSION|CONCLUSIONS?",
               "echo_measurements.txt": r"IMPRESSION|INTERPRETATION|SUMMARY|CONCLUSIONS?",
               "radiology_findings.txt": r"IMPRESSION|HISTORY|INDICATION|COMPARISON",
               "gene_results.txt": r"INTERPRETATION|COMMENTS?|DIAGNOSTIC COMMENTS?",
               "exam_sections.txt": r"ASSESSMENT(?: AND PLAN)?|PLAN|A/P|IMPRESSION",
               "gross_descriptions.txt": r"(?:FINAL )?DIAGNOSIS|MICROSCOPIC DESCRIPTION|COMMENTS?"}
    for fname, hdr in removed.items():
        if not files.get(fname):
            continue
        pat = re.compile(rf"^\s*(?:{hdr})\s*:", re.I | re.M)
        entries = hits = 0
        for d in pdir.iterdir():
            f = d / fname
            if f.exists():
                for e in re.split(r"(?m)^===== ", f.read_text(encoding="utf-8"))[1:]:
                    entries += 1
                    hits += bool(pat.search(e.split("\n", 1)[1] if "\n" in e else ""))
        print(f"{fname}: {hits} of {entries:,} entries hold a removed-section header at a line start")
        if hits > 0.01 * entries:  # a header word can open a findings line ("History of ..."): allow 1%
            bad.append(f"{fname}: {hits} of {entries} entries hold a removed-section header")
    print(f"scan arm {arm}: {len(folders)} folders; files per kind (folders holding it):")
    for name, n in sorted(files.items()):
        print(f"  {name}: {n}")
    print("PASS" if not bad else "FAIL: " + "; ".join(bad))
    return 1 if bad else 0


def cmd_prompt(args) -> int:
    """Print the per-patient prompt a session gets in this arm (ANSWER from the environment, probability by default),
    with placeholder paths, plus the arm's prompt tag, allowed files and guide: what the run session checks before
    spending (run.py print-prompt shows the optimizer's prompt, not this one)."""
    import types

    os.environ["RECORD_ARM"] = args.arm
    os.environ.setdefault("ANSWER", "probability")
    import agentic

    paths = types.SimpleNamespace(call="/call", program="/program")
    print(agentic.program_spec(forbidden=()).prompt(types.SimpleNamespace(payload={"id": "x"}), "label", paths, "pid"))
    print(f"\nprompt tag: {agentic.PROMPT_TAG}\nallowed files: {sorted(agentic.RECORD_FILES)}\nguide: {agentic.GUIDE_SRC.name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "scan"):
        p = sub.add_parser(name)
        p.add_argument("--arm", required=True, choices=list(ra.ARMS))
        p.add_argument("--split", default="test", choices=SPLITS)
    sub.add_parser("prompt").add_argument("--arm", required=True, choices=[*ra.ARMS, *ra.CT_ARMS])
    args = ap.parse_args()
    return {"build": cmd_build, "scan": cmd_scan, "prompt": cmd_prompt}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
