"""Every decision for the died-2yr-ct task, in one place: predict vista_bench's ``died_any_cause_1_yr`` and
``died_any_cause_2_yr`` (two forced yes/no answers, one session) from the patient's CT alone, one sealed Claude Code
session per patient.

Lines marked ``DECIDE`` were settled in the /new-labeling-task interview (Phil, 2026-10-20); TASK_NOTES.md
has each answer and why.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# --------------------------------------------------------------------------------------------------
# Where the engine is. The engine checks that it runs from a git checkout that contains ENGINE_PIN.
# --------------------------------------------------------------------------------------------------
#: A checkout of agentic-label-opt main at ENGINE_PIN (shared with died-2yr-ehr).
_ENGINE_WT = "askct-engine" if os.environ.get("ASK_CT") else "mortality-engine"  # the ask_ct arms' engine: ASKCT_ENGINE_PIN
ENGINE_ROOT = Path(os.environ.get("AGENTIC_LABEL_OPT") or Path.home() / "code" / "agentic-label-opt" / ".claude" / "worktrees" / _ENGINE_WT).resolve()
if not (ENGINE_ROOT / "engine" / "driver.py").is_file():
    raise SystemExit(f"no engine at {ENGINE_ROOT}: set AGENTIC_LABEL_OPT to your agentic-label-opt checkout")
#: The full 40-character engine commit this task was built and tested against
#: (``git -C $AGENTIC_LABEL_OPT rev-parse HEAD``). Bump it on purpose, after re-running the dry run.
ENGINE_PIN = "bb216c2489ff63bebd8ad3f1acdcb9f969bb0e2f"  # DECIDE (feat/vertex-login-plus-seat-pause, as died-2yr-ehr: main's Vertex optimizer-login route, after-run audit and background-traffic-off merged with fix/seat-limit-pause's seat-limit pause, search-answer fixes and the before-pass hook the probability stop rules use, 2026-11-10)
#: The ask_ct arms (ASK_CT set) run on the engine that adds per-run MCP servers and sidecars: feat/run-mcp-sidecar,
#: branched off ENGINE_PIN above (2026-12-03). Every other run keeps ENGINE_PIN.
ASKCT_ENGINE_PIN = "4122bab16167e64548fb9c9a057bd63c6f6f783b"  # DECIDE
if os.environ.get("ASK_CT"):
    ENGINE_PIN = ASKCT_ENGINE_PIN
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

# --------------------------------------------------------------------------------------------------
# The task
# --------------------------------------------------------------------------------------------------
TASK_NAME = "died-2yr-ct"  # DECIDE: short, lowercase, dashes; names the work folder and images
#: The gold: vista_bench v1.7 died_any_cause_2_yr (``label``: 1 died, 0 alive at 2 years; -1, too little follow-up,
#: dropped) and died_any_cause_1_yr (``label_1yr``, same patient and scan; scripts/build_data.py horizons). The program
#: answers yes or no for each horizon (work package 2, Phil 2026-10-27: forced answers, scored like the VLMs).
LABELS = (0, 1)  # DECIDE
#: The two questions: (answer key in output.json, gold field in splits/*.jsonl, words in the prompt).
HORIZONS = (("died_within_1_year", "label_1yr", "1 year"), ("died_within_2_years", "label", "2 years"))
#: What each patient's session answers. "yesno" (the default: two forced answers, balanced accuracy, every run from
#: 2026-10-27 to 2026-11-10) or "probability": a 0-100 chance of death at each horizon plus the 3-5 things in the scan
#: that moved it most, scored by AUROC averaged over the two horizons (Phil 2026-11-10, spec
#: planning/vista_eval_vlm/2026-11-10-ct-agent-probability-climbs.md; copies died-2yr-ehr's probability mode).
#: Chooses the seed, the optimizer's brief and instructions, the scorer, the default work folder, the rounds, the
#: stop rules and the TRAIN schedule below.
ANSWER = os.environ.get("ANSWER", "yesno")  # DECIDE
if ANSWER not in ("yesno", "probability"):
    raise SystemExit(f"ANSWER must be yesno or probability, not {ANSWER!r}")
PROBABILITY = ANSWER == "probability"
#: Built by scripts/build_data.py: splits/{train,val,test}.jsonl ({"id", "label", "label_1yr"}), pools.json (the fixed
#: TRAIN and VAL pools) and patients/<id>/{ct.npz, meta.json}. On the shared mount (inside the secure
#: environment): the VM's disk has too little room for the volumes.
#: The optimizer never sees this folder. It sees TRAIN only through its mistakes, and VAL only as a score.
DATA_DIR = Path(os.environ.get("TASK_DATA_DIR", "/mnt/su-vista-uscentral1/chaudhari_lab/phil/died-2yr-ct-v1_7"))
#: The id -> person_id and NIfTI map: never mounted, listed in the forbidden set.
ID_MAP_DIR = Path("/mnt/su-vista-uscentral1/chaudhari_lab/phil/died-2yr-ct-v1_7-private")
PROGRAM_MODE = os.environ.get("PROGRAM_MODE", "agentic")  # DECIDE: Phil 2026-10-20
AGENTIC = PROGRAM_MODE == "agentic"

#: The ask_ct arms (spec planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md): each reader may ask the
#: MerlinOnc+Qwen CT QA model about its own CT through one MCP tool. "" (off, the default: every earlier run,
#: byte-identical), "viewer" (ask_ct plus the slice viewer and the CT volume) or "only" (ask_ct, no CT volume, no
#: viewer). Probability mode only; the viewer-only climb is the stored notes climb prob-r2 (Phil 2026-12-03, R2).
ASK_CT = os.environ.get("ASK_CT", "")  # DECIDE
if ASK_CT not in ("", "viewer", "only"):
    raise SystemExit(f"ASK_CT must be empty, viewer or only, not {ASK_CT!r}")
ASKCT = bool(ASK_CT)
if ASKCT and not (AGENTIC and PROBABILITY):
    raise SystemExit("the ask_ct arms are probability-mode agentic runs: set ANSWER=probability")

#: The labeling program the optimizer starts from (program-v0), and the files it may edit.
#: The seed is the single-CT VLM question only, plus a slice viewer in tools/ (Phil 2026-10-20). Probability: the
#: probability-era seed (74c5507^) with the 1-year horizon added, same viewer (Phil 2026-11-10).
SEED_PROGRAM_DIR = HERE / (("program_agentic_probability" if PROBABILITY else "program_agentic") if AGENTIC else "program")
EDITABLE_FILES = ("instructions.md", "tools") if AGENTIC else ("label.py",)  # DECIDE: what the optimizer may change
CONTRACT_FILES: tuple[str, ...] = ()  # files shipped with the program that it must never change
if ASKCT:
    #: The probability seed plus one paragraph on ask_ct; "only" has no viewer, so nothing in tools/ to edit. The band
    #: table is information for the reader that the optimizer may not change (ask_ct is fixed, Phil 2026-12-03 R2).
    SEED_PROGRAM_DIR = HERE / f"program_agentic_askct_{ASK_CT}"
    EDITABLE_FILES = ("instructions.md", "tools") if ASK_CT == "viewer" else ("instructions.md",)
    CONTRACT_FILES = ("ask_ct_bands.md",)
#: The optimizer's task brief (prompts: docs/guide/prompts.md).
TASK_BRIEF = HERE / "context" / (("task_agentic_probability.md" if PROBABILITY else "task_agentic.md") if AGENTIC else "task.md")
#: Appended to the brief in an ask_ct arm: what the tool is, that it is fixed, and how to read its calls.
ASKCT_BRIEF = HERE / "context" / f"askct_{ASK_CT}.md" if ASKCT else None
#: The optimizer's standing instructions (its system prompt), one per answer type.
OPTIMIZER_INSTRUCTIONS = HERE / "prompts" / ("optimizer_instructions_probability.md" if PROBABILITY else "optimizer_instructions.md")

#: agentic only: the model each patient's session runs on, how many run at once, and each one's cap.
PROGRAM_MODEL = os.environ.get("PROGRAM_MODEL", "claude-sonnet-5-5")  # DECIDE: pinned id, Phil 2026-10-20
#: The Squid network gate stalls above about 2 concurrent sessions on phil-sllm-01 (recurrence run, 10-19).
PROGRAM_MAX_CONCURRENT = int(os.environ.get("PROGRAM_MAX_CONCURRENT", "2"))
#: $0.50 a patient, one session for both horizons (Phil 2026-10-27, eval-set spec). Cost check 10-20 (one horizon,
#: probability): $0.05 a patient for the seed, $0.10-0.15 for a first optimized version.
PROGRAM_CALL_BUDGET_USD = float(os.environ.get("PROGRAM_CALL_BUDGET_USD", "0.50"))
PROGRAM_CALL_TIMEOUT_SECONDS = 900

# --------------------------------------------------------------------------------------------------
# The metric: one number, higher is better. adapters.TaskScorer computes it.
# --------------------------------------------------------------------------------------------------
#: Balanced accuracy at each horizon, averaged over the two: forced answers, macro balanced accuracy, as the
#: eval set scores every model (spec planning/vista_eval_vlm/2026-10-26-vlm-agent-eval-set.md, Decided: Score).
#: The finished run `first` (VAL AUROC 0.776, 2026-10-25) scored a probability by AUROC; it stays as history.
#: Probability: AUROC at each horizon, averaged over the two (Phil 2026-11-10).
METRIC_NAME = "auroc" if PROBABILITY else "balanced_accuracy"  # DECIDE

# --------------------------------------------------------------------------------------------------
# The optimizer
# --------------------------------------------------------------------------------------------------
OPTIMIZER_MODEL = os.environ.get("OPTIMIZER_MODEL", "claude-opus-5-5")  # DECIDE: Phil 2026-10-20
ITERATIONS = int(os.environ.get("ITERATIONS", "10" if PROBABILITY else "5"))  # DECIDE (probability: Phil 2026-11-10)
#: Stop the run once this many rounds in a row set no new best VAL score (the seed's zero-shot VAL counts as the
#: first best). Enforced by run.py before the next pass, so a resume counts the same rounds. 0 = off (the yes/no
#: default: those runs stopped by hand). Probability: 2 (Phil 2026-11-10, as died-2yr-ehr).
STOP_AFTER_ROUNDS_WITHOUT_BEST = int(os.environ.get("STOP_AFTER_ROUNDS_WITHOUT_BEST", "2" if PROBABILITY else "0"))  # DECIDE
#: Dollar stops, enforced by run.py before each pass (0 = off; the yes/no runs were watched by hand). The run total
#: counts every patient session this run id paid for (the receipts) plus OPTIMIZER_SESSION_BUDGET_USD for each round
#: started (an upper bound for the optimizer). A round = its TRAIN and VAL passes' patient sessions. Probability:
#: stop past $200 a run or after a round over $50 (Phil 2026-11-10, spec).
RUN_BUDGET_USD = float(os.environ.get("RUN_BUDGET_USD", "250" if ASKCT else "200" if PROBABILITY else "0"))  # DECIDE (ask_ct arms: $250 each, Phil 2026-12-03 R2)
ROUND_BUDGET_USD = float(os.environ.get("ROUND_BUDGET_USD", "50" if PROBABILITY else "0"))  # DECIDE
OPTIMIZER_SESSION_BUDGET_USD = float(os.environ.get("OPTIMIZER_SESSION_BUDGET_USD", "3.0"))  # DECIDE
#: Claude Code --effort: at the default a Sonnet optimizer quit in 4-6 turns on recurrence (10-19).
OPTIMIZER_EFFORT = os.environ.get("OPTIMIZER_EFFORT", "high")  # DECIDE: Phil 2026-10-20
OPTIMIZER_TIMEOUT_SECONDS = 2700
#: The optimizer reads TRAIN patients' CTs, so it never searches itself (Phil 2026-10-22): it asks the engine's search
#: proxy, a separate sealed session that sees only the request and the findings file and refuses anything
#: patient-specific. Spec planning/agentic-label-opt/2026-10-22-search-proxy.md.
OPTIMIZER_WEB_SEARCH = False  # DECIDE
SEARCH_PROXY = True  # DECIDE
SEARCH_REQUESTS_PER_ROUND = 1000 if PROBABILITY else 6  # DECIDE: probability as died-2yr-ehr, no practical cap (spec 2026-11-10)
#: Pass ``attempting_step_back: true`` in the change note to try a big change that is undone if VAL drops
#: by more than this. 0.0 means any drop.
STEP_BACK_REVERT_TOLERANCE = 0.0
TOKEN_BUDGET: int | None = None

# --------------------------------------------------------------------------------------------------
# Which examples each iteration sees (docs/reference/engine-internals.md, "Data schedule").
# --------------------------------------------------------------------------------------------------
#: The pools are fixed by build_data.py: 400 TRAIN and 200 VAL patients at the natural death rate.
#: VAL 200 puts AUROC noise at about +-0.035 (Phil 2026-10-20); balanced accuracy at about +-0.04. Stop and ask before an iteration
#: projected over $100 (Phil 2026-10-20).
#: TRAIN 100 every round, not a growing schedule: VAL is most of each round's cost, so a bigger TRAIN costs little and
#: gives the optimizer more cases to learn from. The chosen version is then scored once on all 811 VAL patients
#: (`run.py score-val`) for the reported number (Phil 2026-10-28).
SCHEDULE: dict | None = {"train_size": "constant(100)", "val_size": "constant(200)"}  # DECIDE
if PROBABILITY:  # TRAIN 100, 133, 167, ... 400 at round 10; VAL the same 200 (Phil 2026-11-10, as died-2yr-ehr)
    SCHEDULE = {"train_size": "linear(100, 400, over=10)", "val_size": "constant(200)"}
if os.environ.get("TASK_SCHEDULE"):  # the same, as JSON, for one run: handy for a cheap live check
    import json as _json

    SCHEDULE = _json.loads(os.environ["TASK_SCHEDULE"])

# --------------------------------------------------------------------------------------------------
# Where everything a run writes goes. Outside the repo, so nothing a run writes is ever committed.
# --------------------------------------------------------------------------------------------------
#: Its own folder for the yes/no version: the old folder (alo-tasks/<task>) holds the probability-era runs and its
#: program-v0 is the probability seed, so reusing it would start a new run from the wrong instructions (2026-10-28).
#: Probability runs get their own folder too (died-2yr-ct-prob): the old folder's program-v0 is the one-horizon seed.
_DEFAULT_WORKDIR = f"{TASK_NAME}-askct-{ASK_CT}" if ASKCT else f"{TASK_NAME}-prob" if PROBABILITY else f"{TASK_NAME}-yesno"
WORKDIR = Path(os.environ.get("TASK_WORKDIR", Path.home() / ".cache" / "alo-tasks" / _DEFAULT_WORKDIR)).resolve()

# --------------------------------------------------------------------------------------------------
# Sealing: which model route and which images. docs/guide/decisions.md, "Which models it can use".
# --------------------------------------------------------------------------------------------------
#: The optimizer runs in a container that cannot see your Claude Code login, so it needs its own token.
#: `claude setup-token` mints a one-year token on the account you sign into (Pro, Max, Team or Enterprise):
#: your existing seat, not a new account or an API key. Pick your organization's account at the browser
#: login. run.py reads the token from TOKEN_ENV_NAME, else from TOKEN_FILE (keep it mode 600).
#: `run.py check-token` tests it alone before you spend anything. docs/guide/decisions.md, "The Claude token".
TOKEN_ENV_NAME = "CLAUDE_CODE_OAUTH_TOKEN"
TOKEN_FILE = Path(os.environ.get("ALO_TOKEN_FILE", Path.home() / ".config" / "alo" / "oauth_token"))
#: The Claude Code version baked into the optimizer image; its tag must name it.
CLAUDE_CODE_VERSION = "2.1.307"  # Vertex global verified on this version 2026-10-21 (the run `first` used 2.1.295)
OPTIMIZER_IMAGE_TAG = f"alo-{TASK_NAME}-optimizer:{CLAUDE_CODE_VERSION}"
WORKER_IMAGE_TAG = f"alo-{TASK_NAME}-worker:3.11.0"
#: The route, one setting for the optimizer, the patient sessions and the search sessions (engine isolation.route).
#: The seat ("anthropic", the token above) is the default. ALO_ROUTE=vertex runs one run on Vertex. Vertex bills
#: the GCP project, not the seat, and reaches Google's API addresses, not api.anthropic.com, so it neither spends
#: the seat's session limit nor shares the Cloud NAT's 64 ports (Phil 2026-10-21). No service account can be made,
#: so on Vertex every session holds the machine's `optimizer` login (engine OPTIMIZER_LOGIN, the file crc and
#: rad-eval mount) and runs as its owner. That login can read the BigQuery labels: the network block (only the
#: Vertex model endpoint and Google sign-in) is the guard, and the cost check runs the engine's after-run audit
#: (scripts/audit_vertex_run.py) as the evidence (Phil 2026-10-28).
#: Both routes are approved for this de-identified data, CT slice images included (Phil 2026-10-17, 10-20, 10-22).
from isolation.route import OPTIMIZER_LOGIN, Route, route_name  # noqa: E402  (the engine is on sys.path above)

ROUTE = Route(route_name("anthropic"), vertex_project="som-nero-plevriti-deidbdf",
              vertex_region="global",  # Claude 5.5 is served on global only in this project (probed 2026-10-17)
              token_env_name=TOKEN_ENV_NAME, vertex_credential=OPTIMIZER_LOGIN)  # DECIDE
#: Patient data: turns on the engine's patient-data guards (fail-closed run store, Vertex only).
PATIENT_DATA = False  # DECIDE: de-identified, approved for the subscription route (Phil 2026-10-17, 10-20)

# --------------------------------------------------------------------------------------------------
# ask_ct (ASK_CT set): the model sidecar and the readers' MCP server. Spec 2026-12-03 (Decided list).
# --------------------------------------------------------------------------------------------------
#: The readers' tool, as Claude Code names an MCP tool: mcp__<server>__<tool>.
ASKCT_TOOL = "mcp__askct__ask_ct"
ASKCT_MAX_CALLS = 40  # DECIDE: up to 40 ask_ct calls per session (Phil 2026-12-03 R2)
#: Readers run on the optimizer's image plus the MCP server (docker/reader-askct.Dockerfile), so the optimizer's
#: setup is the notes climb's, unchanged.
READER_IMAGE_TAG = f"alo-{TASK_NAME}-reader-askct:{CLAUDE_CODE_VERSION}"
#: The sidecar: contrastive-3d-onc docker/askct-sidecar.Dockerfile (feat/ask-ct), built from that checkout.
SIDECAR_IMAGE_TAG = "alo-askct-sidecar:1.0.0"
CONTRASTIVE_ROOT = Path(os.environ.get("CONTRASTIVE_3D_ONC", Path.home() / "code" / "contrastive-3d-onc" / ".claude" / "worktrees" / "ask-ct"))
_QA = Path("/mnt/su-vista-uscentral1/chaudhari_lab/merlin/results/merlinonc_qwen_qa")
#: The 100K-pass model (connector.pt + lora/), the task CTs' own region features (keyed by image occurrence id,
#: contrastive_3d/vlm/extract_regions.py --scans <private>/askct_scans.parquet) and the band table (bands.py).
ASKCT_MODEL_DIR = Path(os.environ.get("ASKCT_MODEL_DIR", _QA / "runs" / "stage2"))
ASKCT_FEATURES = Path(os.environ.get("ASKCT_FEATURES", _QA / "regions_died2yr"))
ASKCT_BANDS = Path(os.environ.get("ASKCT_BANDS", _QA / "askct_bands"))
#: The Hugging Face cache holding Qwen/Qwen3-8B on the GPU box (the sidecar runs offline).
ASKCT_HF_HOME = Path(os.environ.get("ASKCT_HF_HOME", Path.home() / ".cache" / "huggingface"))
ASKCT_GPUS = os.environ.get("ASKCT_GPUS", "all")
#: task id -> key (the CT's image occurrence id, Phil 2026-12-03 R4), written by scripts/build_data.py askct into the
#: private folder, which readers never see; each call folder gets its own key only.
ASKCT_KEYS = ID_MAP_DIR / "askct_keys.json"
#: Stop and come back (spec): after a VAL pass whose readers averaged fewer calls a session than this.
ASKCT_MIN_MEAN_CALLS = 0.5
#: The sidecar's counts-only request log (time, kind, finding name, ok, ms; never a key or text), on the mount.
ASKCT_LOG_DIR = Path(os.environ.get("ASKCT_LOG_DIR", _QA / "askct_logs" / WORKDIR.name))
