#!/usr/bin/env bash
# Item:      ask-ct-hillclimb
# Machine:   a 40 GB A100 box (phil-a100x1-04 unless another is free), LesionAgent's Qwen server parked
# Job:       run_askct_on_gpu.sh
# Quiet for: 3 hours (region features; a climb round)
# Readback:  /mnt/su-vista-uscentral1/chaudhari_lab/phil/planning/vista_eval_vlm/session/askct-gpu-readback.md
#
# Every GPU step of planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md, judged as it goes; stops on the first
# failure. Reruns skip finished steps (features, the check) and resume a stopped arm.
#   0. preflight: GPU free memory, Docker GPU access, Qwen3-8B in the Hugging Face cache, the mount, the Vertex login
#   1. region features for the task's 1,211 CTs, from their own NIfTI series, keyed by image_occurrence_id
#   2. images (task, reader, sidecar) via the arm's setup; the sidecar has no route out from an internal network
#   3. served = stored: the sidecar's P(Yes) on 200 VAL CTs x 15 held-out findings matches qa_scores within 0.01 AUROC
#   4. the two climbs, one after the other: ask_ct + viewer, then ask_ct only (VAL-200, $250 each, Vertex)
#   5. per arm: ask_ct calls by kind (given vs used), paired bootstrap of the best version against prob-r2 v4
#      (0.772) and the seed runs (prob-r1 0.682, prob-r2 0.730, the same program on the same 200 patients), the
#      sidecar's request counts, and the after-run audit
#
# Run detached on the GPU box (one line):
#   git -C ~/code/vista_eval_vlm fetch -q origin && git -C ~/code/vista_eval_vlm show origin/feat/ask-ct-died-2yr-ct:optimizer/died-2yr-ct/scripts/run_askct_on_gpu.sh > ~/run_askct.sh && setsid nohup bash ~/run_askct.sh > ~/run_askct.log 2>&1 < /dev/null &
#
# Settings (optional, same line): ARMS ("viewer only"), ONLY (one step number), MIN_FREE_GB (20), EXTRACT_BATCH (8),
# ASKCT_GPUS (all), ASKCT_HF_HOME (~/.cache/huggingface).
# Pass: the readback's status line says done and the log ends in "PASS: both arms done". The spec's stop
# conditions (readers barely call ask_ct; a round over budget) end it with "waiting on Phil".
set -uo pipefail

ARMS=${ARMS:-viewer only}
ONLY=${ONLY:-}
MIN_FREE_GB=${MIN_FREE_GB:-20}
EXTRACT_BATCH=${EXTRACT_BATCH:-8}
export ASKCT_GPUS=${ASKCT_GPUS:-all}
export ASKCT_HF_HOME=${ASKCT_HF_HOME:-$HOME/.cache/huggingface}
QA=/mnt/su-vista-uscentral1/chaudhari_lab/merlin/results/merlinonc_qwen_qa
PRIVATE=/mnt/su-vista-uscentral1/chaudhari_lab/phil/died-2yr-ct-v1_7-private
BASE=/mnt/su-vista-uscentral1/chaudhari_lab/phil/died-2yr-ct-v1_7-runs/phil-sllm-02/askct-baselines
READBACK=/mnt/su-vista-uscentral1/chaudhari_lab/phil/planning/vista_eval_vlm/session/askct-gpu-readback.md
OUT=/mnt/su-vista-uscentral1/chaudhari_lab/phil/died-2yr-ct-v1_7-runs/$(hostname)
FEATS=$QA/regions_died2yr
CHECK=$QA/askct_check
WORK=$HOME/askct
CONTRA_BRANCH=feat/ask-ct
export CONTRASTIVE_3D_ONC=$HOME/code/contrastive-3d-onc-askct
TASK_WT=$HOME/code/vista_eval_vlm-ask-ct-run
TASK_DIR=$TASK_WT/optimizer/died-2yr-ct
ENGINE_WT=$HOME/code/agentic-label-opt/.claude/worktrees/askct-engine
mkdir -p "$WORK" "$OUT"
LOG=$WORK/run_$(date +%Y%m%d_%H%M%S).log
exec > >(tee -a "$LOG") 2>&1

status() {  # the readback's first line, rewritten whole; the log follows it
    echo "== STATUS $1: $2 ($(date -u +%FT%TZ))"
    { printf 'Status: %s — %s\n\n' "$1" "$2"
      echo "Item: ask-ct-hillclimb   Machine: $(hostname)   Job: run_askct_on_gpu.sh   Log: $LOG"
      echo "Spec: planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md"
      echo; echo "Results: $OUT/askct-<arm>/ (report, run summary, askct_counts.json, compare_*.json, audit.txt)"
      echo "Check:   $CHECK/served_vs_stored.json"
      echo; echo '```'; grep -a '^== \|^CHECK\|^COMPARE\|^COUNTS\|^AUDIT\|^STOP' "$LOG" | tail -40; echo '```'
    } > "$WORK/readback.md" && cp "$WORK/readback.md" "$READBACK"
}
die() { echo "STOP: $*"; status failed "$*"; exit 1; }
hold() { echo "STOP: $*"; status "waiting on Phil" "$*"; exit 3; }
want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }
nonempty() { [ -s "$1" ] || die "missing or empty: $1"; }

echo "== ask_ct GPU run $(date -u +%FT%TZ) on $(hostname)"
status running "step 0: preflight"

# ---- 0. preflight
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader || die "no GPU"
FREE_MB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
[ "${FREE_MB:-0}" -ge $((MIN_FREE_GB * 1024)) ] || die "only ${FREE_MB} MB GPU memory free; need ${MIN_FREE_GB} GB (park the LesionAgent Qwen server)"
docker info >/dev/null 2>&1 || die "Docker is not running or this user cannot use it"
docker run --rm --gpus "$ASKCT_GPUS" --entrypoint nvidia-smi ubuntu:24.04 -L >/dev/null 2>&1 \
    || docker run --rm --gpus "$ASKCT_GPUS" ubuntu:24.04 nvidia-smi -L >/dev/null 2>&1 \
    || die "Docker cannot reach the GPU (nvidia-container-toolkit missing?)"
ls -d "$ASKCT_HF_HOME"/hub/models--Qwen--Qwen3-8B/snapshots/* >/dev/null 2>&1 || die "Qwen3-8B not in $ASKCT_HF_HOME (set ASKCT_HF_HOME)"
for f in "$QA/runs/stage2/connector.pt" "$QA/askct_bands/bands.json" "$QA/scores/qa_scores.parquet" \
         "$QA/regions/manifest.parquet" "$QA/labels.parquet" "$PRIVATE/askct_scans.parquet" "$PRIVATE/askct_keys.json" \
         "$BASE/prob-r1-v0.json" "$BASE/prob-r2-v0.json" "$BASE/prob-r2-v4.json"; do nonempty "$f"; done
[ -d "$QA/runs/stage2/lora" ] || die "no LoRA at $QA/runs/stage2/lora"
LOGIN=/home/optimizer/.config/gcloud/application_default_credentials.json
[ -f "$LOGIN" ] && [ ! -L "$LOGIN" ] || die "no optimizer login at $LOGIN (the climbs run on Vertex, spec R4)"
command -v uv >/dev/null || die "uv is not installed"

# The model code, at the pushed branch.
[ -d "$HOME/code/contrastive-3d-onc/.git" ] || die "no ~/code/contrastive-3d-onc clone"
git -C "$HOME/code/contrastive-3d-onc" fetch -q origin "$CONTRA_BRANCH" || die "cannot fetch contrastive-3d-onc $CONTRA_BRANCH"
if [ -d "$CONTRASTIVE_3D_ONC" ]; then
    [ -z "$(git -C "$CONTRASTIVE_3D_ONC" status --porcelain --untracked-files=no)" ] || die "$CONTRASTIVE_3D_ONC has uncommitted changes"
    git -C "$CONTRASTIVE_3D_ONC" checkout -q --detach "origin/$CONTRA_BRANCH" || die "checkout contrastive"
else
    git -C "$HOME/code/contrastive-3d-onc" worktree add -q --detach "$CONTRASTIVE_3D_ONC" "origin/$CONTRA_BRANCH" || die "worktree contrastive"
fi
echo "== contrastive-3d-onc $(git -C "$CONTRASTIVE_3D_ONC" rev-parse --short HEAD)"

# ---- 1. region features for the task's CTs
if want 1 && [ ! -s "$FEATS/extract_summary.json" ]; then
    status running "step 1: region features for 1,211 CTs (about an hour)"
    (cd "$CONTRASTIVE_3D_ONC" && uv sync -q) || die "uv sync (contrastive-3d-onc)"
    SRC=$WORK/src
    for r in MerlinOnc vista-ct; do
        git -C "$HOME/code/$r" fetch -q origin || die "cannot fetch $r"
        rm -rf "$SRC/$r" && mkdir -p "$SRC/$r" && git -C "$HOME/code/$r" archive origin/main | tar -x -C "$SRC/$r" || die "unpack $r"
    done
    (cd "$CONTRASTIVE_3D_ONC" && PYTHONPATH="$CONTRASTIVE_3D_ONC:$SRC/MerlinOnc:$SRC/vista-ct" .venv/bin/python -m contrastive_3d.vlm.extract_regions \
        --scans "$PRIVATE/askct_scans.parquet" --out "$FEATS" --batch-size "$EXTRACT_BATCH" --num-workers 12) || die "region extraction"
fi
nonempty "$FEATS/manifest.parquet"
N=$(uv run -q --no-project --with pandas --with pyarrow python -c "import pandas as pd;print(pd.read_parquet('$FEATS/manifest.parquet')['ct_id'].nunique())") || die "read manifest"
[ "$N" = 1211 ] || die "region features cover $N of 1,211 task CTs"
echo "CHECK region features: $N of 1211 CTs; $(cat "$FEATS/extract_summary.json" | tr -d '\n' | cut -c1-200)"

# ---- 2. images (via the first arm's setup, $0), then the sidecar's isolation
setup_arm() {  # $1 arm: check out task + engine at their pins, build images, pins, $0 dry run
    git -C "$HOME/code/vista_eval_vlm" fetch -q origin feat/ask-ct-died-2yr-ct || die "fetch vista_eval_vlm"
    git -C "$HOME/code/vista_eval_vlm" show origin/feat/ask-ct-died-2yr-ct:optimizer/died-2yr-ct/scripts/run_on_vm.sh > "$WORK/run_on_vm.sh" || die "fetch run_on_vm.sh"
    ASK_CT=$1 SETUP_ONLY=1 TASK_WT=$TASK_WT ENGINE_WT=$ENGINE_WT bash "$WORK/run_on_vm.sh" || die "setup for arm $1"
}
FIRST=${ARMS%% *}
status running "step 2: images and setup ($FIRST arm)"
setup_arm "$FIRST"
SIDECAR=$(cd "$TASK_DIR" && ASK_CT=$FIRST ANSWER=probability python3 -c "import config;print(config.SIDECAR_IMAGE_TAG)") || die "sidecar tag"
docker image inspect "$SIDECAR" >/dev/null 2>&1 || die "sidecar image $SIDECAR not built"
# A container on an --internal network must not reach the internet (the engine puts the sidecar on exactly that).
NET=askct-probe-$$
docker network create --internal "$NET" >/dev/null || die "create probe network"
docker run --rm --network "$NET" --entrypoint python "$SIDECAR" -c "
import socket,sys
for h,p in (('8.8.8.8',53),('142.250.0.0',443),('storage.googleapis.com',443)):
    try: socket.create_connection((h,p),timeout=5); sys.exit('reached '+h)
    except OSError: pass
print('no route out')" > "$WORK/probe.txt" 2>&1; rc=$?
docker network rm "$NET" >/dev/null 2>&1
[ "$rc" = 0 ] && grep -q "no route out" "$WORK/probe.txt" || die "sidecar image reached the internet from an internal network: $(tail -1 "$WORK/probe.txt")"
echo "CHECK sidecar on an internal network: no route out"

# ---- 3. served = stored
if want 3 && ! grep -q '"passes": true' "$CHECK/served_vs_stored.json" 2>/dev/null; then
    status running "step 3: served vs stored P(Yes) on 200 VAL CTs"
    mkdir -p "$CHECK"
    C=askct-check-$$
    docker run -d --rm --name "$C" --network none --gpus "$ASKCT_GPUS" --shm-size 2g --user "$(id -u):$(id -g)" \
        -v "$QA/runs/stage2:/model:ro" -v "$QA/regions:/features:ro" -v "$QA/askct_bands:/bands:ro" \
        -v "$ASKCT_HF_HOME:/hf:ro" -v "$QA:$QA:ro" -v "$CHECK:/log:rw" \
        "$SIDECAR" run --run /model --features /features --bands /bands/bands.json --log /log/check_requests.jsonl >/dev/null \
        || die "start check sidecar"
    for _ in $(seq 180); do docker exec "$C" python -m contrastive_3d.vlm.serve health 2>/dev/null && break; sleep 5; done
    docker exec "$C" python -m contrastive_3d.vlm.serve health || { docker logs "$C" 2>&1 | tail -5; docker rm -f "$C" >/dev/null; die "check sidecar never became ready"; }
    docker exec "$C" python -m contrastive_3d.vlm.serve check --url http://127.0.0.1:8080 --root "$QA" --n 200 --seed 0 \
        --out /log/served_vs_stored.json | grep -a '^CHECK'; rc=${PIPESTATUS[0]}
    docker rm -f "$C" >/dev/null
    [ "$rc" = 0 ] || die "served P(Yes) does not match the stored scores (see $CHECK/served_vs_stored.json)"
fi
echo "CHECK served = stored: $(python3 -c "import json;d=json.load(open('$CHECK/served_vs_stored.json'));print({k:d[k] for k in ('cts','rows','max_abs_auroc_diff','passes')})")"

# ---- 4 + 5. the climbs, one after the other, each judged
summarize_arm() {  # $1 arm
    local arm=$1 res=$OUT/askct-$1 wd=$HOME/.cache/alo-tasks/died-2yr-ct-askct-$1
    local given="ask_ct"; [ "$arm" = viewer ] && given="ask_ct,viewer"
    mkdir -p "$res"
    alo() { (cd "$TASK_DIR" && ASK_CT=$arm ANSWER=probability TASK_WORKDIR=$wd uv run -q --project "$ENGINE_WT" python "$@"); }
    alo askct_counts.py "$wd/program-outputs/archive" --run "askct-$arm" --given "$given" --out "$res/askct_counts.json" \
        | sed 's/^/COUNTS '"$arm"': /' | tail -3
    local best
    best=$(python3 -c "
import json,glob
s=json.load(open('$wd/private/runs/askct-$arm/run_summary.json'))
rows=[(r['iter'],r['tag'],r.get('auroc')) for r in s['iters'] if r.get('auroc') is not None]
rows+=[(0,g['tag'],g['metric']) for g in s.get('regrades',[]) if g['tag']=='program-v0']
it,tag,_=max(rows,key=lambda r:r[2])
pat='iter-1-val-[0-9a-f]*' if tag=='program-v0' else 'iter-%d-val-%s-*'%(it,tag)
print(sorted(glob.glob('$wd/program-outputs/archive/'+pat))[-1], tag)") || die "find arm $arm's best pass"
    set -- $best
    for b in prob-r2-v4 prob-r2-v0 prob-r1-v0; do
        alo scripts/compare_arms.py --a "$1" --b "$BASE/$b.json" --name-a "askct-$arm-$2" --name-b "$b" \
            --out "$res/compare_$b.json" | sed 's/^/COMPARE /' | tail -1
    done
    python3 -c "
import json,collections
c=collections.Counter();ok=collections.Counter()
for l in open('$QA/askct_logs/died-2yr-ct-askct-$arm/requests.jsonl'):
    r=json.loads(l)
    if 'kind' in r: c[r['kind']]+=1; ok[r['kind']]+=bool(r.get('ok'))
print('COUNTS '+'$arm'+' sidecar requests by kind', dict(c), 'ok', dict(ok))" 2>&1 | tail -1
    python3 "$ENGINE_WT/scripts/audit_vertex_run.py" "$wd" --route vertex > "$res/audit.txt" 2>&1; local rc=$?
    echo "AUDIT $arm: exit $rc ($(tail -1 "$res/audit.txt"))"
    [ "$rc" = 0 ] || die "after-run audit for arm $arm did not pass (exit $rc): $res/audit.txt"
}

if want 4; then
    for arm in $ARMS; do
        [ "$arm" = "$FIRST" ] || { status running "step 4: setup ($arm arm)"; setup_arm "$arm"; }
        status running "step 4: climb ask_ct $arm (VAL-200, up to \$250)"
        wd=$HOME/.cache/alo-tasks/died-2yr-ct-askct-$arm
        bash "$TASK_DIR/scripts/prune_staged_ct.sh" "$wd" --watch 600 "$wd/askct-$arm-run.log" > "$WORK/prune-$arm.log" 2>&1 &
        PRUNE=$!
        ASK_CT=$arm TASK_WT=$TASK_WT ENGINE_WT=$ENGINE_WT START=seed bash "$WORK/run_on_vm.sh" --loop > "$wd/askct-$arm-run.log" 2>&1
        rc=$?
        kill "$PRUNE" 2>/dev/null; bash "$TASK_DIR/scripts/prune_staged_ct.sh" "$wd" >> "$WORK/prune-$arm.log" 2>&1
        tail -3 "$wd/askct-$arm-run.log" | sed 's/^/== arm '"$arm"': /'
        if [ "$rc" != 0 ]; then
            grep -q "STOPPED (run_over_budget)" "$wd/last-pass.log" || {
                grep -q "STOPPED (askct_unused)" "$wd/last-pass.log" && hold "arm $arm: readers barely call ask_ct (spec: stop and come back)"
                grep -q "STOPPED (round_over_budget)" "$wd/last-pass.log" && hold "arm $arm: a round went over \$50 (stop and ask)"
                die "arm $arm stopped (exit $rc); see $wd/askct-$arm-run.log"
            }
        fi
        summarize_arm "$arm"
    done
fi
status done "both arms climbed and judged; numbers above, files under $OUT/askct-<arm>/"
echo "PASS: both arms done"
