#!/bin/bash
# Bring a fresh Lambda GPU box from bare to "can run eval/training", and PROVE each step.
#
# THE cu128 TRAP, which TRAINING.md documents a fix for that does not work. The note says to
# pin `torch==2.11.0 --index-url .../cu128`, but `uv sync` has already installed a wheel that
# also calls itself `2.11.0` -- just `+cu130`. The requirement is satisfied, uv prints
# "Checked 1 package in 3ms", changes nothing, and `torch.cuda.is_available()` is False
# because the driver is 12.8. `--reinstall-package torch` is what actually swaps the wheel.
#
# FA2 IS PRE-FLIGHTED THROUGH THE REAL LOAD PATH, not `get_kernel`. A bare
# `get_kernel("kernels-community/flash-attn2")` now raises -- the API wants `version=` or
# `revision=` -- so it fails on a box where FA2 is perfectly healthy. What matters is what
# the encoder is BUILT with, and the model config reports the REQUEST, not the result.
#
#   CKPT=whr778/gliner2-eb16-rebuild-tr CFG=tools/train/config/base/eb16-rebuild-tr.yaml \
#     bash tools/lambda/bootstrap_box.sh
set -uo pipefail
export PATH="$HOME/.local/bin:$PATH"
CFG=${CFG:-}
CKPT=${CKPT:-}
fail() { echo "[bs] *** FATAL: $* ***" >&2; exit 1; }

# The uv installer, with a bounded retry: a fresh box's network can blip right after boot (2026-10-22, 15:30 UTC: 'Failed
# to connect to astral.sh port 443 after 12 ms' seconds after a clean clone, then 'uv: command not found', box terminated).
for attempt in 1 2 3 4 5 6; do
  command -v uv >/dev/null 2>&1 && break
  curl -LsSf https://astral.sh/uv/install.sh | sh && break
  echo "[bs] uv installer unreachable (attempt $attempt/6) -- retrying in 15 s"; sleep 15
done
command -v uv >/dev/null 2>&1 || fail "uv install (astral.sh unreachable after 6 attempts)"
export PATH="$HOME/.local/bin:$PATH"
cd ~/gliner2 || fail "no ~/gliner2"

echo "[bs] venv + sync $(date -u)"
# --clear: a dropped ssh leaves a half-written .venv, and the retry then dies on
# "a virtual environment already exists" (eb22d-epoch-read, 2026-10-27, box 9f717079).
uv venv --python 3.12 --clear || fail "uv venv"
# --extra segment: plain `uv sync` leaves camel-tools, underthesea and the other
# splitters uninstalled. eb25b-balanced died at the Arabic gate on 2026-12-20
# because والشرطة stayed one token. The torch reinstall below still pins cu128.
uv sync --extra segment || fail "uv sync --extra segment"

echo "[bs] torch cu128 $(date -u)"
uv pip install --reinstall-package torch "torch==2.11.0" \
   --index-url https://download.pytorch.org/whl/cu128 >/dev/null 2>&1 || fail "torch install"

# MULTI-GPU SXM BOXES: a 2x H100 SXM5 answered CUDA error 802 "system not yet initialized" right after boot (ddp-probe
# launch 2, 2026-10-20). On the next box nvidia-fabricmanager FAILED to start and CUDA worked anyway, so the cause was
# boot timing, not the fabric manager: what helps here is the wait below, which gives the driver time to initialize.
if [ "$(nvidia-smi -L | wc -l)" -gt 1 ] && systemctl list-unit-files nvidia-fabricmanager.service | grep -q fabricmanager; then
  systemctl is-active --quiet nvidia-fabricmanager || sudo systemctl start nvidia-fabricmanager
  for _ in $(seq 1 30); do systemctl is-active --quiet nvidia-fabricmanager && break; sleep 5; done
  echo "[bs] nvidia-fabricmanager: $(systemctl is-active nvidia-fabricmanager) ($(nvidia-smi -L | wc -l) GPUs)"
fi

# PROVE it, rather than trusting the installer's exit code.
./.venv/bin/python - <<'PY' || fail "CUDA is not available -- the cu128 swap did not take"
import sys, torch
print(f"[bs] torch {torch.__version__} | cuda {torch.cuda.is_available()} | built for {torch.version.cuda}")
if not torch.cuda.is_available():
    sys.exit(1)
print("[bs] device:", torch.cuda.get_device_name(0))
PY

# CAMeL does not download its databases on import. A missing morphology.db
# raises, and a missing camel-tools import leaves the word whole; both fail
# the treatment gate. Install the two MSA packages, then prove the three
# splits train.py itself refuses to train without.
echo "[bs] segmenter data $(date -u)"
./.venv/bin/camel_data -i morphology-db-msa-r13 || fail "camel morphology db"
./.venv/bin/camel_data -i disambig-mle-calima-msa-r13 || fail "camel mle db"
./.venv/bin/python - <<'PY' || fail "segmenter proof"
from gliner2.processing.word_splitter import resolve_word_splitter
split = resolve_word_splitter("segmented:*")
probes = [
    ("والشرطة", ["و", "الشرطة"]),
    ("thành phố Hồ Chí Minh", ["thành phố", "Hồ Chí Minh"]),
    ("मुंबई-पुणे", ["मुंबई", "-", "पुणे"]),
]
for text, want in probes:
    got = [tok for tok, _, _ in split(text, lower=False)]
    print(f"[bs] segmented:* {text} -> {got}", flush=True)
    if got != want:
        raise SystemExit(f"segmenter proof failed: {text} -> {got}, want {want}")
PY

export HF_TOKEN=$(cat ~/.hf_token)

# THE HUB TOKEN MUST BE PROVEN TO WRITE, HERE, BEFORE ANY GPU TIME IS SPENT.
# `whoami` is not the test and neither is `create_repo(exist_ok=True)`: on an existing repo
# that is a no-op which returns cleanly for a READ-ONLY token. The only honest probe is an
# upload, so this does one and deletes it.
#
# THE TRAP THIS EXISTS FOR, measured 2026-09-17 -- three token sources on one laptop, two
# able to write and the one huggingface_hub reaches for BY DEFAULT not able to:
#     env HF_TOKEN                 write OK
#     ~/.cache/huggingface/token   403 "you must use a write token"   <- the library default
#     ~/.huggingface/token         write OK
# A read-only token costs nothing until the run finishes and cannot publish -- i.e. it costs
# the whole run. An EMPTY one is worse: it surfaces as `Illegal header value b'Bearer '` from
# inside httpx, naming neither the token nor the cause, and on 2026-09-17 that message was
# the only symptom of a provision that had shipped no token at all.
echo "[bs] hub write pre-flight $(date -u)"
./.venv/bin/python - <<'PROBE' || fail "the HF token cannot WRITE -- the run could not publish"
import io, os, sys, uuid
from huggingface_hub import HfApi
tok = os.environ.get("HF_TOKEN", "").strip()
if not tok:
    print("[bs] HF_TOKEN is EMPTY"); sys.exit(1)
api = HfApi(token=tok)
repo = "whr778/gliner2-run-logs"
api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
# UNIQUE PER BOX. A fixed probe path makes two boxes bootstrapping against the same repo
# race: both upload `_write_probe.txt`, the first delete removes it, the second 404s and the
# gate reports "the HF token cannot WRITE" about a token that just wrote. That killed the
# absneg control arm on 2026-09-19 while its treatment arm, seconds behind, passed.
probe = f"_write_probe_{uuid.uuid4().hex}.txt"
api.upload_file(path_or_fileobj=io.BytesIO(b"bootstrap write probe\n"),
                path_in_repo=probe, repo_id=repo, repo_type="dataset")
api.delete_file(probe, repo, repo_type="dataset")
print(f"[bs] hub write OK as {api.whoami().get('name')}")
PROBE

if [ -n "$CFG" ]; then
  echo "[bs] data for $CFG $(date -u)"
  ./.venv/bin/python tools/data/restore_from_hf.py --config "$CFG" 2>&1 | tail -3 \
    || fail "data restore"
fi

if [ -n "$CKPT" ]; then
  echo "[bs] checkpoint $CKPT $(date -u)"
  DEST=$HOME/ckpt/$(basename "$CKPT")
  ./.venv/bin/python -c "
from huggingface_hub import snapshot_download
snapshot_download('$CKPT', local_dir='$DEST')" >/dev/null 2>&1 || fail "checkpoint download"
  echo "[bs] FA2 pre-flight through the REAL load path $(date -u)"
  GLINER2_STRICT_ATTN=1 ./.venv/bin/python - <<PY || fail "attention pre-flight"
import sys
from gliner2 import AutoExtractor
m = AutoExtractor.from_pretrained("$DEST")
got = m.encoder.config._attn_implementation
print(f"[bs] requested {m.config.attn_implementation} -> loaded {got}")
# Anything that is not an FA2 spelling means every later run is on a different backend than
# the numbers it will be compared against.
if "flash" not in got:
    sys.exit(1)
PY
fi
echo "[bs] READY $(date -u)"
