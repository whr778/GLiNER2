#!/bin/bash
# Install CAMeL into the bootstrapped venv, prove a real split, then train.
#
# camel-tools depends on torch. A plain upgrade would replace the cu128 wheel
# bootstrap just installed. --no-upgrade leaves that wheel, and the CUDA check
# below refuses to train if it is gone.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
fail() { echo "[camel] *** FATAL: $* ***" >&2; exit 1; }

echo "[camel] install camel-tools $(date -u)"
uv pip install --no-upgrade 'camel-tools>=1.5.2' || fail "camel-tools install"
./.venv/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || fail "CUDA unavailable after the camel-tools install"

echo "[camel] morphology data $(date -u)"
./.venv/bin/camel_data -i morphology-db-msa-r13 || fail "morphology db"
./.venv/bin/camel_data -i disambig-mle-calima-msa-r13 || fail "mle db"

echo "[camel] proof $(date -u)"
./.venv/bin/python - <<'PY' || fail "treatment not applied"
from gliner2.processing.word_splitter import resolve_word_splitter
toks = [t for t, _, _ in resolve_word_splitter("segmented:ar")("والشرطة", lower=False)]
print(f"[treatment-gate] preflight word_splitter=segmented:ar والشرطة -> {toks}", flush=True)
if toks != ["و", "الشرطة"]:
    raise SystemExit(1)
PY

exec bash tools/lambda/event_base_run.sh
