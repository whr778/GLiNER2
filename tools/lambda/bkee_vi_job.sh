#!/bin/bash
# Install underthesea into the bootstrapped venv, prove a real split, then train.
#
# The base install does not depend on torch. --no-upgrade leaves the cu128
# wheel bootstrap just installed, and the CUDA check refuses to train if it
# is gone. uv sync does not install the segment extra.
set -uo pipefail
cd ~/gliner2
export PATH="$HOME/.local/bin:$PATH"
fail() { echo "[vi] *** FATAL: $* ***" >&2; exit 1; }

echo "[vi] install underthesea $(date -u)"
uv pip install --no-upgrade 'underthesea>=6.8' || fail "underthesea install"
./.venv/bin/python -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' \
  || fail "CUDA unavailable after the underthesea install"

echo "[vi] proof $(date -u)"
./.venv/bin/python - <<'PY' || fail "treatment not applied"
from gliner2.processing.word_splitter import resolve_word_splitter
text = "thành phố Hồ Chí Minh"
toks = [t for t, _, _ in resolve_word_splitter("segmented:vi")(text, lower=False)]
print(f"[treatment-gate] preflight word_splitter=segmented:vi {text} -> {toks}", flush=True)
if toks != ["thành phố", "Hồ Chí Minh"]:
    raise SystemExit(1)
PY

exec bash tools/lambda/event_base_run.sh
