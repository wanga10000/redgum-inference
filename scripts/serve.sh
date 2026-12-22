#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python=build/venv/bin/python
[[ -x "$python" ]] || { echo "Run scripts/install.sh first" >&2; exit 1; }
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1
unset PYTHONPATH
# Optional switches (docs/wanga.md). The environment wins over the file.
config="${WANGA_CONFIG:-wanga.conf}"
if [[ -f "$config" ]]; then
    while IFS='=' read -r key value; do
        [[ "$key" =~ ^(WANGA_(SPEED|FUNC)_[0-9]+|REDGUM_[A-Z_]+)$ ]] || continue
        [[ -n "${!key+set}" ]] || export "$key=$value"
    done < "$config"
elif [[ -n "${WANGA_CONFIG:-}" ]]; then
    echo "Missing WANGA_CONFIG file: $config" >&2; exit 1
fi
case "${1:-}" in
    hardware) exec "$python" tools/preflight.py --hardware-only ;;
    check|worker|adapter) ;;
    *) echo "Usage: scripts/serve.sh hardware|check|worker|adapter" >&2; exit 2 ;;
esac
if [[ -n "${REDGUM_DIR:-}" ]]; then
    export REDGUM_MODEL="${REDGUM_MODEL:-$REDGUM_DIR/main.rad}"
    export REDGUM_DRAFT="${REDGUM_DRAFT:-$REDGUM_DIR/draft.rad}"
    export REDGUM_TOKENIZER="${REDGUM_TOKENIZER:-$REDGUM_DIR/metadata}"
fi
: "${REDGUM_TOKENIZER:?Set REDGUM_DIR or REDGUM_TOKENIZER}"
if [[ "$1" == adapter ]]; then
    exec "$python" -u server/adapter.py
fi
: "${REDGUM_MODEL:?Set REDGUM_DIR or REDGUM_MODEL}"
: "${REDGUM_DRAFT:?Set REDGUM_DIR or REDGUM_DRAFT}"
"$python" tests/check_package.py --formatter
if [[ "$1" == check ]]; then exec "$python" tools/preflight.py; fi
"$python" tools/preflight.py --launch
# Only an explicitly selected native checkpoint changes the profile.
# Read the same magic as the loader, even if the file was renamed.
if printf 'RGM1214\0' | cmp -s -n 8 - "$REDGUM_MODEL"; then
    source profiles/native-r9700.sh
    slots=2384
else
    source profiles/dual-r9700.sh
    slots=2464
fi
if [[ ${REDGUM_CONCURRENT:-} == 1 && ${REDGUM_DOUBLE_HISTORY:-} == 1 ]]; then
    # Trade 64 hot experts for a second 256K of aggregate history.
    # The rest comes from measured free VRAM on each rank.
    slots=$((slots-64))
fi
exec "$python" -u server/serve.py "$REDGUM_MODEL" --folder "$REDGUM_TOKENIZER" \
    --workers 28 --slots "$slots" --port 18081
