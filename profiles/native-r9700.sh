# Native 1214 candidate for dual R9700s. Use core.rgm, 28 workers and
# 2384 hot expert slots. The existing v0.1 profile remains independent.
source "$(dirname "${BASH_SOURCE[0]}")/dual-r9700.sh"
export DS_SPARK_PROJECTION=5
# Sampled DSpark only. Token value and estimated costs (ms) for 1–6 rows.
export DS_SAMPLED_DRAFT_COSTS=22,29.4,32.44,42.50,52.50,65.50,72.50
export DS_STAGGER_ARM_AFTER_ATTN=1
export DS_SPINS=32 DS_DECODE_HINT_SPINS=2048 DS_WIDE_WAIT=2048
if [[ ${WANGA_FUNC_13:-0} == 1 ]]; then
    # Suspend and resume move every GPU page table on its own. Ranges that
    # start and end on a 2 MiB page need none. 256 experts are the smallest.
    unset DS_PAGES4K
    export DS_REGISTER_UNITS=256
fi
