#!/bin/bash
# CoinRun data parallel generation script
# Usage: ./parallel_generate.sh

SESSION="data"
ROOT="/teamspace/lightning_storage/mini-genie/data"
WORK_DIR="/teamspace/lightning_storage/mini-genie"
VENV_PATH="${WORK_DIR}/.venv"

echo "Starting parallel data generation in tmux session '${SESSION}'"
echo "Output directory: ${ROOT}"
echo "Working directory: ${WORK_DIR}"
echo "Virtual environment: ${VENV_PATH}"
echo ""

# Check venv
if [ ! -d "${VENV_PATH}" ]; then
    echo "ERROR: venv not found at ${VENV_PATH}"
    echo "Please create it first:"
    echo "  python -m venv .venv"
    echo "  source .venv/bin/activate"
    echo "  pip install opencv-python gym procgen"
    exit 1
fi

# Clean up existing windows (keep window 0)
echo "Cleaning up existing windows..."
for i in {1..9}; do
    tmux kill-window -t ${SESSION}:${i} 2>/dev/null
done
echo ""

# Auto-adjust windows based on available CPU cores (max 10)
# Defaults: TOTAL_VIDEOS=10000, STEPS_PER_VIDEO=1000
TOTAL_VIDEOS=10000
STEPS_PER_VIDEO=1000
MAX_WINDOWS=10

# Detect CPU cores
: ${CPU_CORES:=$(nproc 2>/dev/null || echo 1)}
if [ "${CPU_CORES}" -lt 1 ]; then
    CPU_CORES=1
fi

if [ "${CPU_CORES}" -lt ${MAX_WINDOWS} ]; then
    NUM_WINDOWS=${CPU_CORES}
else
    NUM_WINDOWS=${MAX_WINDOWS}
fi

PER_WINDOW=$(( TOTAL_VIDEOS / NUM_WINDOWS ))
REMAINDER=$(( TOTAL_VIDEOS % NUM_WINDOWS ))

echo "Using ${NUM_WINDOWS} tmux windows (CPU cores: ${CPU_CORES}), ~${PER_WINDOW} videos per window"

# Clean up windows beyond NUM_WINDOWS (keep window 0)
for i in $(seq ${NUM_WINDOWS} 9); do
    tmux kill-window -t ${SESSION}:${i} 2>/dev/null
done

for i in $(seq 0 $((NUM_WINDOWS - 1))); do
    EXTRA=0
    if [ ${i} -lt ${REMAINDER} ]; then
        EXTRA=1
    fi
    NUM_ENVS=$(( PER_WINDOW + EXTRA ))
    START_INDEX=0
    # compute start seed as cumulative sum of previous windows
    START_SEED=$(( i * PER_WINDOW + ( i < REMAINDER ? i : REMAINDER ) ))
    RANDOM_SEED=$((42 + i))
    WINDOW_NAME="gen-${i}"

    CMD="cd ${WORK_DIR} && source ${VENV_PATH}/bin/activate && python sample.py --env_name CoinRun --num_envs ${NUM_ENVS} --timeout ${STEPS_PER_VIDEO} --root ${ROOT} --split train --fps 15 --resize 64 --distribution_mode hard --use_random_seeds --seed_range 10000 --random_seed ${RANDOM_SEED} --start_seed ${START_SEED}"

    if [ ${i} -eq 0 ]; then
        tmux rename-window -t ${SESSION}:0 "${WINDOW_NAME}"
        tmux send-keys -t ${SESSION}:0 "${CMD}" C-m
    else
        tmux new-window -t ${SESSION}:${i} -n "${WINDOW_NAME}"
        tmux send-keys -t ${SESSION}:${i} "${CMD}" C-m
    fi

    END_SEED=$(( START_SEED + NUM_ENVS - 1 ))
    echo "Window ${i}: ${WINDOW_NAME} (seeds ${START_SEED}-${END_SEED}) -> ${NUM_ENVS} videos"
done

echo ""
echo "All ${NUM_WINDOWS} processes started (approx)."
echo ""
echo "Monitor progress:"
echo "  Navigate: Ctrl+b 0-9"
echo "  List all: Ctrl+b w"
echo "  Detach: Ctrl+b d"
echo ""
echo "Expected: 10-20 hours, ~120GB storage"
echo "Total: 10,000 videos x 1,000 timesteps = 10M transitions"
