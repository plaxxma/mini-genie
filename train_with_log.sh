#!/bin/bash
# Genie training script — interactive TQDM preserved + file logging via Python
#
# How it works:
#   - stdout goes directly to terminal (TQDM live progress bar works normally)
#   - Python-level logging writes epoch summaries, errors, GPU stats to a log file
#   - stderr is captured to a separate crash log for post-mortem analysis
#   - On crash: nvidia-smi, free, dmesg are appended to the crash log
#
# Usage:
#   bash train_with_log.sh          # foreground (interactive TQDM)
#   nohup bash train_with_log.sh &  # background (TQDM disabled automatically)

LOG_DIR="/teamspace/lightning_storage/mini-genie/training_logs"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
CRASH_LOG="${LOG_DIR}/crash_${TIMESTAMP}.log"

mkdir -p "${LOG_DIR}"

echo "========================================"
echo "Training started at: $(date)"
echo "Crash log: ${CRASH_LOG}"
echo "Python log: ${LOG_DIR}/training.log (managed by Python logger)"
echo "========================================"

# Record start info in crash log
echo "Training started at: $(date)" > "${CRASH_LOG}"
nvidia-smi >> "${CRASH_LOG}" 2>&1
echo "---" >> "${CRASH_LOG}"

# Run training:
#   - stdout → terminal directly (preserves TQDM interactive progress bar)
#   - stderr → crash log file (captures warnings, CUDA errors, tracebacks)
#   - Python-level file logging handles structured epoch/step logs separately
python3 -u /teamspace/lightning_storage/mini-genie/tokenizer.py \
    fit \
    --config /teamspace/lightning_storage/mini-genie/config/tokenize.yaml \
    2>> "${CRASH_LOG}"

EXIT_CODE=$?

echo "========================================"
echo "Training ended at: $(date)"
echo "Exit code: ${EXIT_CODE}"
echo "========================================"

# Append exit info to crash log
echo "" >> "${CRASH_LOG}"
echo "Training ended at: $(date)" >> "${CRASH_LOG}"
echo "Exit code: ${EXIT_CODE}" >> "${CRASH_LOG}"

# If crashed, capture diagnostic info
if [ ${EXIT_CODE} -ne 0 ]; then
    echo "CRASH DETECTED — Capturing diagnostics..."
    echo "" >> "${CRASH_LOG}"
    echo "=== CRASH DIAGNOSTICS ===" >> "${CRASH_LOG}"
    echo "--- nvidia-smi ---" >> "${CRASH_LOG}"
    nvidia-smi >> "${CRASH_LOG}" 2>&1
    echo "--- free -h ---" >> "${CRASH_LOG}"
    free -h >> "${CRASH_LOG}" 2>&1
    echo "--- dmesg (last 50) ---" >> "${CRASH_LOG}"
    dmesg | tail -50 >> "${CRASH_LOG}" 2>&1
    echo "Check ${CRASH_LOG} for details."
fi

exit ${EXIT_CODE}
