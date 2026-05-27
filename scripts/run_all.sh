#!/bin/bash
set -e

cd "$(dirname "$0")/.."
SRC=src

# Use two GPUs in parallel to train 4 PE models faster.
# Adjust GPU IDs here if your machine uses different device indices.
GPUS=(cuda:0 cuda:1)
PE_TYPES=(sinusoidal learned rope none)

run_train() {
  local pe_type="$1"
  local device="$2"
  echo "--------------------------------------------"
  echo "Training $pe_type on $device"
  echo "--------------------------------------------"
  python3 "$SRC/train.py" --pe_type "$pe_type" --epochs 20 --device "$device"
}

echo "============================================"
echo "Step 1: Training all 4 models in 2x parallel"
echo "============================================"

run_train "${PE_TYPES[0]}" "${GPUS[0]}" &
PID1=$!
run_train "${PE_TYPES[1]}" "${GPUS[1]}" &
PID2=$!
wait "$PID1" "$PID2"

run_train "${PE_TYPES[2]}" "${GPUS[0]}" &
PID3=$!
run_train "${PE_TYPES[3]}" "${GPUS[1]}" &
PID4=$!
wait "$PID3" "$PID4"

echo ""
echo "============================================"
echo "Step 2: MI estimation & analysis"
echo "============================================"
python3 "$SRC/mi_estimation.py" --pe_type all --device cuda:0

echo ""
echo "============================================"
echo "Step 3: Generating figures"
echo "============================================"
python3 "$SRC/analysis.py"

echo ""
echo "============================================"
echo "Done! Check paper/figures/ for plots."
echo "============================================"
