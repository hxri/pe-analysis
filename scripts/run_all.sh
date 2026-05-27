#!/bin/bash
set -e

cd "$(dirname "$0")/.."
SRC=src

echo "============================================"
echo "Step 1: Training all 4 models"
echo "============================================"
python3 $SRC/train.py --pe_type all --epochs 20 --device mps

echo ""
echo "============================================"
echo "Step 2: MI estimation & analysis"
echo "============================================"
python3 $SRC/mi_estimation.py --pe_type all --device mps

echo ""
echo "============================================"
echo "Step 3: Generating figures"
echo "============================================"
python3 $SRC/analysis.py

echo ""
echo "============================================"
echo "Done! Check paper/figures/ for plots."
echo "============================================"
