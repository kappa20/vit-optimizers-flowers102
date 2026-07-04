#!/usr/bin/env bash
# Run all experiments. Activate the conda env before calling this script:
#   conda activate optim_vit && bash run_all.sh
set -e
cd "$(dirname "$0")"

EPOCHS=50
DATA=./data
OUT=./results

# ── E1: Optimizer Benchmark ─────────────────────────────────────────────────
for OPT in adam adamw sgd; do
    python train.py --optimizer $OPT --lr 1e-3 --weight_decay 1e-4 \
        --epochs $EPOCHS --data_dir $DATA --out_dir $OUT
done

# ── E2: LR Sensitivity (Adam) ────────────────────────────────────────────────
for LR in 1e-4 5e-4 1e-3 5e-3; do
    python train.py --optimizer adam --lr $LR --weight_decay 1e-4 \
        --epochs $EPOCHS --data_dir $DATA --out_dir $OUT
done

# ── E3: Weight Decay Sensitivity (AdamW) ─────────────────────────────────────
for WD in 0 1e-4 1e-2 0.1; do
    python train.py --optimizer adamw --lr 1e-3 --weight_decay $WD \
        --epochs $EPOCHS --data_dir $DATA --out_dir $OUT
done

# ── E4: Layer-wise LR Decay (AdamW) ──────────────────────────────────────────
for DR in 0.65 0.75 0.90 1.0; do
    python train.py --optimizer adamw --lr 1e-3 --weight_decay 1e-4 \
        --decay_rate $DR --epochs $EPOCHS --data_dir $DATA --out_dir $OUT
done

# ── E5: Generalization — no augmentation ─────────────────────────────────────
for OPT in adam adamw sgd; do
    python train.py --optimizer $OPT --lr 1e-3 --weight_decay 1e-4 \
        --no_augment --epochs $EPOCHS --data_dir $DATA --out_dir $OUT
done

# ── Generate all plots ────────────────────────────────────────────────────────
python sensitivity.py

echo "All experiments complete. Results in $OUT"
