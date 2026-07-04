# ViT-Tiny Optimizer Comparison on Flowers102

Code and reproducibility notebook for a Master's Optimisation module project
(FSBM, 2025-2026) comparing **Adam**, **AdamW**, and **SGD (Nesterov)** for
fine-tuning a pretrained `vit_tiny_patch16_224` on the
[Flowers102](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/) benchmark
(102 flower categories).

**Team:** Anass Dabibe, Hassan El Hadi, Yassine Farih, Adnane Dahbi

## Contents

- `notebook.ipynb` — reproducibility notebook: loads data/model, runs an
  example training loop, plots training curves, and explains how to
  reproduce the full experiment grid.
- `code/` — experiment scripts:
  - `data.py` — Flowers102 `DataLoader` factory
  - `models.py` — model builder (`timm`) + layer-wise LR decay + optimizer builder
  - `train.py` — CLI training entry point for a single run
  - `sensitivity.py` — aggregates result summaries and generates all report figures
  - `run_all.sh` — driver script for the full 16-run experiment grid (E1-E5)
- `requirements.txt` — Python dependencies

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Single run:

```bash
cd code
python train.py --optimizer adamw --lr 1e-3 --weight_decay 1e-4 --epochs 50
```

Full experiment grid (requires a GPU — run on Colab/Kaggle):

```bash
cd code
bash run_all.sh
python sensitivity.py
```

Key `train.py` flags: `--optimizer {adam,adamw,sgd}`, `--lr`,
`--weight_decay`, `--decay_rate` (layer-wise LR decay, 1.0 = off),
`--no_augment`, `--epochs`, `--out_dir`.

## Results

SGD with Nesterov momentum achieved the best test accuracy (96.0%),
outperforming Adam (53.7%) and AdamW (51.9%) at the same learning rate
(1e-3). Adaptive optimizers require a much lower learning rate for ViT
fine-tuning (1e-4 for Adam yields 91.8%), and layer-wise learning rate decay
(alpha=0.65) recovers AdamW performance to 90.4%. See the full report for
details.
