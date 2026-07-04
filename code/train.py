"""Training script for optimizer comparison on Flowers102."""

import argparse
import json
import math
import os
import time
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from data import get_loaders, NUM_CLASSES
from models import build_model, build_optimizer


def accuracy(output, target, topk=(1,)):
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        return [correct[:k].reshape(-1).float().sum(0).item() / batch_size
                for k in topk]


def grad_norm(model):
    total = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total += p.grad.data.norm(2).item() ** 2
    return math.sqrt(total)


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss, total_acc, total_gnorm = 0.0, 0.0, 0.0
    n = 0
    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            out = model(imgs)
            loss = criterion(out, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                total_gnorm += grad_norm(model)
                optimizer.step()
            acc = accuracy(out, labels)[0]
            bs = imgs.size(0)
            total_loss += loss.item() * bs
            total_acc  += acc * bs
            n += bs
    return total_loss / n, total_acc / n, total_gnorm / max(len(loader), 1)


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader, test_loader = get_loaders(
        data_dir=args.data_dir, batch_size=args.batch_size,
        augment=args.augment)

    model = build_model(args.model, NUM_CLASSES, pretrained=args.pretrained)
    model = model.to(device)

    optimizer = build_optimizer(model, args.optimizer, args.lr,
                                args.weight_decay, args.decay_rate)
    criterion = nn.CrossEntropyLoss()

    scheduler = None
    if args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs)

    records = []
    target_acc_epoch = None

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_acc, gnorm = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc, _ = run_epoch(
            model, val_loader, criterion, optimizer, device, train=False)
        elapsed = time.time() - t0

        if scheduler:
            scheduler.step()

        if target_acc_epoch is None and val_acc >= args.target_acc:
            target_acc_epoch = epoch

        rec = {
            "epoch": epoch,
            "train_loss": tr_loss, "val_loss": val_loss,
            "train_acc": tr_acc,  "val_acc": val_acc,
            "grad_norm": gnorm,   "time_s": elapsed,
        }
        records.append(rec)
        print(f"Epoch {epoch:3d} | "
              f"tr_loss={tr_loss:.4f} val_loss={val_loss:.4f} | "
              f"tr_acc={tr_acc:.3f} val_acc={val_acc:.3f} | "
              f"gnorm={gnorm:.3f} | {elapsed:.1f}s")

    # test accuracy
    test_loss, test_acc, _ = run_epoch(
        model, test_loader, criterion, optimizer, device, train=False)
    print(f"Test acc: {test_acc:.4f}")

    # save results
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = (f"{args.model}__{args.optimizer}__lr{args.lr}"
           f"__wd{args.weight_decay}__dr{args.decay_rate}"
           f"__aug{int(args.augment)}")
    df = pd.DataFrame(records)
    df.to_csv(out_dir / f"metrics_{tag}.csv", index=False)

    summary = {
        "tag": tag, "model": args.model, "optimizer": args.optimizer,
        "lr": args.lr, "weight_decay": args.weight_decay,
        "decay_rate": args.decay_rate, "augment": args.augment,
        "epochs": args.epochs, "test_acc": test_acc,
        "best_val_acc": df["val_acc"].max(),
        "epochs_to_target": target_acc_epoch,
    }
    with open(out_dir / f"summary_{tag}.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Results saved to {out_dir}")
    return df, summary


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model",        default="vit_tiny_patch16_224")
    p.add_argument("--optimizer",    default="adamw")
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--decay_rate",   type=float, default=1.0,
                   help="Layer-wise LR decay rate (1.0 = disabled)")
    p.add_argument("--epochs",       type=int,   default=50)
    p.add_argument("--batch_size",   type=int,   default=32)
    p.add_argument("--augment",      action="store_true", default=True)
    p.add_argument("--no_augment",   dest="augment", action="store_false")
    p.add_argument("--pretrained",   action="store_true", default=True)
    p.add_argument("--scheduler",    default="cosine",
                   choices=["cosine", "none"])
    p.add_argument("--target_acc",   type=float, default=0.70)
    p.add_argument("--data_dir",     default="./data")
    p.add_argument("--out_dir",      default="./results")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
