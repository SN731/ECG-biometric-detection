"""CPU-friendly training script with epoch checkpointing, resume, early stopping, and leak-free evaluation.

Usage (Windows PowerShell):
    .venv\\Scripts\\python.exe train.py --config configs/default.yaml --protocol cross_session --model cnn_transformer --seed 42
    .venv\\Scripts\\python.exe train.py --config configs/default.yaml --protocol open_set --model cnn_transformer --seed 42
    .venv\\Scripts\\python.exe train.py --config configs/ptb.yaml --protocol cross_session --model cnn_transformer --seed 42
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.dataset import (
    ECGSequenceDataset,
    RecordingItem,
    build_or_load_cache,
    build_session_splits,
    load_cohort_subjects,
    make_balanced_sampler,
)
from src.evaluate import evaluate_full_run
from src.models import build_model
from src.models.heads import batch_hard_triplet_loss
from src.utils import (
    configure_cpu,
    count_parameters,
    load_checkpoint,
    load_config,
    resolve_device,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ECG Biometric Recognition models on CPU.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="cnn_only | cnn_param_matched | transformer_only | cnn_lstm | cnn_transformer",
    )
    parser.add_argument(
        "--protocol",
        type=str,
        default=None,
        choices=["closed_set", "cross_session", "cross_session_2rec", "open_set"],
    )
    parser.add_argument(
        "--open-set-fold",
        type=int,
        default=None,
        help="Fixed open-set fold 0..4 (loads experiments/splits/open_set_k{fold}.json).",
    )
    parser.add_argument(
        "--open-set-split", type=str, default=None, help="Explicit path to fixed open-set split JSON."
    )
    parser.add_argument("--cohort-json", type=str, default=None, help="Path to tuning_cohort.json.")
    parser.add_argument("--cohort", type=str, default=None, choices=["tuning", "final"])
    parser.add_argument("--enroll-recs", type=int, default=None, choices=[1, 2])
    parser.add_argument("--device", type=str, default="cpu", help="cpu | cuda | auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--loss-type", type=str, default=None, choices=["ce", "ce_triplet", "arcface"])
    parser.add_argument("--head", type=str, default=None, choices=["softmax", "arcface"])
    parser.add_argument("--pos-enc", type=str, default=None, choices=["true", "false"])
    parser.add_argument("--pooling", type=str, default=None, choices=["mean", "attn", "mean_attn"])
    parser.add_argument("--cnn-depth", type=int, default=None)
    parser.add_argument("--cnn-channels", type=int, default=None)
    parser.add_argument("--max-channels", type=int, default=None)
    parser.add_argument("--d-model", type=int, default=None)
    parser.add_argument("--dim-feedforward", type=int, default=None)
    parser.add_argument("--nhead", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--augment", dest="augment", action="store_true", default=None)
    parser.add_argument("--no-augment", dest="augment", action="store_false")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--resume", action="store_true", help="Resume from last checkpoint if available.")
    parser.add_argument("--smoke", action="store_true", help="Quick 2-epoch subset smoke-test mode.")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument(
        "--save-demo-ckpt", type=str, default=None, help="Optional path to save lightweight demo weights."
    )
    return parser.parse_args()


def apply_cli_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    cfg = copy.deepcopy(cfg)
    if args.smoke:
        cfg["data"]["max_subjects"] = cfg["data"].get("max_subjects") or 12
        cfg["train"]["epochs"] = 2
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    if args.protocol is not None:
        cfg["data"]["protocol"] = args.protocol
    else:
        cfg["data"].setdefault("protocol", "cross_session")
    if args.enroll_recs is not None:
        cfg["data"]["enroll_recs"] = int(args.enroll_recs)
    if args.cohort_json is not None:
        cfg["data"]["cohort_json"] = args.cohort_json
    if args.cohort is not None:
        cfg["data"]["cohort_split"] = args.cohort
        cfg["data"].setdefault("cohort_json", "experiments/splits/tuning_cohort.json")
    if args.open_set_split is not None:
        cfg["data"]["open_set_split_path"] = args.open_set_split
    elif args.open_set_fold is not None:
        cfg["data"]["open_set_fold"] = int(args.open_set_fold)
        cfg["data"]["open_set_split_path"] = f"experiments/splits/open_set_k{int(args.open_set_fold)}.json"
    if args.max_subjects is not None:
        cfg["data"]["max_subjects"] = args.max_subjects
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.seq_len is not None:
        cfg["data"]["seq_len"] = args.seq_len
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = float(args.lr)
    if args.weight_decay is not None:
        cfg["train"]["weight_decay"] = float(args.weight_decay)
    if args.dropout is not None:
        cfg["model"]["dropout"] = float(args.dropout)
    if args.label_smoothing is not None:
        cfg["train"]["label_smoothing"] = float(args.label_smoothing)
    if args.warmup_epochs is not None:
        cfg["train"]["warmup_epochs"] = int(args.warmup_epochs)
    if args.patience is not None:
        cfg["train"]["early_stopping_patience"] = int(args.patience)
    if args.loss_type is not None:
        cfg["train"]["loss_type"] = args.loss_type
        cfg["model"]["head_type"] = "arcface" if args.loss_type == "arcface" else "softmax"
    if args.head is not None:
        cfg["model"]["head_type"] = args.head
    if args.pos_enc is not None:
        cfg["model"]["use_pos_encoding"] = args.pos_enc == "true"
    if args.pooling is not None:
        cfg["model"]["pooling_type"] = args.pooling
    if args.cnn_depth is not None:
        cfg["model"]["cnn_depth"] = args.cnn_depth
        cfg["model"]["matched_cnn_depth"] = args.cnn_depth
    if args.cnn_channels is not None:
        cfg["model"]["cnn_channels"] = args.cnn_channels
    if args.max_channels is not None:
        cfg["model"]["max_channels"] = args.max_channels
    if args.d_model is not None:
        cfg["model"]["d_model"] = args.d_model
    if args.dim_feedforward is not None:
        cfg["model"]["dim_feedforward"] = args.dim_feedforward
    if args.nhead is not None:
        cfg["model"]["nhead"] = args.nhead
    if args.num_layers is not None:
        cfg["model"]["num_layers"] = args.num_layers
    if args.augment is not None:
        cfg["train"]["augment"] = bool(args.augment)
    return cfg


def default_run_name(cfg: Dict[str, Any], is_smoke: bool) -> str:
    m = cfg["model"]
    d = cfg["data"]
    pos_tag = "pos1" if m.get("use_pos_encoding", True) else "pos0"
    parts = [
        d["dataset"],
        d.get("protocol", "cross_session"),
        m["name"],
        f"N{d['seq_len']}",
        m.get("head_type", "softmax"),
        pos_tag,
        f"s{cfg['seed']}",
    ]
    if d.get("open_set_fold") is not None:
        parts.append(f"k{d['open_set_fold']}")
    if is_smoke or d.get("max_subjects"):
        parts.append(f"sub{d.get('max_subjects')}")
    return "_".join(parts)


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for xb, yb in loader:
        xb_d, yb_d = xb.to(device), yb.to(device)
        out = model(xb_d)
        loss = criterion(out["logits"], yb_d)
        total_loss += float(loss.item()) * yb_d.size(0)
        preds = out["logits"].argmax(dim=1)
        correct += int((preds == yb_d).sum().item())
        total += int(yb_d.size(0))
    return {
        "loss": total_loss / max(1, total),
        "acc": correct / max(1, total),
    }


def _make_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR:
    total = max(1, int(total_epochs))
    warm = max(0, int(warmup_epochs))

    def _lr_lambda(epoch_idx: int) -> float:
        # Step called at end of epoch_idx (0-indexed before first step)
        if warm > 0 and epoch_idx < warm:
            return float(epoch_idx + 1) / float(max(1, warm))
        denom = max(1, total - warm)
        progress = min(1.0, float(max(0, epoch_idx - warm + 1)) / float(denom))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)


def run_training_job(
    cfg: Dict[str, Any],
    run_name: Optional[str] = None,
    resume: bool = False,
    save_demo_ckpt: Optional[str] = None,
    device_str: str = "cpu",
    cached_items: Optional[List[RecordingItem]] = None,
    cached_summary: Optional[Dict[str, Any]] = None,
    is_smoke: bool = False,
    save_json: bool = True,
    save_viz: bool = True,
    quiet: bool = False,
) -> Dict[str, Any]:
    """Execute one deterministic training + evaluation run on CPU or CUDA."""
    cfg = copy.deepcopy(cfg)
    set_seed(int(cfg["seed"]))
    device = resolve_device(device_str)
    threads = configure_cpu(int(cfg["system"].get("num_threads", 4)))
    num_workers = int(cfg["system"].get("num_workers", 0))

    run_name = run_name or default_run_name(cfg, is_smoke)
    ckpt_dir = Path(cfg["train"]["checkpoint_dir"]) / run_name
    results_dir = Path(cfg["train"]["results_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = ckpt_dir / "best_checkpoint.pt"

    protocol = cfg["data"].get("protocol", "cross_session")
    enroll_recs = int(cfg["data"].get("enroll_recs", 1))
    cohort_split = cfg["data"].get("cohort_split")
    cohort_json = cfg["data"].get("cohort_json", "experiments/splits/tuning_cohort.json")
    include_subjects = load_cohort_subjects(cohort_json, cohort_split) if cohort_split else None

    if not quiet:
        c_tag = f" | Cohort={cohort_split}({len(include_subjects)})" if include_subjects else ""
        print(
            f"[train] Run: {run_name} | Protocol: {protocol}(enr={enroll_recs}) | "
            f"Device: {device} | Threads: {threads} | Seed: {cfg['seed']}{c_tag}"
        )

    if cached_items is not None and cached_summary is not None:
        items, cache_summary = cached_items, cached_summary
    else:
        items, cache_summary = build_or_load_cache(cfg)
        if not quiet:
            print(f"[data] Cache ready: {cache_summary}")

    splits = build_session_splits(
        items,
        seq_len=int(cfg["data"]["seq_len"]),
        seq_stride=int(cfg["data"]["seq_stride"]),
        purge_gap_beats=int(cfg["data"]["purge_gap_beats"]),
        open_set_known_ratio=float(cfg["data"]["open_set_known_ratio"]),
        open_set_val_unknown_ratio=float(cfg["data"]["open_set_val_unknown_ratio"]),
        seed=int(cfg["seed"]),
        protocol=protocol,
        open_set_split_path=cfg["data"].get("open_set_split_path"),
        include_subjects=include_subjects,
        enroll_recs=enroll_recs,
    )

    X_train, y_train, _ = splits["train"]
    X_val, y_val, _ = splits["val"]
    X_test, y_test, _ = splits["test"]
    num_classes = int(splits["num_classes"])
    if not quiet:
        print(
            f"[splits] Protocol={protocol} | Classes={num_classes} | Train={len(y_train)} | Val={len(y_val)} | Test={len(y_test)} "
            f"(zero recording overlap)"
        )

    use_augment = bool(cfg["train"].get("augment", False))
    train_ds = ECGSequenceDataset(
        X_train,
        y_train,
        augment=use_augment,
        aug_seed=int(cfg["seed"]) + 1000,
    )
    val_ds = ECGSequenceDataset(X_val, y_val, augment=False)
    batch_size = int(cfg["train"]["batch_size"])

    if cfg["train"].get("use_class_balanced_sampler", True) and len(y_train) > 0:
        sampler = make_balanced_sampler(y_train)
        train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    loss_type = str(cfg["train"].get("loss_type", cfg["model"].get("head_type", "ce"))).lower()
    if loss_type == "softmax":
        loss_type = "ce"
    if loss_type == "arcface":
        cfg["model"]["head_type"] = "arcface"
    elif "head_type" not in cfg["model"]:
        cfg["model"]["head_type"] = "softmax"

    model = build_model(cfg, num_classes=num_classes).to(device)
    p_info = count_parameters(model)
    if not quiet:
        print(
            f"[model] {cfg['model']['name']} | Params={p_info['trainable']:,} | Loss={loss_type} | Aug={use_augment}"
        )

    label_smoothing = float(cfg["train"].get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    triplet_weight = float(cfg["train"].get("triplet_weight", 0.5))
    triplet_margin = float(cfg["train"].get("triplet_margin", 0.3))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg["train"]["lr"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    epochs = int(cfg["train"]["epochs"])
    warmup_epochs = int(cfg["train"].get("warmup_epochs", 0))
    if warmup_epochs > 0:
        scheduler: Any = _make_warmup_cosine_scheduler(optimizer, epochs, warmup_epochs)
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))

    start_epoch = 1
    best_val_acc = -1.0
    history: List[Dict[str, Any]] = []
    epoch_times: List[float] = []
    patience_counter = 0
    patience = int(cfg["train"].get("early_stopping_patience", 6))

    if resume and last_ckpt_path.exists():
        ckpt = load_checkpoint(last_ckpt_path, model, optimizer, scheduler, map_location=device)
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_acc = float(ckpt.get("best_metric", -1.0))
        history = list(ckpt.get("history", []))
        epoch_times = [float(h["epoch_time_sec"]) for h in history if "epoch_time_sec" in h]
        if not quiet:
            print(f"[resume] Resumed from epoch {start_epoch - 1} (best_val_acc={best_val_acc:.4f})")

    for epoch in range(start_epoch, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        tr_correct = 0
        tr_total = 0

        for xb, yb in train_loader:
            xb_d, yb_d = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(xb_d, labels=yb_d)
            loss = criterion(out["logits"], yb_d)
            if loss_type == "ce_triplet":
                loss = loss + triplet_weight * batch_hard_triplet_loss(
                    out["embedding"], yb_d, margin=triplet_margin
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            tr_loss += float(loss.item()) * yb_d.size(0)
            preds = out["logits"].argmax(dim=1)
            tr_correct += int((preds == yb_d).sum().item())
            tr_total += int(yb_d.size(0))

        scheduler.step()
        ep_sec = time.perf_counter() - t0
        epoch_times.append(ep_sec)

        val_metrics = evaluate_loader(model, val_loader, criterion, device=device)
        tr_acc = tr_correct / max(1, tr_total)
        tr_loss_avg = tr_loss / max(1, tr_total)

        row = {
            "epoch": epoch,
            "train_loss": tr_loss_avg,
            "train_acc": tr_acc,
            "val_loss": val_metrics["loss"],
            "val_acc": val_metrics["acc"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "epoch_time_sec": float(ep_sec),
        }
        history.append(row)
        if not quiet:
            print(
                f"Epoch {epoch:02d}/{epochs:02d} | {ep_sec:.2f}s | "
                f"train_loss={tr_loss_avg:.4f} train_acc={tr_acc*100:.1f}% | "
                f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']*100:.1f}%"
            )

        improved = val_metrics["acc"] > best_val_acc
        if improved:
            best_val_acc = val_metrics["acc"]
            patience_counter = 0
            save_checkpoint(
                best_ckpt_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                best_metric=best_val_acc,
                history=history,
                config=cfg,
                extra={"sub_to_id": splits["sub_to_id"], "id_to_sub": splits["id_to_sub"]},
            )
        else:
            patience_counter += 1

        save_checkpoint(
            last_ckpt_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            best_metric=best_val_acc,
            history=history,
            config=cfg,
            extra={"sub_to_id": splits["sub_to_id"], "id_to_sub": splits["id_to_sub"]},
        )

        if patience_counter >= patience:
            if not quiet:
                print(f"[train] Early stopping triggered at epoch {epoch} (patience={patience}).")
            break

    if best_ckpt_path.exists():
        load_checkpoint(best_ckpt_path, model, map_location=device)

    if save_demo_ckpt:
        demo_path = Path(save_demo_ckpt)
        demo_path.parent.mkdir(parents=True, exist_ok=True)
        model_cpu = copy.deepcopy(model).cpu()
        torch.save(
            {
                "model_state_dict": model_cpu.state_dict(),
                "config": cfg,
                "num_classes": num_classes,
                "sub_to_id": splits["sub_to_id"],
                "id_to_sub": splits["id_to_sub"],
            },
            str(demo_path),
        )
        if not quiet:
            print(f"[demo] Saved lightweight demo checkpoint to {demo_path}")

    eval_results, viz_artifacts = evaluate_full_run(
        model,
        splits=splits,
        cfg=cfg,
        checkpoint_path=best_ckpt_path,
        epoch_times_sec=epoch_times,
    )
    eval_results["run_name"] = run_name
    eval_results["cohort_split"] = cohort_split
    eval_results["dataset_summary"] = cache_summary
    eval_results["history"] = history

    if save_json:
        json_path = results_dir / f"{run_name}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2)
    else:
        json_path = None

    if save_viz:
        viz_path = results_dir / f"{run_name}_viz.npz"
        np.savez_compressed(viz_path, **viz_artifacts)

    if not quiet:
        os_eer = eval_results["open_set"].get("eer_percent")
        os_str = f" | Open-Set EER: {os_eer:.2f}%" if os_eer is not None else ""
        print(
            f"\n[done] Saved results JSON -> {json_path}\n"
            f"  Closed-Set Rank-1 : {eval_results['closed_set']['rank1_percent']:.2f}%\n"
            f"  Closed-Set Rank-5 : {eval_results['closed_set']['rank5_percent']:.2f}%\n"
            f"  Verification EER  : {eval_results['verification']['eer_percent']:.2f}% "
            f"(AUROC={eval_results['verification']['auroc']:.4f}){os_str}\n"
            f"  Latency ({device}) : {eval_results['cpu_latency']['ms_per_sequence']:.2f} ms/seq "
            f"({eval_results['cpu_latency']['ms_per_beat']:.2f} ms/beat)"
        )
    return eval_results


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    run_training_job(
        cfg=cfg,
        run_name=args.run_name,
        resume=args.resume,
        save_demo_ckpt=args.save_demo_ckpt,
        device_str=args.device,
        is_smoke=args.smoke,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
