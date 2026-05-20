"""
训练脚本：基于 Baseline train.py，仅支持 V1.0 模型
"""

import sys
from pathlib import Path
import importlib.util

# 将 baseline 和 my_solution 都加入 path
_root = Path(__file__).resolve().parents[2]
_baseline_root = _root / "2026_finvcup_baseline-main"
_my_solution_root = _root / "my_solution"
sys.path.insert(0, str(_baseline_root))
sys.path.insert(0, str(_my_solution_root))

from src.models import MultimodalTurnTakingModelV1

MODEL_REGISTRY = {
    "v1": MultimodalTurnTakingModelV1,
}

# 复用 Baseline 的所有工具函数和数据类（动态加载避免 src 命名空间冲突）
def _load_baseline_module(module_name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(
        module_name, _baseline_root / rel_path
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

_baseline_data = _load_baseline_module("baseline_data", "src/data/dataset.py")
_baseline_utils = _load_baseline_module("baseline_utils", "src/utils.py")

TurnTakingTrainDataset = _baseline_data.TurnTakingTrainDataset
build_collate_fn = _baseline_data.build_collate_fn
build_train_samples_multitask = _baseline_data.build_train_samples_multitask
list_conv_ids = _baseline_data.list_conv_ids
split_conversation_ids = _baseline_data.split_conversation_ids

cleanup_distributed = _baseline_utils.cleanup_distributed
compute_multilabel_metrics = _baseline_utils.compute_multilabel_metrics
ensure_dirs = _baseline_utils.ensure_dirs
is_distributed = _baseline_utils.is_distributed
load_config = _baseline_utils.load_config
save_json = _baseline_utils.save_json
set_env_paths = _baseline_utils.set_env_paths
set_seed = _baseline_utils.set_seed
setup_distributed = _baseline_utils.setup_distributed

import argparse
import math
import numpy as np
import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default="configs/v1_enhanced_audio.yaml")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--max_steps_per_epoch", type=int, default=None)
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_valid_samples", type=int, default=None)
    return p.parse_args()


@torch.no_grad()
def evaluate(model, data_loader, device, use_amp, label_names=None, max_batches=None):
    model.eval()
    all_labels, all_probs = [], []
    for bi, batch in enumerate(tqdm(data_loader, desc="eval", leave=False)):
        if max_batches is not None and bi >= max_batches:
            break
        waveform = batch["waveform"].to(device, non_blocking=True)
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        context_labels = batch["context_labels"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)

        with torch.cuda.amp.autocast(enabled=use_amp):
            logits = model(
                waveform=waveform, input_ids=input_ids,
                attention_mask=attention_mask, context_labels=context_labels,
            )

        probs = torch.sigmoid(logits)
        all_labels.extend(labels.detach().cpu().numpy().tolist())
        all_probs.extend(probs.detach().cpu().numpy().tolist())

    labels_np = torch.as_tensor(all_labels).numpy() if len(all_labels) > 0 else np.array([])
    if labels_np.ndim == 2:
        return compute_multilabel_metrics(all_labels, all_probs, label_names=label_names)
    raise RuntimeError("Baseline 固化为多标签训练，evaluate 不应进入二分类分支。")


def _format_multilabel_metrics_line(metrics, label_names):
    parts = []
    for n in label_names:
        parts.append(
            f"{n}:acc={metrics.get(f'{n}_accuracy', 0.0):.4f},"
            f"f1={metrics.get(f'{n}_f1', 0.0):.4f},"
            f"auc={metrics.get(f'{n}_roc_auc', 0.5):.4f}"
        )
    return " | ".join(parts)


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_env_paths(cfg)
    ensure_dirs(cfg)
    set_seed(int(cfg["seed"]))

    if args.epochs is not None:
        cfg["train"]["epochs"] = int(args.epochs)
    if args.max_steps_per_epoch is not None:
        cfg["train"]["max_steps_per_epoch"] = int(args.max_steps_per_epoch)
    if args.max_train_samples is not None:
        cfg["max_train_samples"] = int(args.max_train_samples)
    if args.max_valid_samples is not None:
        cfg["max_valid_samples"] = int(args.max_valid_samples)

    local_rank, world_size, rank = setup_distributed()
    is_main = rank == 0
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    writer = None

    paths = cfg["paths"]
    labels_dir = Path(paths["train_labels_dir"])
    train_audio_dir = Path(paths["train_audio_dir"])
    train_text_dir = Path(paths["train_text_dir"])

    conv_ids = list_conv_ids(labels_dir)
    split_ids = split_conversation_ids(
        conv_ids=conv_ids, valid_ratio=float(cfg["split"]["valid_ratio"]), seed=int(cfg["seed"]),
    )
    train_ids, valid_ids = split_ids["train"], split_ids["valid"]

    multi_targets = list(cfg.get("labels", {}).get("multi_targets", ["C", "NA", "I", "BC", "T"]))
    metric_label_names = [x.lower() for x in multi_targets]

    train_samples = build_train_samples_multitask(
        labels_dir=labels_dir, conv_ids=train_ids,
        context_chunks=int(cfg["context_chunks"]), target_chunks=int(cfg["target_chunks"]),
        stride=int(cfg["stride"]), label_ids=cfg["labels"],
        target_labels=multi_targets, max_samples=cfg["max_train_samples"],
    )
    valid_samples = build_train_samples_multitask(
        labels_dir=labels_dir, conv_ids=valid_ids,
        context_chunks=int(cfg["context_chunks"]), target_chunks=int(cfg["target_chunks"]),
        stride=int(cfg["stride"]), label_ids=cfg["labels"],
        target_labels=multi_targets, max_samples=cfg["max_valid_samples"],
    )

    if is_main:
        save_json(Path(paths["logs_dir"]) / "split_ids.json", split_ids)
        save_json(Path(paths["logs_dir"]) / "sample_count.json",
                  {"train_samples": len(train_samples), "valid_samples": len(valid_samples)})
        writer = SummaryWriter(log_dir=str(Path(paths["logs_dir"]) / "tb"))

    tokenizer = AutoTokenizer.from_pretrained(cfg["text_encoder"]["model_name"], use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    collate_fn = build_collate_fn(tokenizer, int(cfg["text_encoder"]["max_length"]))

    train_dataset = TurnTakingTrainDataset(
        samples=train_samples, train_audio_dir=train_audio_dir,
        train_text_dir=train_text_dir, train_labels_dir=labels_dir,
        context_chunks=int(cfg["context_chunks"]), target_chunks=int(cfg["target_chunks"]),
        chunk_ms=int(cfg["chunk_ms"]), sample_rate=int(cfg["sample_rate"]),
    )
    valid_dataset = TurnTakingTrainDataset(
        samples=valid_samples, train_audio_dir=train_audio_dir,
        train_text_dir=train_text_dir, train_labels_dir=labels_dir,
        context_chunks=int(cfg["context_chunks"]), target_chunks=int(cfg["target_chunks"]),
        chunk_ms=int(cfg["chunk_ms"]), sample_rate=int(cfg["sample_rate"]),
    )

    train_sampler = DistributedSampler(train_dataset, shuffle=True) if is_distributed() else None
    train_loader = DataLoader(
        train_dataset, batch_size=int(cfg["train"]["batch_size"]),
        sampler=train_sampler, shuffle=train_sampler is None,
        num_workers=int(cfg["num_workers"]), collate_fn=collate_fn,
        pin_memory=True, drop_last=True,
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=int(cfg["train"]["eval_batch_size"]),
        shuffle=False, num_workers=int(cfg["num_workers"]),
        collate_fn=collate_fn, pin_memory=True,
    )

    # 选择模型版本
    model_version = cfg.get("model_version", "v1")
    model_cls = MODEL_REGISTRY[model_version]
    print(f"Using model: {model_version} ({model_cls.__name__})")
    model = model_cls(cfg).to(device)
    if is_distributed():
        model = DDP(model, device_ids=[local_rank], output_device=local_rank,
                    find_unused_parameters=False)

    if cfg["train"].get("pos_weight_mode", "per_label") == "per_label":
        y_mat = np.asarray([s.label_vec for s in train_samples], dtype=np.float32)
        pos = y_mat.sum(axis=0)
        neg = y_mat.shape[0] - pos
        pw = neg / np.maximum(1.0, pos)
        pos_weight = torch.tensor(pw, device=device, dtype=torch.float32)
    else:
        pos_weight = torch.ones(len(multi_targets), device=device, dtype=torch.float32)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["train"]["learning_rate"]),
        weight_decay=float(cfg["train"]["weight_decay"]),
    )
    max_epochs = int(cfg["train"]["epochs"])
    accum_steps = int(cfg["train"]["gradient_accumulation_steps"])
    max_steps_per_epoch_cfg = cfg["train"].get("max_steps_per_epoch", None)
    max_steps_per_epoch = int(max_steps_per_epoch_cfg) if max_steps_per_epoch_cfg is not None else None
    steps_per_epoch_for_sched = (
        min(len(train_loader), max_steps_per_epoch) if max_steps_per_epoch is not None else len(train_loader)
    )
    total_update_steps = max(1, (steps_per_epoch_for_sched * max_epochs) // max(1, accum_steps))
    warmup_steps = int(total_update_steps * float(cfg["train"].get("warmup_ratio", 0.03)))
    scheduler = get_cosine_schedule_with_warmup(optimizer=optimizer, num_warmup_steps=warmup_steps,
                                                 num_training_steps=total_update_steps)
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["train"]["use_amp"]))

    start_epoch = 0
    best_metric = -math.inf
    best_path = Path(paths["checkpoints_dir"]) / "best.pt"
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        target_model = model.module if hasattr(model, "module") else model
        target_model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_metric = float(ckpt.get("best_metric", -math.inf))

    grad_clip = float(cfg["train"]["grad_clip_norm"])
    use_amp = bool(cfg["train"]["use_amp"])
    save_metric = str(cfg["train"]["save_metric"])
    early_stop_patience = int(cfg["train"]["early_stop_patience"])
    bad_epochs = 0
    global_train_step = 0
    eval_valid_max_batches = cfg["train"].get("eval_valid_max_batches", None)
    eval_valid_max_batches = int(eval_valid_max_batches) if eval_valid_max_batches is not None else None

    for epoch in range(start_epoch, max_epochs):
        model.train()
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)

        iterator = train_loader
        if is_main:
            iterator = tqdm(train_loader, desc=f"train epoch {epoch}", leave=False)

        epoch_loss_sum, epoch_step_count = 0.0, 0
        log_every = int(cfg["train"].get("log_every_steps", 20))
        ema_decay = float(cfg["train"].get("ema_decay", 0.98))
        loss_ema = None

        for step, batch in enumerate(iterator):
            if max_steps_per_epoch is not None and step >= max_steps_per_epoch:
                if is_main:
                    print(f"[Epoch {epoch}] reach max_steps_per_epoch={max_steps_per_epoch}")
                break
            waveform = batch["waveform"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            context_labels = batch["context_labels"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(waveform=waveform, input_ids=input_ids,
                               attention_mask=attention_mask, context_labels=context_labels)
                loss = criterion(logits, labels) / accum_steps

            if not torch.isfinite(loss):
                if is_main:
                    print(f"[WARN] non-finite loss at epoch={epoch} step={step}, skip.")
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            loss_value = float(loss.item() * accum_steps)
            epoch_loss_sum += loss_value
            epoch_step_count += 1
            global_train_step += 1
            loss_ema = loss_value if loss_ema is None else (ema_decay * loss_ema + (1.0 - ema_decay) * loss_value)

            if (step + 1) % accum_steps == 0:
                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip).item())
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if is_main and (step + 1) % log_every == 0:
                lr_now = float(optimizer.param_groups[0]["lr"])
                if writer is not None:
                    writer.add_scalar("train/loss_step", loss_value, global_train_step)
                    writer.add_scalar("train/loss_ema", float(loss_ema), global_train_step)
                    writer.add_scalar("train/lr", lr_now, global_train_step)
                if hasattr(iterator, "set_postfix"):
                    iterator.set_postfix(loss=f"{loss_value:.4f}", ema=f"{float(loss_ema):.4f}", lr=f"{lr_now:.2e}")

        if is_distributed():
            torch.distributed.barrier()

        if is_main:
            eval_model = model.module if hasattr(model, "module") else model
            metrics_valid = evaluate(eval_model, valid_loader, device, use_amp=use_amp,
                                     label_names=metric_label_names, max_batches=eval_valid_max_batches)
            metric_value = float(metrics_valid[save_metric])
            save_json(Path(paths["logs_dir"]) / f"valid_epoch_{epoch}.json", metrics_valid)

            valid_per_label = _format_multilabel_metrics_line(metrics_valid, metric_label_names)
            print(f"[Epoch {epoch}] train_loss={epoch_loss_sum / max(1, epoch_step_count):.6f} "
                  f"valid_macro_f1={metrics_valid['macro_f1']:.4f} valid_macro_auc={metrics_valid['macro_roc_auc']:.4f} "
                  f"| {valid_per_label} | best_{save_metric}={max(best_metric, metric_value):.4f}")

            if writer is not None:
                writer.add_scalar("train/loss_epoch", epoch_loss_sum / max(1, epoch_step_count), epoch)
                writer.add_scalar("valid/macro_f1", metrics_valid["macro_f1"], epoch)
                writer.add_scalar("valid/macro_roc_auc", metrics_valid["macro_roc_auc"], epoch)

            if metric_value > best_metric:
                bad_epochs = 0
                best_metric = metric_value
                torch.save({
                    "epoch": epoch, "best_metric": best_metric,
                    "model": eval_model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "config": cfg,
                }, best_path)
            else:
                bad_epochs += 1
                if bad_epochs >= early_stop_patience:
                    break

        if is_distributed():
            torch.distributed.barrier()

    cleanup_distributed()
    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
