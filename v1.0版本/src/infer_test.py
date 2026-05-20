"""测试集推理：仅支持 V1.0 模型"""

import sys
from pathlib import Path

_root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_root / "2026_finvcup_baseline-main"))
sys.path.insert(0, str(_root / "my_solution"))

from src.models import MultimodalTurnTakingModelV1

MODEL_REGISTRY = {
    "v1": MultimodalTurnTakingModelV1,
}
from src.data import TurnTakingTestDataset, build_collate_fn
from src.utils import load_config, set_env_paths

import argparse
import csv
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser(description="推理脚本")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--test_root", type=str, required=True)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--max_segments", type=int, default=None)
    p.add_argument("--output_csv", type=str, required=True)
    return p.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_env_paths(cfg)

    multi_targets = list(cfg["labels"]["multi_targets"])
    label_cols = [x.lower() for x in multi_targets]

    test_root = Path(args.test_root)
    ds = TurnTakingTestDataset(test_root=test_root, sample_rate=int(cfg["sample_rate"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(cfg["text_encoder"]["model_name"], use_fast=True)
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    collate_fn = build_collate_fn(tokenizer, int(cfg["text_encoder"]["max_length"]))

    bs = int(args.batch_size or cfg["train"]["eval_batch_size"])
    loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=int(cfg["num_workers"]),
                        collate_fn=collate_fn, pin_memory=True)

    # 选择模型版本
    model_version = cfg.get("model_version", "v1")
    model_cls = MODEL_REGISTRY[model_version]
    print(f"Using model: {model_version} ({model_cls.__name__})")
    model = model_cls(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    use_amp = bool(cfg["train"].get("use_amp", False))

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["segment_id"] + label_cols

    limit = args.max_segments
    done = 0
    rows = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="infer"):
            waveform = batch["waveform"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            context_labels = batch["context_labels"].to(device, non_blocking=True)
            segment_ids = batch["segment_id"]

            with torch.cuda.amp.autocast(enabled=use_amp):
                logits = model(waveform=waveform, input_ids=input_ids,
                               attention_mask=attention_mask, context_labels=context_labels)
            probs = torch.sigmoid(logits).cpu().numpy()
            if probs.ndim == 1:
                probs = probs.reshape(-1, 1)

            for i, seg_id in enumerate(segment_ids):
                p = probs[i].tolist()
                pred = [int(float(x) >= args.threshold) for x in p]
                row = {"segment_id": seg_id}
                for j, col in enumerate(label_cols):
                    row[col] = pred[j]
                rows.append(row)
                done += 1
                if limit is not None and done >= limit:
                    break
            if limit is not None and done >= limit:
                break

    rows = sorted(rows, key=lambda r: r["segment_id"])
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    print(f"Wrote {len(rows)} rows -> {out_path.resolve()}")


if __name__ == "__main__":
    main()
