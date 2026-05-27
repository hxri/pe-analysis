import os
import sys
import json
import time
import math
import argparse

import torch
import numpy as np
from torch.utils.data import DataLoader, Dataset
from transformers import GPT2TokenizerFast
from datasets import load_dataset
from tqdm import tqdm

from config import ModelConfig, TrainConfig, PE_TYPES
from model import TransformerLM


class TokenizedDataset(Dataset):
    def __init__(self, tokens: torch.Tensor, seq_len: int):
        self.tokens = tokens
        self.seq_len = seq_len
        self.n_samples = (len(tokens) - 1) // seq_len

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.tokens[start : start + self.seq_len]
        y = self.tokens[start + 1 : start + self.seq_len + 1]
        return x, y


def load_wikitext2(tokenizer, split="train"):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
    text = "\n\n".join(ds["text"])
    tokens = tokenizer.encode(text)
    return torch.tensor(tokens, dtype=torch.long)


def get_lr(step, warmup_steps, max_steps, max_lr):
    if step < warmup_steps:
        return max_lr * step / warmup_steps
    decay_ratio = (step - warmup_steps) / (max_steps - warmup_steps)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * decay_ratio))


@torch.no_grad()
def evaluate(model, val_loader, device):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for x, y in val_loader:
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        total_loss += loss.item() * y.numel()
        total_tokens += y.numel()
    model.train()
    return total_loss / total_tokens


def train_model(pe_type: str, train_cfg: TrainConfig):
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)

    device = torch.device(train_cfg.device)
    print(f"\n{'='*60}")
    print(f"Training model with PE type: {pe_type}")
    print(f"Device: {device}")
    print(f"{'='*60}")

    model_cfg = ModelConfig(pe_type=pe_type)
    model = TransformerLM(model_cfg).to(device)
    print(f"Parameters: {model.count_parameters():,}")

    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")

    train_tokens = load_wikitext2(tokenizer, "train")
    val_tokens = load_wikitext2(tokenizer, "validation")

    train_ds = TokenizedDataset(train_tokens, train_cfg.max_seq_len)
    val_ds = TokenizedDataset(val_tokens, train_cfg.max_seq_len)

    train_loader = DataLoader(
        train_ds, batch_size=train_cfg.batch_size, shuffle=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=train_cfg.batch_size, shuffle=False, drop_last=True
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.learning_rate,
        weight_decay=train_cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    max_steps = train_cfg.epochs * len(train_loader)
    step = 0
    best_val_loss = float("inf")
    history = {"train_loss": [], "val_loss": [], "val_ppl": [], "step": []}

    os.makedirs(train_cfg.checkpoint_dir, exist_ok=True)
    os.makedirs(train_cfg.results_dir, exist_ok=True)

    model.train()
    for epoch in range(train_cfg.epochs):
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{train_cfg.epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            lr = get_lr(step, train_cfg.warmup_steps, max_steps, train_cfg.learning_rate)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            _, loss = model(x, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

            pbar.set_postfix(loss=f"{loss.item():.3f}", lr=f"{lr:.1e}")
            step += 1

            if step % train_cfg.eval_interval == 0:
                val_loss = evaluate(model, val_loader, device)
                val_ppl = math.exp(val_loss)
                history["train_loss"].append(loss.item())
                history["val_loss"].append(val_loss)
                history["val_ppl"].append(val_ppl)
                history["step"].append(step)
                print(
                    f"\n  Step {step}: val_loss={val_loss:.4f}, val_ppl={val_ppl:.2f}"
                )

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    ckpt_path = os.path.join(
                        train_cfg.checkpoint_dir, f"best_{pe_type}.pt"
                    )
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "model_config": model_cfg.__dict__,
                            "step": step,
                            "val_loss": val_loss,
                        },
                        ckpt_path,
                    )

    final_val_loss = evaluate(model, val_loader, device)
    final_val_ppl = math.exp(final_val_loss)
    print(f"\nFinal: val_loss={final_val_loss:.4f}, val_ppl={final_val_ppl:.2f}")

    results = {
        "pe_type": pe_type,
        "final_val_loss": final_val_loss,
        "final_val_ppl": final_val_ppl,
        "best_val_loss": best_val_loss,
        "best_val_ppl": math.exp(best_val_loss),
        "total_steps": step,
        "params": model.count_parameters(),
        "history": history,
    }

    results_path = os.path.join(train_cfg.results_dir, f"train_{pe_type}.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    return model, results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pe_type",
        type=str,
        choices=PE_TYPES + ["all"],
        default="all",
        help="Which PE type to train (or 'all')",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_cfg = TrainConfig(
        epochs=args.epochs,
        device=args.device,
        batch_size=args.batch_size,
        seed=args.seed,
    )

    pe_types = PE_TYPES if args.pe_type == "all" else [args.pe_type]

    all_results = {}
    for pe in pe_types:
        _, results = train_model(pe, train_cfg)
        all_results[pe] = results

    summary_path = os.path.join(train_cfg.results_dir, "training_summary.json")
    with open(summary_path, "w") as f:
        json.dump(
            {pe: {k: v for k, v in r.items() if k != "history"} for pe, r in all_results.items()},
            f,
            indent=2,
        )

    print("\n" + "=" * 60)
    print("Training Summary")
    print("=" * 60)
    for pe, r in all_results.items():
        print(f"  {pe:12s}: val_ppl={r['final_val_ppl']:.2f} (best={r['best_val_ppl']:.2f})")


if __name__ == "__main__":
    main()
