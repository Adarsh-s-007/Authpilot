"""Fine-tune a small pretrained language model to find names.

    python training/train.py jhu-clsp/ettin-encoder-17m --seed 1 --save

It uses the graphics card if there is one. The course of the training goes to
training/results/<run>.json, and with --save the best version to data/name-finder/<run>.
"""

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from measure import score

# Otherwise transformers asks the hub for faster code at every step, and would run what it gets.
os.environ["USE_HUB_KERNELS"] = "NO"

from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

from authpilot.guardrails.name_finder import spans_of
from data import Note, Writer, fixed

ROOT = Path(__file__).parents[1]
IGNORED = -100  # what the loss skips: padding and the marks around a text


def collate(notes: list[Note], tokenizer):
    """Tokens of a batch, and for each token 1 if it belongs to a name."""
    batch = tokenizer(
        [note.text for note in notes],
        return_offsets_mapping=True,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=192,
    )
    offsets = batch.pop("offset_mapping")
    labels = torch.full(offsets.shape[:2], IGNORED)
    for row, note in enumerate(notes):
        for column, (start, end) in enumerate(offsets[row].tolist()):
            if end > start:
                labels[row, column] = int(any(a < end and b > start for a, b in note.names))
    batch.pop("token_type_ids", None)
    return batch, labels, offsets


@torch.no_grad()
def predict(model, tokenizer, notes: list[Note], device: str):
    """The names that the model finds, and its loss."""
    model.eval()
    found, losses = [], []
    for i in range(0, len(notes), 64):
        some = notes[i : i + 64]
        batch, labels, offsets = collate(some, tokenizer)
        logits = model(**batch.to(device)).logits.float()
        losses.append(
            torch.nn.functional.cross_entropy(
                logits.flatten(0, 1), labels.to(device).flatten(), ignore_index=IGNORED
            ).item()
        )
        likely = logits.softmax(-1)[..., 1].cpu().tolist()
        found += [
            spans_of(note.text, offsets[row].tolist(), likely[row]) for row, note in enumerate(some)
        ]
    return found, float(np.mean(losses))


def train(
    name: str, seed: int, epochs: int, rate: float, size: int, share: float, save: bool
) -> dict:
    random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForTokenClassification.from_pretrained(name, num_labels=2).to(device)
    writer, validation = Writer("train", seed), fixed("validation")
    per_epoch = [writer.epoch() for _ in range(epochs)]
    if share < 1:  # for the learning curve
        per_epoch = [notes[: int(len(notes) * share)] for notes in per_epoch]
    steps = sum(-(-len(notes) // size) for notes in per_epoch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    run = f"{name.split('/')[-1]}-s{seed}" + (f"-{share:.0%}".rstrip("%") if share < 1 else "")
    history, best, step, started = [], -1.0, 0, time.perf_counter()
    for epoch, notes in enumerate(per_epoch, 1):
        loader = DataLoader(notes, size, shuffle=True, collate_fn=lambda b: collate(b, tokenizer))
        recent = []
        for batch, labels, _ in loader:
            model.train()
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                logits = model(**batch.to(device)).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float().flatten(0, 1), labels.to(device).flatten(), ignore_index=IGNORED
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            recent.append(loss.item())
            step += 1
            if step % max(1, steps // 20) and step != steps:
                continue
            found, validation_loss = predict(model, tokenizer, validation, device)
            result = score(validation, found)
            history.append(
                {
                    "step": step,
                    "epoch": epoch,
                    "loss": float(np.mean(recent)),
                    "validation_loss": validation_loss,
                    **{key: result[key] for key in ("recall", "precision", "f1")},
                }
            )
            print({k: round(v, 4) for k, v in history[-1].items()}, flush=True)
            recent = []
            if result["f1"] > best:
                best = result["f1"]
                weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    seconds = time.perf_counter() - started
    if save:
        model.load_state_dict(weights)
        folder = ROOT / "data/name-finder" / run
        model.save_pretrained(folder)
        tokenizer.save_pretrained(folder)
    memory = torch.cuda.max_memory_allocated() / 1e9 if device == "cuda" else 0
    summary = {
        "model": name,
        "seed": seed,
        "parameters": sum(p.numel() for p in model.parameters()),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "gpu_memory_gb": round(memory, 2),
        "seconds": round(seconds, 1),
        "notes_per_epoch": len(per_epoch[0]),
        "epochs": epochs,
        "learning_rate": rate,
        "batch_size": size,
        "best_f1": best,
        "history": history,
    }
    results = ROOT / "training/results"
    results.mkdir(exist_ok=True)
    (results / f"{run}.json").write_text(
        json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    print(run, {k: v for k, v in summary.items() if k != "history"})
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--rate", type=float, default=5e-5)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--share", type=float, default=1.0, help="share of the training notes")
    parser.add_argument("--save", action="store_true", help="keep the best version")
    a = parser.parse_args()
    train(a.model, a.seed, a.epochs, a.rate, a.batch, a.share, a.save)
