"""Turn the best model into a small file that runs without PyTorch.

    python training/export.py ettin-encoder-17m-s1

The table of word pieces holds three quarters of all weights. There, each weight becomes one byte
instead of four. The validation notes show that this costs nothing, and that doing it with every
weight would.
"""

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from measure import score

# Otherwise transformers asks the hub for faster code at every step, and would run what it gets.
os.environ["USE_HUB_KERNELS"] = "NO"

from transformers import AutoModelForTokenClassification, AutoTokenizer

from authpilot.guardrails.name_finder import FOLDER, NameFinder
from data import fixed

ROOT = Path(__file__).parents[1]


class Scores(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits


def measure(folder: Path) -> dict[str, float]:
    find, notes = NameFinder(folder), fixed("validation")
    return score(notes, [find(note.text) for note in notes])


def main(run: str) -> None:
    source = ROOT / "data/name-finder" / run
    model = AutoModelForTokenClassification.from_pretrained(source, attn_implementation="eager")
    example = AutoTokenizer.from_pretrained(source)("Seen by Maria.", return_tensors="pt")
    names = ["input_ids", "attention_mask"]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        full, all_ = Path(folder), Path(folder) / "all"
        length = torch.export.Dim("length", min=2, max=512)
        program = torch.export.export(
            Scores(model.eval()),
            tuple(example[name] for name in names),
            dynamic_shapes=[{1: length}, {1: length}],
        )
        torch.onnx.export(
            program,
            f=full / "model.onnx",
            input_names=names,
            output_names=["scores"],
            external_data=False,
        )
        shutil.copy(source / "tokenizer.json", full)
        versions = {"as trained": full, "word pieces in one byte": FOLDER, "all in one byte": all_}
        for target, kinds in ((FOLDER, ["Gather"]), (all_, None)):
            target.mkdir(exist_ok=True)
            quantize_dynamic(
                full / "model.onnx",
                target / "model.onnx",
                weight_type=QuantType.QInt8,
                op_types_to_quantize=kinds,
            )
            shutil.copy(source / "tokenizer.json", target)
        result = {"run": run, "versions": {}}
        for name, place in versions.items():
            size = (place / "model.onnx").stat().st_size
            result["versions"][name] = {"megabytes": round(size / 1e6, 1), **measure(place)}
    (ROOT / "training/results/export.json").write_text(
        json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    for name, version in result["versions"].items():
        print(f"{name}: {version['megabytes']} MB, F1 {version['f1']:.4f}")


if __name__ == "__main__":
    main(sys.argv[1])
