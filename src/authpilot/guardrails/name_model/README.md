# The name finder

`model.onnx` marks the names of people in short clinical notes. It is
[Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m) (Weller et al., 2025, MIT license),
fine-tuned for AuthPilot on made-up notes. `tokenizer.json` comes from the same model.

- **Input:** English text of up to a few sentences. `name_finder.py` splits longer ones.
- **Output:** for each piece of a word, how likely it belongs to a name.
- **Made by:** `training/train.py` and `training/export.py`. The course and the results are in
  [the notebook](../../../../notebooks/name-finder.ipynb).
- **Not for:** making real patient data anonymous. It was trained and tested on made-up notes only, and it
  misses some names.
