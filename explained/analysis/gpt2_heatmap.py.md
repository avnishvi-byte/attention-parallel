# analysis/gpt2_heatmap.py

**What this file is for:** visualizing what a real trained language model pays attention to, using our own
CUDA kernel to do the attention math. It has two steps, chosen on the command line:

* `extract`: runs GPT-2 (small: 12 layers, 12 heads per layer, head dimension 64) on the sentence
  "The cat sat on the mat because it was tired" and saves, for a few layers and heads, the Q, K and V that
  GPT-2 computed, plus PyTorch's own attention probabilities. Needs PyTorch, transformers and internet.
* `plot`: reads the probabilities our kernel produced (`gpu_attention --load ... --causal --dump-probs ...`)
  and draws them as heatmaps, comparing every head with PyTorch. Needs only numpy and matplotlib.

**Run:** `python analysis/gpt2_heatmap.py extract`, then (on a GPU node) the kernel, then
`python3 analysis/gpt2_heatmap.py plot`.

**How to read a heatmap:** row = the word doing the looking (the query), column = the word being looked at
(the key), darker = more attention. Each row adds up to 1. The upper right triangle is empty because GPT-2
is causal: a word can only look at itself and earlier words.

## The code, chunk by chunk

### Chunk 1 (lines 1 to 7)

```python
"""Visualizes real GPT-2 attention computed by our own CUDA kernel.

Step 1, extract (needs internet, PyTorch and transformers; run on a laptop or Colab):
    python analysis/gpt2_heatmap.py extract
    writes results/gpt2/meta.json, one LxxHyy.qkv.bin per head (input for the kernel)
    and one LxxHyy.torch.bin per head (PyTorch's own attention probabilities).

```

The module docstring, printed by `--help`. It describes the three steps in order. Step 1 needs internet
because it downloads GPT-2 (about 500 MB) the first time.

### Chunk 2 (lines 8 to 11)

```python
Step 2, kernel (on a GPU node; job_gpu.slurm does this when results/gpt2 exists):
    ./bin/gpu_attention --load results/gpt2/L04H03.qkv.bin --causal \
        --dump-probs results/gpt2/L04H03.kernel.bin

```

Step 2: the exact command that runs our naive kernel on one head, with the causal mask, and writes the
probabilities. `job_gpu.slurm` runs it for every saved head. The backslash continues the command on the next line.

### Chunk 3 (lines 12 to 16)

```python
Step 3, plot (numpy and matplotlib only):
    python analysis/gpt2_heatmap.py plot
    writes results/gpt2_attention.png and results/gpt2_compare.png.
"""

```

Step 3: plotting, and the names of the two output images. Line 15 closes the docstring, line 16 is blank.

### Chunk 4 (lines 17 to 20)

```python
import argparse
import json
from pathlib import Path

```

Standard modules: `argparse` for the command line, `json` for the small `meta.json` file, `Path` for file paths.

### Chunk 5 (lines 21 to 22)

```python
import numpy as np

```

numpy for arrays and reading or writing binary files. PyTorch and matplotlib are imported later, inside the
step that needs them, so the plot step works on a machine without PyTorch.

### Chunk 6 (lines 23 to 26)

```python
SENTENCE = "The cat sat on the mat because it was tired"
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


```

The default sentence (it contains the classic "it" that must be linked to "cat"), and three colours for text,
tick labels and the background. Lines 25 and 26 are blank.

### Chunk 7 (lines 27 to 30)

```python
def head_name(layer, head):
    return f"L{layer:02d}H{head:02d}"


```

`head_name` builds a short file name for a layer and head: layer 4, head 3 gives "L04H03" (`:02d` pads to two
digits). Lines 29 and 30 are blank.

### Chunk 8 (lines 31 to 34)

```python
def write_qkv(path, q, k, v):
    L, d = q.shape
    with open(path, "wb") as f:
        np.array([L, d], dtype=np.int32).tofile(f)
```

`write_qkv` writes the input file for the kernel in the format `common/io.h` reads: first the two integers L
and d as 32-bit integers (`np.int32`), written with `tofile`.

### Chunk 9 (lines 35 to 38)

```python
        for m in (q, k, v):
            np.ascontiguousarray(m, dtype=np.float32).tofile(f)


```

Then Q, K and V, each as 32-bit floats in row-major order. `np.ascontiguousarray` makes sure each matrix is
stored as one contiguous block in row-major order (a slice of a bigger array may not be). Lines 37 and 38 are blank.

### Chunk 10 (lines 39 to 44)

```python
def write_matrix(path, m):
    with open(path, "wb") as f:
        np.array(m.shape, dtype=np.int32).tofile(f)
        np.ascontiguousarray(m, dtype=np.float32).tofile(f)


```

`write_matrix` writes a matrix with its size (two int32 values, rows and columns) followed by the floats. It
is used for PyTorch's probabilities, in the same format that `save_matrix` in `io.h` uses for the kernel's.
Lines 43 and 44 are blank.

### Chunk 11 (lines 45 to 50)

```python
def read_matrix(path):
    with open(path, "rb") as f:
        rows, cols = np.fromfile(f, dtype=np.int32, count=2)
        return np.fromfile(f, dtype=np.float32, count=rows * cols).reshape(rows, cols)


```

`read_matrix` reverses that: read two int32 values for the size, then `rows * cols` floats, and reshape them
into a rows x cols array. Lines 49 and 50 are blank.

### Chunk 12 (lines 51 to 54)

```python
def extract(args):
    import torch
    from transformers import GPT2Model, GPT2TokenizerFast

```

**Step 1, `extract`.** PyTorch and Hugging Face transformers are imported only here. `GPT2Model` is the
transformer itself, `GPT2TokenizerFast` splits text into GPT-2's tokens.

### Chunk 13 (lines 55 to 58)

```python
    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2", attn_implementation="eager").eval()
```

Create the output folder. Load the tokenizer and the pretrained model weights (downloaded the first time and
cached afterwards). `attn_implementation="eager"` selects the plain PyTorch attention code, which can return
the attention probabilities (faster fused versions cannot). `.eval()` switches off training behaviour such as dropout.

### Chunk 14 (lines 59 to 61)

```python
    n_embd, n_head = model.config.n_embd, model.config.n_head
    d = n_embd // n_head

```

GPT-2 small has `n_embd = 768` numbers per token and `n_head = 12` heads, so each head works with
d = 768 / 12 = 64 numbers. Line 61 is blank.

### Chunk 15 (lines 62 to 64)

```python
    # c_attn produces [Q | K | V] for all heads in one (L, 3 * n_embd) tensor.
    captured = {}
    hooks = [
```

In every GPT-2 layer, one linear layer called `c_attn` produces Q, K and V for all 12 heads at once, as one
tensor of shape (L, 3 x 768). To get them we attach a **forward hook**: a function that PyTorch calls
automatically with the output of that layer while the model runs. `captured` will map layer number to output.

### Chunk 16 (lines 65 to 68)

```python
        model.h[layer].attn.c_attn.register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output.detach()))
        for layer in args.layers
    ]
```

One hook per requested layer. The lambda stores `output.detach()` (the tensor without the gradient
bookkeeping) under the layer number. `layer=layer` freezes the current layer number inside each lambda;
without it, every lambda would see the last value of the loop variable. `hooks` keeps the handles so they can
be removed later.

### Chunk 17 (lines 69 to 71)

```python
    encoded = tokenizer(args.sentence, return_tensors="pt")
    with torch.no_grad():
        result = model(**encoded, output_attentions=True)
```

Turn the sentence into token ids (`return_tensors="pt"` gives a PyTorch tensor) and run the model once.
`torch.no_grad()` skips gradient tracking, which is not needed here. `output_attentions=True` asks the model
to also return its attention probabilities, one tensor per layer of shape (batch, heads, L, L).

### Chunk 18 (lines 72 to 74)

```python
    for hook in hooks:
        hook.remove()

```

Remove the hooks so the model is left unchanged. Line 74 is blank.

### Chunk 19 (lines 75 to 77)

```python
    tokens = [tokenizer.decode([t]) for t in encoded.input_ids[0]]
    for layer in args.layers:
        q, k, v = captured[layer][0].split(n_embd, dim=-1)
```

Decode each token id back into its text, giving the labels "The", " cat", " sat", ... (GPT-2 tokens keep the
space in front of a word). For every requested layer, take the captured output for the first (only) sentence,
`[0]`, which has shape (L, 2304), and split it into Q, K and V of 768 columns each.

### Chunk 20 (lines 78 to 80)

```python
        for head in args.heads:
            cols = slice(head * d, (head + 1) * d)
            name = head_name(layer, head)
```

Head h uses columns h x 64 to h x 64 + 63 of Q, K and V. `cols` is that slice, and `name` the file name.

### Chunk 21 (lines 81 to 83)

```python
            write_qkv(out / f"{name}.qkv.bin", q[:, cols].numpy(), k[:, cols].numpy(), v[:, cols].numpy())
            write_matrix(out / f"{name}.torch.bin", result.attentions[layer][0, head].numpy())

```

Write that head's Q, K and V (L x 64 each) to `LxxHyy.qkv.bin`, and PyTorch's probabilities for the same
layer and head (L x L) to `LxxHyy.torch.bin`. `.numpy()` turns the PyTorch tensors into numpy arrays. Line 83
is blank.

### Chunk 22 (lines 84 to 89)

```python
    meta = {"sentence": args.sentence, "tokens": tokens, "layers": args.layers, "heads": args.heads}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(tokens)} tokens: {tokens}")
    print(f"Wrote {len(args.layers) * len(args.heads)} heads to {out}/")
    print("Next: run bin/gpu_attention --load ... --causal --dump-probs ... for every *.qkv.bin "
          "(job_gpu.slurm does this), then run the plot step.")
```

Save the sentence, tokens, layers and heads in `meta.json` (the plot step needs them), and print a summary
with the next step.

### Chunk 23 (lines 90 to 93)

```python


def label_axes(ax, labels, show_y, show_x):
    ticks = range(len(labels))
```

Two blank lines, then `label_axes`, which puts the words on a heatmap's axes. `ticks` are the positions 0 to
L - 1.

### Chunk 24 (lines 94 to 99)

```python
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels if show_y else [], fontsize=7)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels if show_x else [], fontsize=7, rotation=90)
    ax.tick_params(length=0, colors=MUTED)

```

Word labels on the y axis (only for the leftmost column of the grid) and on the x axis (only for the bottom
row, rotated 90 degrees so long words fit), to avoid repeating the same labels on every small heatmap. Tick
marks are hidden (`length=0`) and labels are grey. Line 99 is blank.

### Chunk 25 (lines 100 to 106)

```python

def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

```

**Step 3, `plot`.** Matplotlib is imported here, with the file-only "Agg" backend (no screen needed). Line 106 is blank.

### Chunk 26 (lines 107 to 111)

```python
    src = Path(args.dir)
    meta = json.loads((src / "meta.json").read_text())
    labels = [t.strip() for t in meta["tokens"]]
    layers, heads = meta["layers"], meta["heads"]

```

Read `meta.json`. The labels are the tokens without their leading spaces. Line 111 is blank.

### Chunk 27 (lines 112 to 117)

```python
    missing = [head_name(l, h) for l in layers for h in heads
               if not (src / f"{head_name(l, h)}.kernel.bin").exists()]
    if missing:
        raise SystemExit(f"Kernel output missing for {', '.join(missing)}. Run bin/gpu_attention "
                         "--load <file>.qkv.bin --causal --dump-probs <file>.kernel.bin first.")

```

List every head whose kernel output file is missing. If any are missing, stop with a message that explains
which command to run first (rather than crashing later with a "file not found"). Line 117 is blank.

### Chunk 28 (lines 118 to 120)

```python
    plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": INK, "font.size": 9, "figure.dpi": 150})

```

Chart style: background colour, dark text, 9 point font, 150 dpi. Line 120 is blank.

### Chunk 29 (lines 121 to 124)

```python
    fig, axes = plt.subplots(len(layers), len(heads), figsize=(2.9 * len(heads) + 1, 2.9 * len(layers)),
                             squeeze=False)
    print(f"{'head':8s} {'max |kernel - pytorch|':>24s}")
    worst = 0.0
```

A grid of small plots with one row per layer and one column per head (3 x 3 by default). `squeeze=False`
keeps `axes` a 2D array even for a single row or column. Print the header of the comparison table and start
the worst difference at 0.

### Chunk 30 (lines 125 to 129)

```python
    for r, layer in enumerate(layers):
        for c, head in enumerate(heads):
            name = head_name(layer, head)
            kernel = read_matrix(src / f"{name}.kernel.bin")
            torch_probs = read_matrix(src / f"{name}.torch.bin")
```

For every layer and head: read our kernel's probabilities and PyTorch's probabilities for that head.

### Chunk 31 (lines 130 to 133)

```python
            diff = float(np.abs(kernel - torch_probs).max())
            worst = max(worst, diff)
            print(f"{name:8s} {diff:24.2e}")

```

The largest absolute difference between the two matrices, kept as a running maximum and printed. For FP32 this
is around 1e-7, which proves our kernel computes the same attention as GPT-2. Line 133 is blank.

### Chunk 32 (lines 134 to 137)

```python
            ax = axes[r][c]
            image = ax.imshow(kernel, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_title(f"layer {layer}, head {head}\nmax diff {diff:.1e}", fontsize=8)
            label_axes(ax, labels, show_y=c == 0, show_x=r == len(layers) - 1)
```

Draw our kernel's matrix as a heatmap in the cell of the grid, with a blue scale fixed from 0 to 1 so all heads
are comparable, a title with the layer, head and difference, and the word labels.

### Chunk 33 (lines 138 to 140)

```python
    fig.colorbar(image, ax=axes, shrink=0.6, label="attention probability")
    fig.suptitle(f'GPT-2 attention from our CUDA kernel: "{meta["sentence"]}"\n'
                 "rows = query word, columns = word it attends to", fontsize=10)
```

One shared colour bar for the whole grid, and an overall title explaining what rows and columns mean.

### Chunk 34 (lines 141 to 144)

```python
    fig.savefig(Path(args.out) / "gpt2_attention.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Worst difference over all heads: {worst:.2e}")

```

Save `gpt2_attention.png` (`bbox_inches="tight"` trims empty margins), close the figure, and print the worst
difference over all heads. Line 144 is blank.

### Chunk 35 (lines 145 to 147)

```python
    layer, head = args.compare if (args.compare[0] in layers and args.compare[1] in heads) \
        else (layers[0], heads[0])
    name = head_name(layer, head)
```

Choose the head for the side by side figure: the `--compare` head (layer 4, head 3 by default) if it was
extracted, otherwise the first one.

### Chunk 36 (lines 148 to 150)

```python
    kernel = read_matrix(src / f"{name}.kernel.bin")
    torch_probs = read_matrix(src / f"{name}.torch.bin")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
```

Read both matrices for that head and create a figure with three panels.

### Chunk 37 (lines 151 to 153)

```python
    panels = [(kernel, "our CUDA kernel", "Blues", 1.0),
              (torch_probs, "PyTorch (transformers)", "Blues", 1.0),
              (np.abs(kernel - torch_probs), "|difference|", "Oranges", None)]
```

The three panels: our kernel (blue, 0 to 1), PyTorch (blue, 0 to 1), and the absolute difference (orange, with
its own automatic scale because the values are tiny).

### Chunk 38 (lines 154 to 158)

```python
    for i, (ax, (matrix, title, cmap, vmax)) in enumerate(zip(axes, panels)):
        image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        label_axes(ax, labels, show_y=i == 0, show_x=True)
        fig.colorbar(image, ax=ax, shrink=0.75)
```

Draw each panel with its title, word labels and its own colour bar. Words appear on the y axis only in the
first panel.

### Chunk 39 (lines 159 to 165)

```python
    fig.suptitle(f"Layer {layer}, head {head}: max difference {np.abs(kernel - torch_probs).max():.1e}",
                 fontsize=10)
    fig.savefig(Path(args.out) / "gpt2_compare.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}/gpt2_attention.png and {args.out}/gpt2_compare.png")


```

The overall title shows the head and the max difference, then the figure is saved as `gpt2_compare.png` and
closed. Lines 164 and 165 are blank.

### Chunk 40 (lines 166 to 169)

```python
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

```

`main` builds the command line interface. The docstring is shown as the description, with its line breaks kept
(`RawDescriptionHelpFormatter`). `add_subparsers` creates the two sub-commands; one of them is required. Line
169 is blank.

### Chunk 41 (lines 170 to 172)

```python
    p_extract = sub.add_parser("extract", help="save GPT-2 Q, K, V and PyTorch probabilities")
    p_extract.add_argument("--dir", default="results/gpt2")
    p_extract.add_argument("--sentence", default=SENTENCE)
```

The `extract` sub-command and its options: where to write (`--dir`), and which sentence.

### Chunk 42 (lines 173 to 176)

```python
    p_extract.add_argument("--layers", type=int, nargs="+", default=[0, 4, 11])
    p_extract.add_argument("--heads", type=int, nargs="+", default=[0, 3, 5])
    p_extract.set_defaults(func=extract)

```

Which layers and heads to save (several numbers each, `nargs="+"`), by default layers 0, 4, 11 and heads 0, 3, 5,
which gives a 3 x 3 grid that includes layer 4, head 3. `set_defaults(func=extract)` connects the sub-command
to its function. Line 176 is blank.

### Chunk 43 (lines 177 to 179)

```python
    p_plot = sub.add_parser("plot", help="draw heatmaps from the kernel output")
    p_plot.add_argument("--dir", default="results/gpt2")
    p_plot.add_argument("--out", default="results")
```

The `plot` sub-command: where the files are (`--dir`) and where to write the images (`--out`).

### Chunk 44 (lines 180 to 184)

```python
    # Layer 4, head 3 sends most of the attention of "it" to "cat".
    p_plot.add_argument("--compare", type=int, nargs=2, default=[4, 3], metavar=("LAYER", "HEAD"),
                        help="head shown side by side with PyTorch")
    p_plot.set_defaults(func=plot)

```

`--compare` takes two numbers, a layer and a head. The default is layer 4, head 3, the head in which "it" puts
84% of its attention on "cat". Line 184 is blank.

### Chunk 45 (lines 185 to 188)

```python
    args = parser.parse_args()
    args.func(args)


```

Parse the command line and call the function of the chosen step. Lines 187 and 188 are blank.

### Chunk 46 (lines 189 to 190)

```python
if __name__ == "__main__":
    main()
```

Run `main()` when the file is executed as a script.

## What the GPT-2 heatmaps show

* **Layer 0, head 5:** almost a diagonal: each word mostly looks at itself.
* **Many heads in deeper layers:** most attention goes to the first token "The". This is a known habit of
  GPT-2 (often called an attention sink): when a head has nothing useful to look at, it parks its attention
  on the first token.
* **Layer 4, head 3:** "it" puts 84% of its attention on "cat": the model has linked the pronoun to the
  right noun. This head was found by checking all 144 heads for the one where "it" looks at "cat" the most.

## Questions the professor might ask

1. **How do you know your kernel computes the same thing as GPT-2?**
   For every head, the max difference between our kernel's probabilities and PyTorch's is about 1e-7, which
   is FP32 rounding. The mask and the 1 / sqrt(64) scaling match GPT-2's.
2. **Why use GPT-2 and not a bigger model?**
   GPT-2 small is open, downloads in a minute, runs on a laptop CPU, and uses d = 64 exactly like our
   benchmarks. Bigger models use the same attention math.
3. **Why do you need the causal mask?**
   GPT-2 generates text left to right, so during training each word was only allowed to see earlier words.
   Without the mask our probabilities would not match GPT-2's.
4. **Why hook `c_attn` instead of recomputing Q, K, V?**
   The hook captures exactly the numbers GPT-2 used, including everything before attention (embeddings,
   layer norm, earlier layers). Recomputing them by hand would be error prone.
5. **Does "it" always attend to the right noun?**
   No. Different heads do different jobs, and only some heads track references like this. The point of the
   visualization is to see that the attention of a trained model has clear structure.
