"""Visualizes real GPT-2 attention computed by our own CUDA kernel.

Step 1, extract (needs internet, PyTorch and transformers; run on a laptop or Colab):
    python analysis/gpt2_heatmap.py extract
    writes results/gpt2/meta.json, one LxxHyy.qkv.bin per head (input for the kernel)
    and one LxxHyy.torch.bin per head (PyTorch's own attention probabilities).

Step 2, kernel (on a GPU node; job_gpu.slurm does this when results/gpt2 exists):
    ./bin/gpu_attention --load results/gpt2/L04H03.qkv.bin --causal \
        --dump-probs results/gpt2/L04H03.kernel.bin

Step 3, plot (numpy and matplotlib only):
    python analysis/gpt2_heatmap.py plot
    writes results/gpt2_attention.png and results/gpt2_compare.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np

SENTENCE = "The cat sat on the mat because it was tired"
INK, MUTED, SURFACE = "#0b0b0b", "#52514e", "#fcfcfb"


def head_name(layer, head):
    return f"L{layer:02d}H{head:02d}"


def write_qkv(path, q, k, v):
    L, d = q.shape
    with open(path, "wb") as f:
        np.array([L, d], dtype=np.int32).tofile(f)
        for m in (q, k, v):
            np.ascontiguousarray(m, dtype=np.float32).tofile(f)


def write_matrix(path, m):
    with open(path, "wb") as f:
        np.array(m.shape, dtype=np.int32).tofile(f)
        np.ascontiguousarray(m, dtype=np.float32).tofile(f)


def read_matrix(path):
    with open(path, "rb") as f:
        rows, cols = np.fromfile(f, dtype=np.int32, count=2)
        return np.fromfile(f, dtype=np.float32, count=rows * cols).reshape(rows, cols)


def extract(args):
    import torch
    from transformers import GPT2Model, GPT2TokenizerFast

    out = Path(args.dir)
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    model = GPT2Model.from_pretrained("gpt2", attn_implementation="eager").eval()
    n_embd, n_head = model.config.n_embd, model.config.n_head
    d = n_embd // n_head

    # c_attn produces [Q | K | V] for all heads in one (L, 3 * n_embd) tensor.
    captured = {}
    hooks = [
        model.h[layer].attn.c_attn.register_forward_hook(
            lambda module, inputs, output, layer=layer: captured.__setitem__(layer, output.detach()))
        for layer in args.layers
    ]
    encoded = tokenizer(args.sentence, return_tensors="pt")
    with torch.no_grad():
        result = model(**encoded, output_attentions=True)
    for hook in hooks:
        hook.remove()

    tokens = [tokenizer.decode([t]) for t in encoded.input_ids[0]]
    for layer in args.layers:
        q, k, v = captured[layer][0].split(n_embd, dim=-1)
        for head in args.heads:
            cols = slice(head * d, (head + 1) * d)
            name = head_name(layer, head)
            write_qkv(out / f"{name}.qkv.bin", q[:, cols].numpy(), k[:, cols].numpy(), v[:, cols].numpy())
            write_matrix(out / f"{name}.torch.bin", result.attentions[layer][0, head].numpy())

    meta = {"sentence": args.sentence, "tokens": tokens, "layers": args.layers, "heads": args.heads}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"{len(tokens)} tokens: {tokens}")
    print(f"Wrote {len(args.layers) * len(args.heads)} heads to {out}/")
    print("Next: run bin/gpu_attention --load ... --causal --dump-probs ... for every *.qkv.bin "
          "(job_gpu.slurm does this), then run the plot step.")


def label_axes(ax, labels, show_y, show_x):
    ticks = range(len(labels))
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels if show_y else [], fontsize=7)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels if show_x else [], fontsize=7, rotation=90)
    ax.tick_params(length=0, colors=MUTED)


def plot(args):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    src = Path(args.dir)
    meta = json.loads((src / "meta.json").read_text())
    labels = [t.strip() for t in meta["tokens"]]
    layers, heads = meta["layers"], meta["heads"]

    missing = [head_name(l, h) for l in layers for h in heads
               if not (src / f"{head_name(l, h)}.kernel.bin").exists()]
    if missing:
        raise SystemExit(f"Kernel output missing for {', '.join(missing)}. Run bin/gpu_attention "
                         "--load <file>.qkv.bin --causal --dump-probs <file>.kernel.bin first.")

    plt.rcParams.update({"figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                         "text.color": INK, "font.size": 9, "figure.dpi": 150})

    fig, axes = plt.subplots(len(layers), len(heads), figsize=(2.9 * len(heads) + 1, 2.9 * len(layers)),
                             squeeze=False)
    print(f"{'head':8s} {'max |kernel - pytorch|':>24s}")
    worst = 0.0
    for r, layer in enumerate(layers):
        for c, head in enumerate(heads):
            name = head_name(layer, head)
            kernel = read_matrix(src / f"{name}.kernel.bin")
            torch_probs = read_matrix(src / f"{name}.torch.bin")
            diff = float(np.abs(kernel - torch_probs).max())
            worst = max(worst, diff)
            print(f"{name:8s} {diff:24.2e}")

            ax = axes[r][c]
            image = ax.imshow(kernel, cmap="Blues", vmin=0.0, vmax=1.0)
            ax.set_title(f"layer {layer}, head {head}\nmax diff {diff:.1e}", fontsize=8)
            label_axes(ax, labels, show_y=c == 0, show_x=r == len(layers) - 1)
    fig.colorbar(image, ax=axes, shrink=0.6, label="attention probability")
    fig.suptitle(f'GPT-2 attention from our CUDA kernel: "{meta["sentence"]}"\n'
                 "rows = query word, columns = word it attends to", fontsize=10)
    fig.savefig(Path(args.out) / "gpt2_attention.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Worst difference over all heads: {worst:.2e}")

    layer, head = args.compare if (args.compare[0] in layers and args.compare[1] in heads) \
        else (layers[0], heads[0])
    name = head_name(layer, head)
    kernel = read_matrix(src / f"{name}.kernel.bin")
    torch_probs = read_matrix(src / f"{name}.torch.bin")
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8))
    panels = [(kernel, "our CUDA kernel", "Blues", 1.0),
              (torch_probs, "PyTorch (transformers)", "Blues", 1.0),
              (np.abs(kernel - torch_probs), "|difference|", "Oranges", None)]
    for i, (ax, (matrix, title, cmap, vmax)) in enumerate(zip(axes, panels)):
        image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=vmax)
        ax.set_title(title, fontsize=9)
        label_axes(ax, labels, show_y=i == 0, show_x=True)
        fig.colorbar(image, ax=ax, shrink=0.75)
    fig.suptitle(f"Layer {layer}, head {head}: max difference {np.abs(kernel - torch_probs).max():.1e}",
                 fontsize=10)
    fig.savefig(Path(args.out) / "gpt2_compare.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {args.out}/gpt2_attention.png and {args.out}/gpt2_compare.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)

    p_extract = sub.add_parser("extract", help="save GPT-2 Q, K, V and PyTorch probabilities")
    p_extract.add_argument("--dir", default="results/gpt2")
    p_extract.add_argument("--sentence", default=SENTENCE)
    p_extract.add_argument("--layers", type=int, nargs="+", default=[0, 4, 11])
    p_extract.add_argument("--heads", type=int, nargs="+", default=[0, 3, 5])
    p_extract.set_defaults(func=extract)

    p_plot = sub.add_parser("plot", help="draw heatmaps from the kernel output")
    p_plot.add_argument("--dir", default="results/gpt2")
    p_plot.add_argument("--out", default="results")
    # Layer 4, head 3 sends most of the attention of "it" to "cat".
    p_plot.add_argument("--compare", type=int, nargs=2, default=[4, 3], metavar=("LAYER", "HEAD"),
                        help="head shown side by side with PyTorch")
    p_plot.set_defaults(func=plot)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
