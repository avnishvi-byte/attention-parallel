"""Make the four animated pictures shown at the top of the README.

Each picture is a plain SVG file with SMIL <animate> tags, so GitHub plays it
without any JavaScript. Run from the repository root:

    python3 analysis/make_animations.py

The files are written to docs/. Everything uses 8 words (w1 to w8) so every
square of the 8 x 8 grid can be seen.
"""
import os

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs")

INK = "#1f2328"        # main text
MUTED = "#57606a"      # secondary text
EMPTY = "#eef1f4"      # a square that is not filled yet
LINE = "#d0d7de"       # borders
FETCH = "#ffd8a8"      # highlight: this word is being fetched from slow memory
STEP = "#fff1c9"       # highlight: the step that is running now
WORKERS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]  # threads / GPUs 1 to 4
FILL = WORKERS[0]
FONT = "-apple-system,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,Consolas,'Courier New',monospace"
N = 8  # words in every picture


# ---------- small helpers ----------

def num(x):
    s = f"{x:.4f}".rstrip("0").rstrip(".")
    return s if s else "0"


def steps(attr, pairs, dur):
    """Jump `attr` to each value at each time. pairs = [(seconds, value), ...], first time 0."""
    times = ";".join(num(t / dur) for t, _ in pairs)
    values = ";".join(str(v) for _, v in pairs)
    return (f'<animate attributeName="{attr}" values="{values}" keyTimes="{times}" '
            f'calcMode="discrete" dur="{num(dur)}s" repeatCount="indefinite"/>')


def show(on, off, dur):
    """Visible from `on` to `off` seconds, inside a loop of `dur` seconds."""
    pairs = [(0, 0), (max(on, 0.001), 1)]
    if off < dur:
        pairs.append((off, 0))
    return steps("opacity", pairs, dur)


def rect(x, y, w, h, fill, rx=4, stroke="none", sw=0, opacity=1, anim=""):
    return (f'<rect x="{num(x)}" y="{num(y)}" width="{num(w)}" height="{num(h)}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}" opacity="{opacity}">{anim}</rect>')


def text(x, y, s, size=13, fill=INK, weight="normal", anchor="start", font=FONT, anim=""):
    return (f'<text x="{num(x)}" y="{num(y)}" font-family="{font}" font-size="{size}" '
            f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{s}{anim}</text>')


def svg(w, h, body):
    return (f'<?xml version="1.0" encoding="UTF-8"?>\n'
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">\n'
            + rect(0.5, 0.5, w - 1, h - 1, "#ffffff", rx=12, stroke=LINE, sw=1) + "\n"
            + "\n".join(body) + "\n</svg>\n")


class Grid:
    """An 8 x 8 grid: row r = the asking word (query), column c = the word looked at (key)."""

    def __init__(self, x0, y0, cell, gap):
        self.x0, self.y0, self.cell, self.gap = x0, y0, cell, gap

    def xy(self, r, c):
        step = self.cell + self.gap
        return self.x0 + c * step, self.y0 + r * step

    def size(self):
        return N * (self.cell + self.gap) - self.gap

    def row_label_xy(self, r):
        x, y = self.xy(r, 0)
        return self.x0 - 10, y + self.cell / 2 + 4

    def col_label_xy(self, c):
        x, y = self.xy(0, c)
        return x + self.cell / 2, self.y0 - 9

    def background(self):
        out = []
        for r in range(N):
            for c in range(N):
                x, y = self.xy(r, c)
                out.append(rect(x, y, self.cell, self.cell, EMPTY, stroke=LINE, sw=1))
        return out

    def labels(self, row_marks=None):
        out = []
        for i in range(N):
            x, y = self.row_label_xy(i)
            out.append(text(x, y, f"w{i + 1}", 12, MUTED, anchor="end"))
            if row_marks:
                out.append(rect(x - 30, y - 9, 6, 10, row_marks[i], rx=2))
            x, y = self.col_label_xy(i)
            out.append(text(x, y, f"w{i + 1}", 12, MUTED, anchor="middle"))
        return out

    def row_pill(self, r, anim, color=FETCH):
        x, y = self.row_label_xy(r)
        return rect(x - 22, y - 13, 26, 18, color, opacity=0, anim=anim)

    def col_pill(self, c, anim, color=FETCH):
        x, y = self.col_label_xy(c)
        return rect(x - 13, y - 13, 26, 18, color, opacity=0, anim=anim)

    def square(self, r, c, color, anim):
        x, y = self.xy(r, c)
        return rect(x, y, self.cell, self.cell, color, anim=anim)


# ---------- picture 1: the problem ----------

def picture_grid():
    dur, start, per = 11.0, 0.5, 0.12
    QKV = [("q", "#0072B2"), ("k", "#E69F00"), ("v", "#009E73")]
    body = [text(24, 36, "The problem: every word looks at every word", 18, weight="bold")]

    # part A: what q, k, v, d and L are
    body.append(rect(24, 56, 712, 150, "#f6f8fa", rx=8, stroke=LINE, sw=1))
    body.append(text(40, 80, "First, every word becomes 3 lists of numbers:", 13, INK, "bold"))
    for i, (name, color) in enumerate(QKV):
        y = 100 + i * 30
        body.append(text(40, y + 13, f"w3 → {name}", 13, INK, "bold", font=MONO))
        for j in range(16):
            body.append(rect(100 + j * 12, y, 10, 18, color, rx=2))
        body.append(text(100 + 16 * 12 + 6, y + 13, "... 64 numbers", 12, MUTED))
    defs = [
        ("q", " = query: what this word is looking for"),
        ("k", " = key: what this word offers, like a label"),
        ("v", " = value: the information this word hands over"),
        ("d", " = 64: how many numbers are in each list"),
        ("L", " = how many words there are (8 here)"),
    ]
    for i, (name, rest) in enumerate(defs):
        y = 88 + i * 22
        body.append(text(400, y, f'<tspan font-weight="bold" fill="{INK}">{name}</tspan>{rest}', 13, MUTED))
    body.append(text(40, 196, "Q, K and V are these lists for all L words, stacked into tables of L rows x d columns.",
                     12, MUTED))

    # part B: the grid of comparisons
    g = Grid(100, 268, 26, 4)
    body += [text(g.x0 + g.size() / 2, 232, "word being looked at (its k) →", 12, MUTED, anchor="middle"),
             text(40, 246, "asking (its q) ↓", 12, MUTED)]
    # row highlight drawn first so the label sits on top of it
    for r in range(N):
        on = start + r * N * per
        body.append(g.row_pill(r, show(on, on + N * per, dur), color="#cfe3f3"))
    body += g.background() + g.labels()
    for r in range(N):
        for c in range(N):
            on = start + (r * N + c) * per
            body.append(g.square(r, c, FILL, show(on, dur, dur)))
    cap_y = g.y0 + g.size() + 26
    for r in range(N):
        on = start + r * N * per
        body.append(text(40, cap_y, f"now: q of w{r + 1} is compared with the k of w1, w2, ... w8", 13, INK,
                         anim=show(on, on + N * per, dur)))
    body.append(text(40, cap_y, "done: 64 comparisons, one per square", 13, INK,
                     anim=show(start + N * N * per, dur, dur)))
    tx, ty = 380, 276
    lines = [
        ("Each square is one comparison:", "bold"),
        ("score = q of the asking word · k of the other word", "normal"),
        ("(· means: multiply the 64 pairs of numbers, add up)", "normal"),
        ("", ""),
        ("8 words → 8 × 8 = 64 squares", "normal"),
        ("real test: 8,192 words → 67 million squares", "normal"),
        ("", ""),
        ("Then each row is turned into percentages (softmax)", "normal"),
        ("and used to mix the v lists of all the words.", "normal"),
        ("", ""),
        ("All four versions compute this same grid.", "bold"),
        ("They differ in who fills the squares, and how fast.", "normal"),
    ]
    for i, (s, w) in enumerate(lines):
        if s:
            body.append(text(tx, ty + i * 20, s, 13, INK if w == "bold" else MUTED, w))
    return svg(760, cap_y + 22, body)


# ---------- picture 2: OpenMP ----------

def picture_openmp():
    dur, start, per = 9.0, 0.5, 0.3
    g = Grid(100, 112, 26, 4)
    owner = [r // 2 for r in range(N)]  # schedule(static): thread t gets rows 2t and 2t+1
    body = [text(24, 36, "Version 1, cpu_omp: CPU threads share out the rows", 18, weight="bold"),
            text(g.x0 + g.size() / 2, 74, "word being looked at (keys) →", 12, MUTED, anchor="middle"),
            text(g.x0 - 10, 88, "asking ↓", 12, MUTED, anchor="end")]
    body += g.background() + g.labels(row_marks=[WORKERS[t] for t in owner])
    for r in range(N):
        t = owner[r]
        for c in range(N):
            k = (r - 2 * t) * N + c  # position of this square in its thread's own list
            on = start + k * per
            body.append(g.square(r, c, WORKERS[t], show(on, dur, dur)))
    tx, ty = 380, 120
    body.append(text(tx, ty, "#pragma omp parallel for  hands out the rows:", 13, INK, "bold"))
    for t in range(4):
        y = ty + 26 + t * 22
        body.append(rect(tx, y - 11, 14, 14, WORKERS[t], rx=3))
        body.append(text(tx + 22, y, f"thread {t + 1} → rows w{2 * t + 1} and w{2 * t + 2}", 13, MUTED))
    more = [
        ("All 4 threads work at the same time, so the", "normal"),
        ("64 squares take 16 steps instead of 64.", "normal"),
        ("", ""),
        ("Real run (L = 2,048 words): 16 threads are", "bold"),
        ("14.3× faster than 1 thread (12.2 ms).", "bold"),
    ]
    for i, (s, w) in enumerate(more):
        if s:
            body.append(text(tx, ty + 130 + i * 20, s, 13, INK if w == "bold" else MUTED, w))
    return svg(760, 370, body)


# ---------- picture 3: naive vs tiled CUDA ----------

def picture_naive_vs_tiled():
    dur = 12.0
    unit = 1.6  # pixels of bar per fetch
    body = [text(24, 36, "Versions 2 and 3: naive vs tiled CUDA", 18, weight="bold"),
            text(24, 58, "Before a GPU thread can fill a square it must fetch the two words from slow (global) "
                 "memory. Fewer fetches = faster.", 13, MUTED)]
    panels = [
        (Grid(90, 168, 22, 3), "gpu_naive", ["every square fetches its own 2 words,",
                                               "so each word is fetched 8 times"]),
        (Grid(540, 168, 22, 3), "gpu_tiled", ["a 4 × 4 tile fetches 4 + 4 words once into fast",
                                               "shared memory; its 16 squares reuse them"]),
    ]
    for g, title, sub in panels:
        body.append(text(g.x0 - 40, 98, title, 15, INK, "bold", font=MONO))
        body.append(text(g.x0 - 40, 118, sub[0], 12, MUTED))
        body.append(text(g.x0 - 40, 134, sub[1], 12, MUTED))

    # naive: one row of 8 squares at a time, 16 fetches each, 1 second each
    g = panels[0][0]
    t0, wave, fetch_t = 0.5, 1.0, 0.6
    for r in range(N):
        s = t0 + r * wave
        body.append(g.row_pill(r, show(s, s + fetch_t, dur)))
        for c in range(N):
            body.append(g.col_pill(c, show(s, s + fetch_t, dur)))
    body += g.background() + g.labels()
    bar_pairs = [(0, 0)]
    for r in range(N):
        s = t0 + r * wave
        for c in range(N):
            body.append(g.square(r, c, FILL, show(s + fetch_t, dur, dur)))
        bar_pairs.append((s + fetch_t, num((r + 1) * 16 * unit)))
    naive_done = t0 + N * wave

    # tiled: one 4 x 4 tile at a time, 8 fetches each, so half the time of a naive row
    g = panels[1][0]
    t0, wave, fetch_t = 0.5, 0.5, 0.3
    tiles = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for i, (tr, tc) in enumerate(tiles):
        s = t0 + i * wave
        for k in range(4):
            body.append(g.row_pill(tr * 4 + k, show(s, s + fetch_t, dur)))
            body.append(g.col_pill(tc * 4 + k, show(s, s + fetch_t, dur)))
    body += g.background() + g.labels()
    tile_pairs = [(0, 0)]
    for i, (tr, tc) in enumerate(tiles):
        s = t0 + i * wave
        for r in range(tr * 4, tr * 4 + 4):
            for c in range(tc * 4, tc * 4 + 4):
                body.append(g.square(r, c, FILL, show(s + fetch_t, dur, dur)))
        x, y = g.xy(tr * 4, tc * 4)
        side = 4 * (g.cell + g.gap) - g.gap
        body.append(rect(x - 3, y - 3, side + 6, side + 6, "none", rx=5, stroke=INK, sw=2, opacity=0,
                         anim=show(s, s + wave, dur)))
        tile_pairs.append((s + fetch_t, num((i + 1) * 8 * unit)))
    tiled_done = t0 + len(tiles) * wave

    # fetch counters under each grid
    for (g, _, _), pairs, total, done in [(panels[0], bar_pairs, 128, naive_done),
                                          (panels[1], tile_pairs, 32, tiled_done)]:
        y = g.y0 + g.size() + 30
        body.append(text(g.x0 - 40, y, "fetches from slow memory", 12, MUTED))
        body.append(rect(g.x0 - 40, y + 8, 128 * unit, 14, EMPTY, rx=3))
        body.append(rect(g.x0 - 40, y + 8, 0, 14, "#d9822b", rx=3, anim=steps("width", pairs, dur)))
        body.append(text(g.x0 - 40 + 128 * unit + 10, y + 20, f"{total} fetches", 13, INK, "bold",
                         anim=show(done, dur, dur)))
        body.append(text(g.x0 - 40, y + 44, f"✓ finished after {total} fetches", 13, INK, "bold",
                         anim=show(done, dur, dur)))
    body.append(text(24, 506, "Same answer, 4× fewer trips to slow memory. The real code uses 16 × 16 tiles; "
                     "measured 5.4× faster than naive at L = 8,192 (A100).", 13, INK))
    return svg(900, 524, body)


# ---------- picture 4: MPI + CUDA ----------

def picture_mpi():
    dur = 13.0
    g = Grid(90, 132, 24, 4)
    owner = [r // 2 for r in range(N)]  # GPU i owns rows 2i and 2i+1
    phases = [(0.0, 3.0), (3.0, 6.0), (6.0, 9.6), (9.6, dur)]
    body = [text(24, 36, "Version 4, mpi_gpu: split the rows over 4 GPUs (one MPI rank each)", 18,
                 weight="bold"),
            text(g.x0 + g.size() / 2, 96, "word being looked at (keys) →", 12, MUTED, anchor="middle"),
            text(g.x0 - 10, 110, "asking ↓", 12, MUTED, anchor="end")]

    # step list at the bottom, the running step is highlighted
    steps_txt = [
        "1. Split: each GPU makes only its own 2 rows of Q, K and V.",
        "2. Share: MPI_Allgather sends every GPU's K and V words to all the others.",
        "3. Compute: all 4 GPUs run the tiled kernel on their own rows at the same time.",
        "4. Done: each GPU filled 1/4 of the squares.",
    ]
    sy = 396
    for i, s in enumerate(steps_txt):
        a, b = phases[i]
        body.append(rect(18, sy + i * 24 - 16, 600, 22, STEP, opacity=0, anim=show(a, b, dur)))
        body.append(text(28, sy + i * 24, s, 13, INK))
    body.append(text(28, sy + 4 * 24 + 8, "Measured at L = 8,192 on V100s: 2 GPUs 1.9×, 4 GPUs 2.4× faster than 1 GPU. "
                     "Not 4×, because step 2 takes time.", 12, MUTED))

    # grid: rows outlined in their GPU colour, filled during step 3
    body += g.background() + g.labels(row_marks=[WORKERS[o] for o in owner])
    a3, b3 = phases[2]
    for r in range(N):
        for c in range(N):
            on = a3 + 0.4 + c * 0.35
            body.append(g.square(r, c, WORKERS[owner[r]], show(on, dur, dur)))
    for i in range(4):
        x, y = g.xy(2 * i, 0)
        h = 2 * (g.cell + g.gap) - g.gap
        body.append(rect(x - 3, y - 2, g.size() + 6, h + 4, "none", rx=5, stroke=WORKERS[i], sw=2))

    # GPU boxes: which K and V words each GPU holds
    bx, by, bh = 370, 132, 50
    body.append(text(bx, 110, "K and V words each GPU holds", 12, MUTED))
    for i in range(4):
        y = by + i * (bh + 6)
        body.append(rect(bx, y, 440, bh, "#ffffff", rx=6, stroke=WORKERS[i], sw=2))
        body.append(text(bx + 12, y + 22, f"GPU {i + 1}", 13, INK, "bold"))
        body.append(text(bx + 12, y + 38, f"rank {i}", 11, MUTED))
        for j in range(N):
            cx = bx + 80 + j * 44
            src = owner[j]
            body.append(rect(cx, y + 12, 38, 26, EMPTY, rx=4, stroke=LINE, sw=1))
            # own words are there from the start; the others arrive during step 2, one sender at a time
            anim = "" if src == i else show(phases[1][0] + 0.3 + src * 0.6, dur, dur)
            body.append(rect(cx, y + 12, 38, 26, WORKERS[src], rx=4, anim=anim))
            body.append(text(cx + 19, y + 30, f"w{j + 1}", 12, "#ffffff" if src == 0 else INK, "bold", anchor="middle",
                             anim=anim))
    return svg(830, 520, body)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pictures = {
        "1_attention_grid.svg": picture_grid(),
        "2_openmp_rows.svg": picture_openmp(),
        "3_naive_vs_tiled.svg": picture_naive_vs_tiled(),
        "4_mpi_split.svg": picture_mpi(),
    }
    for name, content in pictures.items():
        path = os.path.join(OUT_DIR, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
