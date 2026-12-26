"""
art_common.py  -  helpers shared by art1_alphabet.py and art2_alphabet.py
=========================================================================
Nothing in this file is part of the ART algorithms themselves.  It only contains:
  * dataset loading            (english_alphabet_art1_14_datasets.csv)
  * a live "training monitor"  (figure that is redrawn while the net trains)
  * result / evaluation plots  (recognition grids, accuracy bars ...)
  * tiny drawing helpers       (used to draw the architecture pictures)

Dataset facts (see the dataset description):
  13 rows x 11 columns = 143 pixels per character, 9 letters A,B,C,D,E,J,K,Q,X
  TRAIN_01..09 : training fonts      TEST_01..03 : held-out test fonts
  EVAL_01      : final evaluation    NOISY_01    : 7 random bit-flips / character
"""
import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

ROWS, COLS = 13, 11
N_PIX = ROWS * COLS
LETTERS = ["A", "B", "C", "D", "E", "J", "K", "Q", "X"]
TRAIN_IDS = [f"TRAIN_{i:02d}" for i in range(1, 10)]
TEST_IDS = [f"TEST_{i:02d}" for i in range(1, 4)]
EVAL_ID = "EVAL_01"
NOISY_ID = "NOISY_01"


# --------------------------------------------------------------------------- data
def load_dataset(csv_path):
    """Read the CSV.  Returns {dataset_id: dict(X=(9,143) float array of -1/+1,
    y=list of letters, font=str, split=str)} in file order."""
    df = pd.read_csv(csv_path)
    feat = [f"p{i:03d}" for i in range(1, N_PIX + 1)]
    sets = {}
    for ds_id, g in df.groupby("dataset_id", sort=False):
        sets[ds_id] = dict(X=g[feat].to_numpy(dtype=float),
                           y=g["letter"].astype(str).tolist(),
                           font=str(g["source_font"].iloc[0]),
                           split=str(g["split"].iloc[0]))
    return sets


def to_img(v):
    """143-vector (numpy or torch) -> 13x11 image."""
    return np.asarray(v, dtype=float).reshape(ROWS, COLS)


def make_mosaic(images, n_cols, pad=1, fill=0.5):
    """Tile many small images into one big image (for the cluster gallery)."""
    h, w = (images[0].shape if len(images) else (ROWS, COLS))
    n_rows = max(1, int(np.ceil(len(images) / n_cols)))
    M = np.full((n_rows * (h + pad) + pad, n_cols * (w + pad) + pad), fill, dtype=float)
    for k, im in enumerate(images):
        r, c = divmod(k, n_cols)
        M[pad + r * (h + pad): pad + r * (h + pad) + h,
          pad + c * (w + pad): pad + c * (w + pad) + w] = im
    return M


def norm01(im):
    im = np.asarray(im, dtype=float)
    return im / im.max() if im.max() > 0 else im


# ------------------------------------------------------------------ live monitor
class Monitor:
    """Collects every event of the algorithm and (optionally) redraws a live figure.

    update_mode : 'step'    -> redraw after every logged algorithm step   (slow, very detailed)
                  'pattern' -> redraw after every presented pattern       (default)
                  'epoch'   -> redraw only at the end of each epoch
    """

    def __init__(self, title, outdir, live, pause, update_mode, step_rows, analog,
                 extra_rows=(), tpl_cmap="gray_r", v_title="F1 activation", tpl_title="winner template"):
        self.title, self.outdir, self.pause, self.mode = title, outdir, pause, update_mode
        self.step_rows, self.analog, self.extra_rows = step_rows, analog, list(extra_rows)
        self.tpl_cmap, self.v_title, self.tpl_title = tpl_cmap, v_title, tpl_title
        self.live = live and matplotlib.get_backend().lower() not in ("agg", "pdf", "svg", "ps", "cairo")
        self.events, self.epoch_stats = [], []
        self.epoch, self.pat, self.letter, self.font = 0, 0, "", ""
        self.n_pat = 0
        self.imgs = dict(s=np.zeros((ROWS, COLS)), v=np.zeros((ROWS, COLS)), tpl=np.zeros((ROWS, COLS)))
        self.get_templates = lambda: []        # set by the program -> list of (cluster_idx, 13x11 image)
        self.fig = None
        os.makedirs(outdir, exist_ok=True)
        if self.live:
            plt.ion()
            self.fig = plt.figure(figsize=(17, 9.2))
            try:
                self.fig.canvas.manager.set_window_title(title)
            except Exception:
                pass

    # ---- logging ---------------------------------------------------------
    def begin_pattern(self, epoch, pat, n_pat, letter, font, s):
        self.epoch, self.pat, self.n_pat, self.letter, self.font = epoch, pat, n_pat, letter, font
        self.imgs = dict(s=to_img(s), v=np.zeros((ROWS, COLS)), tpl=np.zeros((ROWS, COLS)))

    def log(self, stage, text="", **vals):
        ev = dict(idx=len(self.events), epoch=self.epoch, pat=self.pat, stage=stage, text=text)
        ev.update(vals)
        self.events.append(ev)
        if self.mode == "step":
            self.draw()

    def set_images(self, v=None, tpl=None):
        if v is not None:
            self.imgs["v"] = to_img(v)
        if tpl is not None:
            self.imgs["tpl"] = to_img(tpl)

    def pattern_done(self):
        if self.mode in ("pattern", "step"):
            self.draw()

    def epoch_done(self, stats):
        self.epoch_stats.append(stats)
        plot_event_traces(self.events_of(stats["epoch"]), self.step_rows, self.analog, self.extra_rows,
                          f"{self.title} - epoch {stats['epoch']}",
                          os.path.join(self.outdir, f"epoch_{stats['epoch']:02d}_signals.png"))
        zoom = [e for e in self.events_of(stats["epoch"]) if e["pat"] <= 8]
        plot_event_traces(zoom, self.step_rows, self.analog, self.extra_rows,
                          f"{self.title} - epoch {stats['epoch']}, zoom on the first 8 patterns",
                          os.path.join(self.outdir, f"epoch_{stats['epoch']:02d}_signals_zoom.png"))
        self.draw()

    def events_of(self, epoch):
        return [e for e in self.events if e["epoch"] == epoch]

    # ---- drawing ---------------------------------------------------------
    def draw(self):
        if not self.live:
            return
        fig = self.fig
        fig.clf()
        gs = GridSpec(3, 6, figure=fig, hspace=0.42, wspace=0.45, left=0.085, right=0.985, top=0.93, bottom=0.06)
        # row 0 : images
        for k, (key, ttl, cmap) in enumerate([("s", f"input s  (letter {self.letter}, {self.font})", "gray_r"),
                                              ("v", self.v_title, self.tpl_cmap),
                                              ("tpl", self.tpl_title, self.tpl_cmap)]):
            ax = fig.add_subplot(gs[0, k])
            ax.imshow(self.imgs[key], cmap=cmap, vmin=0, vmax=max(1e-9, self.imgs[key].max()))
            ax.set_title(ttl, fontsize=9)
            ax.set_xticks([]); ax.set_yticks([])
        ax = fig.add_subplot(gs[0, 3:])
        tpls = self.get_templates()
        ax.imshow(make_mosaic([norm01(t) for _, t in tpls], 10), cmap="gray_r", vmin=0, vmax=1)
        for k, (ci, _) in enumerate(tpls):
            r, c = divmod(k, 10)
            ax.text(1 + c * (COLS + 1), 1 + r * (ROWS + 1), str(ci + 1), color="red", fontsize=7, va="top")
        ax.set_title(f"F2 cluster templates  ({len(tpls)} committed nodes)", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ev = self.events_of(self.epoch)
        # row 1 : signal traces
        ax = fig.add_subplot(gs[1, 0:3])
        x = [e["idx"] for e in ev]
        for k, (key, lab) in enumerate(self.step_rows):
            y = np.array([e.get(key, np.nan) for e in ev], dtype=float)
            ax.step(x, y * 0.8 + 1.2 * (len(self.step_rows) - 1 - k), where="post", label=lab)
        ax.set_yticks([1.2 * (len(self.step_rows) - 1 - k) + 0.4 for k in range(len(self.step_rows))])
        ax.set_yticklabels([l for _, l in self.step_rows])
        ax.set_title(f"epoch {self.epoch}: gain / reset signals (one tick = one algorithm event)", fontsize=9)
        ax.grid(alpha=0.3)
        ax = fig.add_subplot(gs[1, 3:6])
        a = self.analog
        ax.plot(x, [e.get(a["key"], np.nan) for e in ev], ".-", ms=3, label=a["label"])
        ax.plot(x, [e.get(a["thr_key"], np.nan) for e in ev], "r--", label=a["thr_label"])
        ax.set_title(f"epoch {self.epoch}: {a['label']} vs {a['thr_label']}", fontsize=9)
        ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
        # row 2 : training curves + text
        ep = [s["epoch"] for s in self.epoch_stats]
        ax = fig.add_subplot(gs[2, 0:2])
        ax.plot(ep, [s["clusters"] for s in self.epoch_stats], "o-", label="clusters used")
        ax.plot(ep, [s["resets"] for s in self.epoch_stats], "s-", label="resets (R pulses)")
        ax.set_title("training curves per epoch", fontsize=9); ax.set_xlabel("epoch", fontsize=8)
        ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = fig.add_subplot(gs[2, 2:4])
        ax.plot(ep, [100 * s["train_acc"] for s in self.epoch_stats], "o-", label="train")
        ax.plot(ep, [100 * s["test_acc"] for s in self.epoch_stats], "s-", label="test (TEST_01..03)")
        ax.set_ylim(0, 105); ax.set_title("recognition accuracy % (frozen net)", fontsize=9)
        ax.set_xlabel("epoch", fontsize=8); ax.legend(fontsize=8); ax.grid(alpha=0.3)
        ax = fig.add_subplot(gs[2, 4:6]); ax.axis("off")
        lines = [e["text"] for e in ev if e["pat"] == self.pat and e["text"]][-9:]
        ax.text(0, 1, f"epoch {self.epoch}   pattern {self.pat}/{self.n_pat}\n\n" + "\n".join(lines),
                va="top", family="monospace", fontsize=8)
        fig.suptitle(self.title, fontsize=12, fontweight="bold")
        fig.canvas.draw_idle()
        plt.pause(self.pause)


# ------------------------------------------------------------- result figures
def plot_event_traces(events, step_rows, analog, extra_rows, title, path):
    """Per-epoch figure of the gain/reset signals (R, G1, G2 for ART1 ...)."""
    nrows = len(step_rows) + 1 + len(extra_rows)
    fig, axs = plt.subplots(nrows, 1, figsize=(13, 1.35 * nrows + 1), sharex=True)
    x = [e["idx"] for e in events]
    for ax, (key, lab) in zip(axs, step_rows):
        ax.step(x, [e.get(key, np.nan) for e in events], where="post", lw=1.2)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center"); ax.set_ylim(-0.15, 1.2); ax.grid(alpha=0.3)
    ax = axs[len(step_rows)]
    ax.plot(x, [e.get(analog["key"], np.nan) for e in events], ".-", ms=3, label=analog["label"])
    ax.plot(x, [e.get(analog["thr_key"], np.nan) for e in events], "r--", label=analog["thr_label"])
    ax.set_ylabel(analog["label"], rotation=0, ha="right", va="center"); ax.legend(fontsize=8, loc="lower left"); ax.grid(alpha=0.3)
    for ax, (key, lab) in zip(axs[len(step_rows) + 1:], extra_rows):
        ax.plot(x, [e.get(key, np.nan) for e in events], ".-", ms=3)
        ax.set_ylabel(lab, rotation=0, ha="right", va="center"); ax.grid(alpha=0.3)
    # light vertical lines at the start of each pattern
    starts = [e["idx"] for i, e in enumerate(events) if i == 0 or events[i - 1]["pat"] != e["pat"]]
    for ax in axs:
        for s in starts:
            ax.axvline(s, color="grey", lw=0.4, alpha=0.5)
    axs[-1].set_xlabel("algorithm event index inside the epoch (grey lines = new input pattern)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_training_summary(stats, title, path, extra_keys=()):
    ep = [s["epoch"] for s in stats]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(ep, [s["clusters"] for s in stats], "o-", label="clusters used")
    axs[0].plot(ep, [s["resets"] for s in stats], "s-", label="resets")
    for k, lab in extra_keys:
        axs[0].plot(ep, [s[k] for s in stats], "^-", label=lab)
    axs[0].set_title("clusters / resets per epoch"); axs[0].legend()
    axs[1].plot(ep, [100 * s["train_acc"] for s in stats], "o-", label="train")
    axs[1].plot(ep, [100 * s["test_acc"] for s in stats], "s-", label="test")
    axs[1].set_ylim(0, 105); axs[1].set_title("accuracy % after each epoch"); axs[1].legend()
    axs[2].bar(ep, [s["unclustered"] for s in stats])
    axs[2].set_title("patterns that could not be clustered")
    for ax in axs:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_recognition_grid(title, inputs, matched, templates, true, pred, path, tpl_label="stored template"):
    """3 rows x 9 columns: what we showed / what the net 'saw' (x or u) / template of the winner."""
    n = len(inputs)
    fig, axs = plt.subplots(3, n, figsize=(1.45 * n + 1.2, 5.6))
    for i in range(n):
        for r, (img, cmap) in enumerate([(inputs[i], "gray_r"), (matched[i], "gray_r"), (templates[i], "gray_r")]):
            ax = axs[r, i]
            ax.imshow(img, cmap=cmap, vmin=0, vmax=max(1e-9, np.max(img)))
            ax.set_xticks([]); ax.set_yticks([])
        ok = pred[i] == true[i]
        col = "green" if ok else ("darkorange" if pred[i] == "?" else "red")
        axs[0, i].set_title(f"{true[i]} -> {pred[i]}", color=col, fontsize=11, fontweight="bold")
    axs[0, 0].set_ylabel("input", fontsize=9)
    axs[1, 0].set_ylabel("net 'sees'", fontsize=9)
    axs[2, 0].set_ylabel(tpl_label, fontsize=9)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_accuracy_summary(names, accs, rejected, title, path):
    fig, ax = plt.subplots(figsize=(9, 4))
    bars = ax.bar(names, [100 * a for a in accs], color="steelblue")
    for b, a, r in zip(bars, accs, rejected):
        ax.text(b.get_x() + b.get_width() / 2, 100 * a + 1, f"{100 * a:.0f}%" + (f"\n({r} rej.)" if r else ""), ha="center", fontsize=9)
    ax.set_ylim(0, 118); ax.set_ylabel("recognition accuracy %"); ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=20); ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_cluster_gallery(templates, labels, title, path, cols=10):
    """templates: list of (cluster_idx, image); labels: dict cluster_idx -> letter."""
    n = len(templates)
    rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(1.3 * cols, 1.6 * rows + 0.6), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for k, (ci, im) in enumerate(templates):
        ax = axs[k // cols, k % cols]
        ax.imshow(norm01(im), cmap="gray_r", vmin=0, vmax=1)
        ax.set_title(f"F2 node {ci + 1}\nlabel '{labels.get(ci, '?')}'", fontsize=8)
    fig.suptitle(title); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


# ------------------------------------------------------------ drawing helpers
def node(ax, xy, text, r=0.42, fc="white", ec="black", fs=10, lw=1.6, square=False):
    if square:
        ax.add_patch(Rectangle((xy[0] - r, xy[1] - r), 2 * r, 2 * r, fc=fc, ec=ec, lw=lw, zorder=3))
    else:
        ax.add_patch(Circle(xy, r, fc=fc, ec=ec, lw=lw, zorder=3))
    ax.text(xy[0], xy[1], text, ha="center", va="center", fontsize=fs, zorder=4)


def arrow(ax, p, q, rad=0.0, color="black", ls="-", lw=1.4, label=None, lpos=0.5, loff=(0, 0), fs=9,
          shrinkA=24, shrinkB=24, style="-|>"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=13, lw=lw, color=color, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrinkA, shrinkB=shrinkB, zorder=2))
    if label:
        ax.text(p[0] + (q[0] - p[0]) * lpos + loff[0], p[1] + (q[1] - p[1]) * lpos + loff[1], label,
                fontsize=(15 if label in ('+', '-') else fs), fontweight=('bold' if label in ('+', '-') else 'normal'), ha="center", va="center", color=color,
                bbox=dict(fc="white", ec="none", pad=0.6), zorder=5)


def layer_box(ax, x0, y0, x1, y1, label, color="#eef3fb"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0.05,rounding_size=0.3",
                                fc=color, ec="#6c7a99", lw=1.2, zorder=0))
    ax.text(x0 + 0.1, y1 - 0.12, label, fontsize=10, fontweight="bold", va="top", color="#2b3a67")
