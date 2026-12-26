"""
ART1 on the English-alphabet dataset  -  teaching version (PyTorch, CPU)
==========================================================================
Follows Fausett, "Fundamentals of Neural Networks" (1993), Sec. 5.2, pp. 227-228,
STEP BY STEP.  Step numbers in the comments below are the book's step numbers.

    python art1_alphabet.py --csv english_alphabet_art1_14_datasets.csv
    python art1_alphabet.py --rho 0.8 --pause 0.3          # slower live plot, higher vigilance
    python art1_alphabet.py --update step --pause 0.5       # redraw after EVERY algorithm step
    python art1_alphabet.py --no-live                       # only save the png files

Data  : CSV values are -1/+1.  ART1 is a BINARY net, so -1 is replaced by 0  (see load_binary()).
Layers: F1(a) input (n=143), F1(b) interface (n=143), F2 cluster units (m).
Supplemental units (book Fig. 5.2):
    G2 = 1 while an input pattern is present      (lets F2 compete)
    G1 = 1 while an input is present AND F2 is inactive  (lets F1(b) copy the input: the 2/3 rule)
    R  = 1 for the instant the vigilance test fails       (reset pulse: inhibits winner J)
"""
import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt

import art_common as C

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)

# =============================== USER PARAMETERS (Step 0) ===============================
CSV_FILE = "english_alphabet_art1_14_datasets.csv"
OUT_DIR = "art1_results"
L = 2.0               # L > 1                    (book Step 0)
RHO = 0.50            # vigilance, 0 < rho <= 1  (book Step 0)
M_CLUSTERS = 50       # number of F2 units available
MAX_EPOCHS = 10       # stopping condition (maximum number of epochs)
SHUFFLE = False       # present patterns in file order (False) or random order each epoch
SEED = 0
RHO_TEST = None       # vigilance used when recognising new data (None -> same as RHO)
# ========================================================================================


def winner(y, tol=1e-9):
    """Index J with the largest signal.  Ties (differences < tol, e.g. several uncommitted nodes that all have
    identical weights) are broken in favour of the SMALLEST index, as the book prescribes (Step 8 comments)."""
    return int(torch.nonzero(y >= y.max() - tol)[0, 0])


def load_binary(csv_path):
    """Read CSV and convert  -1 -> 0  (ART1 needs binary 0/1 input)."""
    sets = C.load_dataset(csv_path)
    for d in sets.values():
        d["X"] = np.where(d["X"] < 0, 0.0, 1.0)
    return sets


class ART1:
    def __init__(self, n, m, L, rho):
        self.n, self.m, self.L, self.rho = n, m, L, rho
        # ---- Step 0 : initialise weights --------------------------------------------
        #   0 < b_ij(0) < L/(L-1+n)   (we use the usual choice 1/(1+n))     t_ji(0) = 1
        self.b = torch.full((n, m), 1.0 / (1.0 + n))      # bottom-up weights  b[i, j] = b_ij
        self.t = torch.ones(m, n)                          # top-down weights   t[j, i] = t_ji
        assert 0 < 1.0 / (1.0 + n) < L / (L - 1 + n)
        self.committed = torch.zeros(m, dtype=torch.bool)  # has node j ever learned a pattern?

    # ------------------------------------------------------------------ Steps 3 - 12
    def present(self, s, learn=True, rho=None, mon=None):
        """Present ONE input vector s (Steps 3-12).  learn=False skips Step 12 (recognition only)."""
        rho = self.rho if rho is None else rho
        log = (lambda *a, **k: mon.log(*a, **k)) if mon else (lambda *a, **k: None)
        nan = float("nan")
        n_reset = 0

        # ---- Step 3 : set activations of all F2 units to zero; F1(a) = input vector s
        y = torch.zeros(self.m)
        # ---- Step 4 : norm of s     ||s|| = sum_i s_i
        norm_s = s.sum()
        # ---- Step 5 : send input from F1(a) to F1(b):   x_i = s_i
        x = s.clone()
        log("Steps 3-5", f"S3-5: input applied, F2 off, ||s||={norm_s:.0f}   G1=1 G2=1 R=0",
            G1=1, G2=1, R=0, ratio=nan, rho=rho)
        # ---- Step 6 : for each F2 node that is not inhibited:   y_j = sum_i b_ij x_i
        y = self.b.t() @ x                                   # (m,)
        if not learn:                                        # recognition only: nodes that never learned cannot win
            y[~self.committed] = -1
        # ---- Step 7 : while reset is true do Steps 8-11
        reset = True
        J = None
        ratio = nan
        while reset:
            # ---- Step 8 : find J such that y_J >= y_j for all j  (tie -> smallest index)
            J = winner(y)
            if y[J] == -1:                                   # every node is inhibited
                log("Step 8", "S8: all F2 nodes inhibited -> pattern cannot be clustered",
                    G1=1, G2=1, R=0, ratio=ratio, rho=rho)
                J = None
                break
            if mon:
                mon.set_images(tpl=self.t[J])
            log("Step 8", f"S8: winner J={J + 1}  y_J={y[J]:.4f}   (F2 active -> G1=0)",
                G1=0, G2=1, R=0, ratio=ratio, rho=rho)
            # ---- Step 9 : recompute activation x of F1(b):   x_i = s_i * t_Ji
            x = s * self.t[J]
            if mon:
                mon.set_images(v=x)
            # ---- Step 10 : norm of x   ||x|| = sum_i x_i
            norm_x = x.sum()
            # ---- Step 11 : test for reset
            ratio = float(norm_x / norm_s)
            if ratio < rho:                                  # ||x||/||s|| < rho  -> reset
                y[J] = -1                                    # inhibit node J and continue (Step 7 again)
                n_reset += 1
                log("Step 11", f"S11: ||x||/||s||={ratio:.3f} < rho={rho}  -> R=1 reset, inhibit node {J + 1}",
                    G1=0, G2=1, R=1, ratio=ratio, rho=rho)
                log("Step 11", "     F2 switched off by reset -> G1=1 again, R=0",
                    G1=1, G2=1, R=0, ratio=ratio, rho=rho)
                reset = True
            else:                                            # ||x||/||s|| >= rho -> resonance
                reset = False
                log("Step 11", f"S11: ||x||/||s||={ratio:.3f} >= rho={rho}  -> resonance, R=0",
                    G1=0, G2=1, R=0, ratio=ratio, rho=rho)

        changed = False
        if J is not None and learn:
            # ---- Step 12 : update the weights of node J (fast learning)
            #      b_iJ(new) = L x_i / (L - 1 + ||x||)        t_Ji(new) = x_i
            b_old, t_old = self.b[:, J].clone(), self.t[J].clone()
            self.b[:, J] = self.L * x / (self.L - 1 + x.sum())
            self.t[J] = x
            self.committed[J] = True
            changed = not (torch.equal(b_old, self.b[:, J]) and torch.equal(t_old, self.t[J]))
            if mon:
                mon.set_images(tpl=self.t[J])
            log("Step 12", f"S12: weights of node {J + 1} updated (changed={changed}), ||t_J||={self.t[J].sum():.0f}",
                G1=0, G2=1, R=0, ratio=ratio, rho=rho)
        # input removed -> all gain units off (start of next Step 3)
        log("input off", "", G1=0, G2=0, R=0, ratio=nan, rho=rho)
        return dict(J=J, x=x, ratio=ratio, resets=n_reset, changed=changed)

    def recognize(self, s, rho=None):
        return self.present(s, learn=False, rho=rho)


# ---------------------------------------------------------------- evaluation helpers
def label_clusters(net, X, y, rho=None):
    """ART1 is unsupervised: name every cluster after the majority letter that it wins on X."""
    votes = {}
    for s, lab in zip(X, y):
        J = net.recognize(s, rho)["J"]
        if J is not None:
            votes.setdefault(J, []).append(lab)
    return {J: max(set(v), key=v.count) for J, v in votes.items()}


def evaluate(net, X, y, cl_labels, rho=None):
    out = dict(pred=[], inp=[], matched=[], tpl=[])
    for s, lab in zip(X, y):
        r = net.recognize(s, rho)
        J = r["J"]
        out["pred"].append(cl_labels.get(J, "?") if J is not None else "?")
        out["inp"].append(C.to_img(s))
        out["matched"].append(C.to_img(r["x"]) if J is not None else np.zeros((C.ROWS, C.COLS)))
        out["tpl"].append(C.to_img(net.t[J]) if J is not None else np.zeros((C.ROWS, C.COLS)))
    out["acc"] = float(np.mean([p == t for p, t in zip(out["pred"], y)]))
    out["rejected"] = sum(p == "?" for p in out["pred"])
    return out


# ------------------------------------------------------------------ architecture figure
def draw_architecture(path):
    """ART1 architecture, drawn after Fausett Fig. 5.1 / 5.2 (basic units + supplemental units)."""
    fig, ax = plt.subplots(figsize=(13, 9))
    ax.set_xlim(0, 13); ax.set_ylim(-1.5, 10); ax.axis("off"); ax.set_aspect("equal")
    ax.set_title("ART1 architecture  (F1(a), F1(b), F2 and supplemental units G1, G2, R)", fontsize=14, fontweight="bold")
    C.layer_box(ax, 2.2, 7.4, 9.0, 9.4, "F2 layer (cluster units)")
    C.layer_box(ax, 2.2, 4.0, 9.0, 6.0, "F1(b) layer (interface units)")
    C.layer_box(ax, 2.2, 0.5, 9.0, 2.5, "F1(a) layer (input units)")
    xs = [3.4, 5.6, 7.8]
    for x, lab in zip(xs, ["Y1", "Yj", "Ym"]):
        C.node(ax, (x, 8.3), lab)
    for x, lab in zip(xs, ["X1", "Xi", "Xn"]):
        C.node(ax, (x, 5.0), lab)
    for x, lab in zip(xs, ["S1", "Si", "Sn"]):
        C.node(ax, (x, 1.5), lab)
    ax.text(4.5, 8.3, "...", fontsize=16, ha="center", va="center"); ax.text(6.7, 8.3, "...", fontsize=16, ha="center", va="center")
    ax.text(4.5, 5.0, "...", fontsize=16, ha="center", va="center"); ax.text(6.7, 5.0, "...", fontsize=16, ha="center", va="center")
    # fully connected F1(b) <-> F2 (thin), highlighted pair Xi <-> Yj
    for xa in xs:
        for xb in xs:
            C.arrow(ax, (xa, 5.4), (xb, 7.9), color="#bbbbbb", lw=0.7, shrinkA=0, shrinkB=0, style="-")
    C.arrow(ax, (5.45, 5.45), (5.45, 7.85), color="#1f4e9c", lw=2, label="b_ij", loff=(-0.4, 0), shrinkA=0, shrinkB=0)
    C.arrow(ax, (5.75, 7.85), (5.75, 5.45), color="#a33", lw=2, label="t_ji", loff=(0.4, 0), shrinkA=0, shrinkB=0)
    for x in xs:                                            # F1(a) -> F1(b), one to one
        C.arrow(ax, (x, 1.95), (x, 4.55), lw=1.6, shrinkA=0, shrinkB=0)
    ax.text(3.55, 3.25, "x_i = s_i  (Step 5)", fontsize=9)
    # supplemental units
    C.node(ax, (11.6, 8.3), "G2", fc="#fff2cc", square=True)
    C.node(ax, (11.6, 5.0), "G1", fc="#fff2cc", square=True)
    C.node(ax, (0.9, 6.6), "R", fc="#fde0e0", square=True)
    # G2 -> F2 (+) ; F1(a) -> G2 (+)
    C.arrow(ax, (11.2, 8.3), (9.0, 8.5), label="+", loff=(0, 0.3), shrinkA=0, shrinkB=2)
    C.arrow(ax, (9.0, 2.0), (11.9, 7.8), rad=-0.35, label="+", lpos=0.8, loff=(0.4, 0), shrinkA=0, shrinkB=0)
    # F1(a) -> G1 (+) ; F2 -> G1 (-) ; G1 -> F1(b) (+)
    C.arrow(ax, (9.0, 1.5), (11.4, 4.6), rad=-0.2, label="+", lpos=0.55, loff=(0.3, -0.1), shrinkA=0, shrinkB=0)
    C.arrow(ax, (9.0, 7.7), (11.3, 5.4), rad=0.2, label="-", lpos=0.55, loff=(0.4, 0), shrinkA=0, shrinkB=0)
    C.arrow(ax, (11.2, 5.0), (9.0, 5.0), label="+", loff=(0, 0.3), shrinkA=0, shrinkB=2)
    # R : F1(a) -> R (+), F1(b) -> R (-), R -> F2 (reset)
    C.arrow(ax, (2.2, 1.2), (0.9, 6.15), rad=-0.3, label="+", lpos=0.45, loff=(-0.35, 0), shrinkA=0, shrinkB=0)
    C.arrow(ax, (2.2, 5.0), (1.3, 6.4), label="-", lpos=0.5, loff=(0, 0.3), shrinkA=0, shrinkB=0)
    C.arrow(ax, (1.0, 7.0), (2.2, 8.3), rad=-0.2, label="+ (reset: inhibit winner J)", lpos=0.35, loff=(-0.1, 0.55), shrinkA=0, shrinkB=0)
    # input arrows
    for x in xs:
        C.arrow(ax, (x, 0.0), (x, 1.05), lw=1.6, shrinkA=0, shrinkB=0)
    ax.text(5.6, 0.1, "input vector s  (binary 0/1, 143 pixels = 13 x 11)", ha="center", fontsize=10, bbox=dict(fc="white", ec="none"))
    ax.text(0.3, -0.55, "G2 = 1 : an input pattern is present (enables F2 to compete)        "
            "G1 = 1 : input present AND F2 inactive (2/3 rule: lets F1(b) copy the input)\n"
            "R = 1 : reset pulse when the vigilance test of Step 11 fails, ||x||/||s|| < rho "
            "(F1(a) excites R, F1(b) inhibits R)",
            fontsize=9, va="top", bbox=dict(fc="#fffbe6", ec="#999"))
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="ART1 alphabet clustering (teaching version)")
    ap.add_argument("--csv", default=CSV_FILE)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--clusters", type=int, default=M_CLUSTERS)
    ap.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--pause", type=float, default=0.05, help="seconds between live-plot refreshes")
    ap.add_argument("--update", choices=["step", "pattern", "epoch"], default="pattern")
    ap.add_argument("--no-live", action="store_true")
    ap.add_argument("--no-show", action="store_true", help="do not open the final figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rho_test = RHO_TEST if RHO_TEST is not None else args.rho
    torch.manual_seed(SEED)

    # ---- the architecture picture
    arch = os.path.join(args.out, "art1_architecture.png")
    draw_architecture(arch)
    print("architecture picture ->", arch)

    # ---- data  (-1 -> 0)
    sets = load_binary(args.csv)
    Xtr = np.concatenate([sets[i]["X"] for i in C.TRAIN_IDS]); ytr = sum([sets[i]["y"] for i in C.TRAIN_IDS], [])
    Xte = np.concatenate([sets[i]["X"] for i in C.TEST_IDS]); yte = sum([sets[i]["y"] for i in C.TEST_IDS], [])
    fonts = sum([[sets[i]["font"]] * len(sets[i]["y"]) for i in C.TRAIN_IDS], [])
    Xtr_t = torch.tensor(Xtr); Xte_t = torch.tensor(Xte)
    n = Xtr.shape[1]
    print(f"training patterns: {len(ytr)}   test patterns: {len(yte)}   n = {n}   rho = {args.rho}")

    net = ART1(n, args.clusters, L, args.rho)
    mon = C.Monitor("ART1 training", args.out, not args.no_live, args.pause, args.update,
                    step_rows=[("G1", "G1"), ("G2", "G2"), ("R", "R")],
                    analog=dict(key="ratio", label="||x|| / ||s||", thr_key="rho", thr_label="vigilance rho"),
                    v_title="F1(b) activation x = s AND t_J", tpl_title="winner template t_J")
    mon.get_templates = lambda: [(j, C.to_img(net.t[j])) for j in range(net.m) if net.committed[j]]

    # ---- Step 1 : while stopping condition is false do Steps 2-13
    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(ytr)).tolist() if SHUFFLE else list(range(len(ytr)))
        resets = changes = unclustered = 0
        # ---- Step 2 : for each training input do Steps 3-12
        for k, idx in enumerate(order, 1):
            mon.begin_pattern(epoch, k, len(order), ytr[idx], fonts[idx], Xtr[idx])
            r = net.present(Xtr_t[idx], learn=True, mon=mon)
            resets += r["resets"]; changes += int(r["changed"]); unclustered += int(r["J"] is None)
            mon.pattern_done()
        # ---- Step 13 : test stopping condition (no weight changes / no reset / max epochs)
        lab = label_clusters(net, Xtr_t, ytr, rho_test)
        tr_acc = evaluate(net, Xtr_t, ytr, lab, rho_test)["acc"]
        te_acc = evaluate(net, Xte_t, yte, lab, rho_test)["acc"]
        stats = dict(epoch=epoch, clusters=int(net.committed.sum()), resets=resets, changes=changes,
                     unclustered=unclustered, train_acc=tr_acc, test_acc=te_acc)
        mon.epoch_done(stats)
        print(f"epoch {epoch:2d}: clusters={stats['clusters']:2d} resets={resets:3d} weight changes={changes:3d} "
              f"train acc={100 * tr_acc:5.1f}%  test acc={100 * te_acc:5.1f}%")
        if changes == 0:
            print("stopping condition: no weight changes during the epoch")
            break

    # ================= final evaluation (frozen network, no learning) =================
    lab = label_clusters(net, Xtr_t, ytr, rho_test)
    print("\ncluster labels (majority letter):", {j + 1: l for j, l in sorted(lab.items())})
    C.plot_training_summary(mon.epoch_stats, "ART1 training summary", os.path.join(args.out, "art1_training_summary.png"))
    C.plot_cluster_gallery(mon.get_templates(), lab, "ART1 learned templates t_J", os.path.join(args.out, "art1_cluster_templates.png"))
    names, accs, rej = [], [], []
    for ds in C.TEST_IDS + [C.EVAL_ID, C.NOISY_ID]:
        d = sets[ds]
        res = evaluate(net, torch.tensor(d["X"]), d["y"], lab, rho_test)
        title = f"ART1 - {ds} ({d['font']})  accuracy {100 * res['acc']:.0f}%   ('?' = rejected by vigilance)"
        C.plot_recognition_grid(title, res["inp"], res["matched"], res["tpl"], d["y"], res["pred"],
                                os.path.join(args.out, f"art1_result_{ds}.png"), "winner template t_J")
        names.append(ds); accs.append(res["acc"]); rej.append(res["rejected"])
        print(f"{ds:9s} {d['font']:28s} accuracy {100 * res['acc']:5.1f}%  predictions: {''.join(res['pred'])}  (true: {''.join(d['y'])})")
    C.plot_accuracy_summary(names, accs, rej, f"ART1 recognition (rho={rho_test})", os.path.join(args.out, "art1_accuracy.png"))
    print(f"\nall figures saved in '{args.out}/'")
    if not args.no_show and mon.live:
        plt.ioff(); plt.show()


if __name__ == "__main__":
    main()
