"""
ART2 on the English-alphabet dataset  -  teaching version (PyTorch, CPU)
==========================================================================
Follows Fausett, "Fundamentals of Neural Networks" (1993), Sec. 5.3, pp. 252-254,
STEP BY STEP.  Step numbers in the comments are the book's step numbers.

    python art2_alphabet.py --csv english_alphabet_art1_14_datasets.csv
    python art2_alphabet.py --learning slow --epochs 30
    python art2_alphabet.py --binary-input          # feed 0/1 instead of the raw -1/+1 values
    python art2_alphabet.py --update step --pause 0.5
    python art2_alphabet.py --no-live

Data : ART2 accepts analog vectors, so by default the CSV values (-1/+1) are used as they are.
       The noise-suppression function f(x) (x if x >= theta else 0) removes the negative
       (background) components in the F1 layer.  Use --binary-input to feed 0/1 instead.

Layer F1 (units W, X, U, V, P, Q) is updated with the equations of page 252, F2 units are Y_j.
Analogues of ART1's G1, G2, R  (ART2 has no separate gain units; normalisation does that job):
    input gate   (~G2) = 1 while an input vector is present
    F2-active gate(~not G1) = 1 once a winner J exists  (top-down term d*t_Ji is switched on)
    R            = 1 when ||r|| < rho - e  (reset);  ||r|| itself is plotted against rho - e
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
OUT_DIR = "art2_results"
A_PAR = 10.0          # a : fixed weight  U -> W
B_PAR = 10.0          # b : fixed weight  Q -> V
THETA = 0.05          # noise-suppression threshold, 0 <= theta <= 1/sqrt(n)
C_PAR = 0.1           # c : fixed weight  P -> R
D_PAR = 0.9           # d : activation of winning F2 unit      (c*d/(1-d) <= 1 is required)
E_PAR = 1e-7          # e : small number that prevents division by zero
ALPHA = 0.6           # learning rate
RHO = 0.94            # vigilance (||r|| lies between ~0.75 and 1 for these parameters)
M_CLUSTERS = 40       # number of F2 units
FAST = dict(N_EP=6, N_IT=60)    # fast learning : weights iterate towards equilibrium for every pattern
SLOW = dict(N_EP=25, N_IT=1)    # slow learning : one weight update per presentation, many epochs
WEIGHT_TOL = 1e-4     # Step 11 : stop the N_IT loop when the weights change less than this
SEED = 0
# ========================================================================================


def winner(y, tol=1e-9):
    """Index J with the largest signal.  Ties (differences < tol, e.g. several uncommitted nodes that all have
    identical weights) are broken in favour of the SMALLEST index, as the book prescribes (Step 8 comments)."""
    return int(torch.nonzero(y >= y.max() - tol)[0, 0])


def f(x, theta):
    """Activation function: x if x >= theta else 0."""
    return torch.where(x >= theta, x, torch.zeros_like(x))


def nrm(v):
    return torch.linalg.norm(v)          # Euclidean norm  ||v||


class ART2:
    def __init__(self, n, m, a, b, theta, c, d, e, alpha, rho):
        self.n, self.m = n, m
        self.a, self.b, self.theta, self.c, self.d, self.e, self.alpha, self.rho = a, b, theta, c, d, e, alpha, rho
        assert c * d / (1 - d) <= 1.0, "ART2 requires c*d/(1-d) <= 1"
        # ---- Step 0 (weights, book p. 251) : top-down t_Ji(0) = 0,  bottom-up b_ij(0) <= 1/((1-d) sqrt(n))
        self.B = torch.full((n, m), 1.0 / ((1 - d) * np.sqrt(n)))   # bottom-up b_ij  (B[i, j])
        self.T = torch.zeros(m, n)                                   # top-down  t_ji  (T[j, i])
        self.committed = torch.zeros(m, dtype=torch.bool)

    # ---- F1 layer updates (page 252 equations) --------------------------------------------
    def f1_initial(self, s):
        """Step 3, first block:  u=0, w=s, p=0, x=s/(e+||s||), q=0, v=f(x)."""
        u = torch.zeros(self.n); w = s.clone(); p = torch.zeros(self.n)
        x = s / (self.e + nrm(s)); q = torch.zeros(self.n); v = f(x, self.theta)
        return u, w, p, x, q, v

    def f1_again(self, s, v):
        """Step 3, 'update F1 unit activations again' (no winner yet, so d = 0 and p = u)."""
        u = v / (self.e + nrm(v))
        w = s + self.a * u
        p = u.clone()
        x = w / (self.e + nrm(w))
        q = p / (self.e + nrm(p))
        v = f(x, self.theta) + self.b * f(q, self.theta)
        return u, w, p, x, q, v

    def f1_update_with_winner(self, s, v, J):
        """Step 10 :  u, w, p = u + d t_Ji, x, q, v."""
        u = v / (self.e + nrm(v))
        w = s + self.a * u
        p = u + self.d * self.T[J]
        x = w / (self.e + nrm(w))
        q = p / (self.e + nrm(p))
        v = f(x, self.theta) + self.b * f(q, self.theta)
        return u, w, p, x, q, v

    # ---- Steps 3 - 11 for ONE input vector ------------------------------------------------
    def present(self, s, learn=True, rho=None, n_it=1, mon=None):
        rho = self.rho if rho is None else rho
        log = (lambda *a, **k: mon.log(*a, **k)) if mon else (lambda *a, **k: None)
        nan = float("nan")
        e, d, c = self.e, self.d, self.c
        n_reset = 0

        # ---- Step 3 : update F1 activations (initial pass, then 'again')
        u, w, p, x, q, v = self.f1_initial(s)
        log("Step 3a", "S3: u=0 w=s p=0 x=s/(e+||s||) q=0 v=f(x)", gate_in=1, gate_F2=0, R=0,
            r_norm=nan, thr=rho - e, y_J=nan, nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))
        u, w, p, x, q, v = self.f1_again(s, v)
        if mon:
            mon.set_images(v=u)
        log("Step 3b", f"S3: F1 updated again, ||u||={nrm(u):.3f} (no winner: d=0)", gate_in=1, gate_F2=0, R=0,
            r_norm=nan, thr=rho - e, y_J=nan, nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))
        # ---- Step 4 : signals to F2 units   y_j = sum_i b_ij p_i
        y = self.B.t() @ p
        if not learn:                                              # recognition only: nodes that never learned cannot win
            y[~self.committed] = -1
        # ---- Step 5 : while reset is true do Steps 6-7
        reset = True
        J = None
        r_norm = nan
        while reset:
            # ---- Step 6 : find F2 unit Y_J with the largest signal (tie -> smallest index)
            J = winner(y)
            if y[J] == -1:
                log("Step 6", "S6: all F2 units inhibited -> pattern cannot be clustered", gate_in=1, gate_F2=0, R=0,
                    r_norm=r_norm, thr=rho - e, y_J=-1, nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))
                J = None
                break
            # ---- Step 7 : check for reset
            u = v / (e + nrm(v))
            p = u + d * self.T[J]                                  # top-down signal of the winner is now ON
            r = (u + c * p) / (e + nrm(u) + c * nrm(p))
            r_norm = float(nrm(r))
            if mon:
                mon.set_images(v=u, tpl=self.T[J])
            if r_norm < rho - e:                                   # ||r|| < rho - e : reset
                y[J] = -1                                          # inhibit J, repeat Step 5
                n_reset += 1
                log("Step 7", f"S7: winner J={J + 1} ||r||={r_norm:.4f} < rho-e={rho - e:.4f} -> RESET, inhibit {J + 1}",
                    gate_in=1, gate_F2=1, R=1, r_norm=r_norm, thr=rho - e, y_J=float(self.B[:, J] @ p),
                    nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))
                reset = True
            else:                                                  # ||r|| >= rho - e : resonance
                w = s + self.a * u
                x = w / (e + nrm(w))
                q = p / (e + nrm(p))
                v = f(x, self.theta) + self.b * f(q, self.theta)
                reset = False
                log("Step 7", f"S7: winner J={J + 1} ||r||={r_norm:.4f} >= rho-e={rho - e:.4f} -> resonance",
                    gate_in=1, gate_F2=1, R=0, r_norm=r_norm, thr=rho - e, y_J=float(self.B[:, J] @ p),
                    nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))

        changed = 0.0
        if J is not None and learn:
            # ---- Step 8 : do Steps 9-11 N_IT times
            for it in range(n_it):
                # ---- Step 9 : update weights of the winner
                #      t_Ji = alpha d u_i + {1 + alpha d (d-1)} t_Ji      b_iJ = alpha d u_i + {1 + alpha d (d-1)} b_iJ
                k = 1 + self.alpha * d * (d - 1)
                t_new = self.alpha * d * u + k * self.T[J]
                b_new = self.alpha * d * u + k * self.B[:, J]
                dw = float(max((t_new - self.T[J]).abs().max(), (b_new - self.B[:, J]).abs().max()))
                self.T[J], self.B[:, J] = t_new, b_new
                self.committed[J] = True
                changed = max(changed, dw)
                # ---- Step 10 : update F1 activations
                u, w, p, x, q, v = self.f1_update_with_winner(s, v, J)
                # ---- Step 11 : test stopping condition for weight updates
                if dw < WEIGHT_TOL:
                    break
            if mon:
                mon.set_images(tpl=self.T[J])      # u image stays as it was at resonance (before learning)
            log("Step 9-11", f"S9-11: {it + 1} weight iteration(s), last max|dw|={dw:.2e}", gate_in=1, gate_F2=1, R=0,
                r_norm=r_norm, thr=rho - e, y_J=float(self.B[:, J] @ p),
                nrm_w=float(nrm(w)), nrm_p=float(nrm(p)), nrm_v=float(nrm(v)))
        log("input off", "", gate_in=0, gate_F2=0, R=0, r_norm=nan, thr=rho - e, y_J=nan, nrm_w=nan, nrm_p=nan, nrm_v=nan)
        return dict(J=J, u=u, r_norm=r_norm, resets=n_reset, changed=changed)

    def recognize(self, s, rho=None):
        return self.present(s, learn=False, rho=rho)


# ---------------------------------------------------------------- evaluation helpers
def label_clusters(net, X, y, rho=None):
    votes = {}
    for s, lab in zip(X, y):
        J = net.recognize(s, rho)["J"]
        if J is not None:
            votes.setdefault(J, []).append(lab)
    return {J: max(set(v), key=v.count) for J, v in votes.items()}


def evaluate(net, X, y, cl_labels, rho=None):
    out = dict(pred=[], inp=[], matched=[], tpl=[])
    z = np.zeros((C.ROWS, C.COLS))
    for s, lab in zip(X, y):
        r = net.recognize(s, rho)
        J = r["J"]
        out["pred"].append(cl_labels.get(J, "?") if J is not None else "?")
        out["inp"].append(np.clip(C.to_img(s), 0, None))
        out["matched"].append(C.to_img(r["u"]) if J is not None else z)
        out["tpl"].append(C.to_img(net.T[J].clamp(min=0)) if J is not None else z)
    out["acc"] = float(np.mean([p == t for p, t in zip(out["pred"], y)]))
    out["rejected"] = sum(p == "?" for p in out["pred"])
    return out


# ------------------------------------------------------------------ architecture figure
def draw_architecture(path):
    """ART2 architecture after Fausett Fig. 5.4 (one F1 'slice' i) and Fig. 5.5 (normalisation unit N)."""
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(15, 9), gridspec_kw=dict(width_ratios=[1.7, 1]))
    ax.set_xlim(0, 11); ax.set_ylim(-0.6, 12.5); ax.axis("off"); ax.set_aspect("equal")
    ax.set_title("ART2 architecture  (F1 layer for input component i, and F2 units)", fontsize=13, fontweight="bold")
    P = dict(Y1=(2.6, 11.3), Yj=(5.0, 11.3), Ym=(7.4, 11.3), R=(1.2, 8.6), P=(5.0, 8.0), Q=(8.0, 8.0),
             U=(5.0, 5.0), V=(8.0, 5.0), W=(5.0, 2.0), X=(8.0, 2.0))
    C.layer_box(ax, 1.6, 10.3, 8.4, 12.2, "F2 layer (cluster units Y_j)")
    labels = dict(Y1="Y1", Yj="Yj", Ym="Ym", R="R_i", P="P_i", Q="Q_i", U="U_i", V="V_i", W="W_i", X="X_i")
    for k, xy in P.items():
        C.node(ax, xy, labels[k], fc="#fde0e0" if k == "R" else ("#e8f0ff" if k in "YjY1Ym" else "white"), fs=11, r=0.45)
    ax.text(3.8, 11.3, "...", fontsize=16, ha="center", va="center"); ax.text(6.2, 11.3, "...", fontsize=16, ha="center", va="center")
    # F2 <-> P
    for k in ("Y1", "Yj", "Ym"):
        C.arrow(ax, P[k], P["P"], color="#1f4e9c", rad=0.0, lw=1.2, shrinkA=24, shrinkB=24)
        C.arrow(ax, P["P"], P[k], color="#a33", rad=0.15, lw=1.2, shrinkA=24, shrinkB=24)
    ax.text(4.35, 9.9, "b_ij", color="#1f4e9c", fontsize=10, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(5.55, 9.9, "t_ji", color="#a33", fontsize=10, bbox=dict(fc="white", ec="none", pad=0.5))
    C.arrow(ax, P["P"], P["Q"], label="/(e+||p||)", loff=(0, 0.35), ls="--")
    C.arrow(ax, P["Q"], P["V"], label="b f(q_i)", loff=(0.9, 0))
    C.arrow(ax, P["V"], P["U"], label="/(e+||v||)", loff=(0, 0.35), ls="--")
    C.arrow(ax, P["U"], P["P"], label="", )
    C.arrow(ax, P["U"], P["W"], label="a u_i", loff=(-0.7, 0))
    C.arrow(ax, P["W"], P["X"], label="/(e+||w||)", loff=(0, 0.35), ls="--")
    C.arrow(ax, P["X"], P["V"], label="f(x_i)", loff=(0.8, 0))
    C.arrow(ax, (5.0, 0.2), P["W"], shrinkA=0, label="s_i", loff=(-0.4, 0))
    C.arrow(ax, P["P"], P["R"], rad=-0.1, label="c p_i", loff=(0, 0.35))
    C.arrow(ax, P["U"], P["R"], rad=-0.35, label="", lpos=0.5)
    C.arrow(ax, P["R"], P["Y1"], rad=0.25, color="#a33", label="reset", loff=(-0.5, 0.2))
    ax.text(0.1, 6.0, "R_i:  r = (u + c p)/(e+||u||+c||p||)\nreset if ||r|| < rho - e", fontsize=9,
            bbox=dict(fc="#fff", ec="#999"), va="top")
    ax.text(8.7, 11.0 - 6.6, "dashed arrows =\nnormalisation\n(by unit N, see right)", fontsize=9, va="top",
            bbox=dict(fc="#fffbe6", ec="#999"))
    ax.text(5.0, -0.1, "input component s_i  (-1/+1 pixel value)", ha="center", fontsize=10)
    # ---- right panel : normalisation unit N and layer equations
    ax2.set_xlim(0, 8); ax2.set_ylim(0, 12.5); ax2.axis("off"); ax2.set_aspect("equal")
    ax2.set_title("Normalisation unit N  (Fig. 5.5)", fontsize=12, fontweight="bold")
    N, Ws, Xs = (4.0, 11.0), [(1.2, 8.8), (1.2, 7.0), (1.2, 5.2)], [(6.8, 8.8), (6.8, 7.0), (6.8, 5.2)]
    C.node(ax2, N, "N", r=0.5)
    for w, x, lab in zip(Ws, Xs, ["W_n", "W_i", "W_1"]):
        C.node(ax2, w, lab); C.node(ax2, x, lab.replace("W", "X"))
        C.arrow(ax2, w, N, rad=-0.1); C.arrow(ax2, N, x, rad=-0.1)
    ax2.text(4.0, 3.6, "N computes ||w||; each X_i = w_i /(e+||w||)\n(same idea for P->Q and V->U)", ha="center", fontsize=9)
    eq = ("F1 equations (page 252):\n"
          "  u_i = v_i /(e+||v||)\n"
          "  w_i = s_i + a u_i\n"
          "  p_i = u_i + d t_Ji\n"
          "  x_i = w_i /(e+||w||)\n"
          "  q_i = p_i /(e+||p||)\n"
          "  v_i = f(x_i) + b f(q_i)\n"
          "  f(x) = x if x >= theta else 0\n"
          "F2:  y_j = sum_i b_ij p_i")
    ax2.text(0.2, 2.9, eq, fontsize=9, family="monospace", va="top", bbox=dict(fc="#f5f5f5", ec="#999"))
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="ART2 alphabet clustering (teaching version)")
    ap.add_argument("--csv", default=CSV_FILE)
    ap.add_argument("--out", default=OUT_DIR)
    ap.add_argument("--rho", type=float, default=RHO)
    ap.add_argument("--clusters", type=int, default=M_CLUSTERS)
    ap.add_argument("--learning", choices=["fast", "slow"], default="fast")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--binary-input", action="store_true", help="convert -1 -> 0 as for ART1")
    ap.add_argument("--pause", type=float, default=0.05)
    ap.add_argument("--update", choices=["step", "pattern", "epoch"], default="pattern")
    ap.add_argument("--no-live", action="store_true")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prm = FAST if args.learning == "fast" else SLOW
    n_ep = args.epochs or prm["N_EP"]
    n_it = prm["N_IT"]
    torch.manual_seed(SEED)

    arch = os.path.join(args.out, "art2_architecture.png")
    draw_architecture(arch)
    print("architecture picture ->", arch)

    sets = C.load_dataset(args.csv)
    if args.binary_input:
        for d in sets.values():
            d["X"] = np.where(d["X"] < 0, 0.0, 1.0)
    Xtr = np.concatenate([sets[i]["X"] for i in C.TRAIN_IDS]); ytr = sum([sets[i]["y"] for i in C.TRAIN_IDS], [])
    Xte = np.concatenate([sets[i]["X"] for i in C.TEST_IDS]); yte = sum([sets[i]["y"] for i in C.TEST_IDS], [])
    fonts = sum([[sets[i]["font"]] * len(sets[i]["y"]) for i in C.TRAIN_IDS], [])
    Xtr_t, Xte_t = torch.tensor(Xtr), torch.tensor(Xte)
    n = Xtr.shape[1]
    print(f"{args.learning} learning: N_EP={n_ep} N_IT={n_it}  rho={args.rho}  patterns: train {len(ytr)} test {len(yte)}")

    # ---- Step 0 : parameters
    net = ART2(n, args.clusters, A_PAR, B_PAR, THETA, C_PAR, D_PAR, E_PAR, ALPHA, args.rho)
    mon = C.Monitor("ART2 training", args.out, not args.no_live, args.pause, args.update,
                    step_rows=[("gate_in", "input gate (~G2)"), ("gate_F2", "F2 active (d*t on)"), ("R", "reset R")],
                    analog=dict(key="r_norm", label="||r||", thr_key="thr", thr_label="rho - e"),
                    extra_rows=[("y_J", "winner signal y_J"), ("nrm_w", "||w|| (unit N)"), ("nrm_p", "||p||"), ("nrm_v", "||v||")],
                    tpl_cmap="viridis", v_title="F1 activation u", tpl_title="winner top-down t_J")
    mon.get_templates = lambda: [(j, C.to_img(net.T[j].clamp(min=0))) for j in range(net.m) if net.committed[j]]

    prev = None
    # ---- Step 1 : do Steps 2-12 N_EP times
    for epoch in range(1, n_ep + 1):
        resets = unclustered = 0
        assign = []
        # ---- Step 2 : for each input vector s do Steps 3-11
        for k in range(len(ytr)):
            mon.begin_pattern(epoch, k + 1, len(ytr), ytr[k], fonts[k], np.clip(Xtr[k], 0, None))
            r = net.present(Xtr_t[k], learn=True, n_it=n_it, mon=mon)
            resets += r["resets"]; unclustered += int(r["J"] is None); assign.append(r["J"])
            mon.pattern_done()
        # ---- Step 12 : test stopping condition for number of epochs (+ stable assignments)
        lab = label_clusters(net, Xtr_t, ytr)
        tr_acc = evaluate(net, Xtr_t, ytr, lab)["acc"]
        te_acc = evaluate(net, Xte_t, yte, lab)["acc"]
        stats = dict(epoch=epoch, clusters=int(net.committed.sum()), resets=resets, unclustered=unclustered,
                     train_acc=tr_acc, test_acc=te_acc)
        mon.epoch_done(stats)
        print(f"epoch {epoch:2d}: clusters={stats['clusters']:2d} resets={resets:3d} "
              f"train acc={100 * tr_acc:5.1f}%  test acc={100 * te_acc:5.1f}%")
        if assign == prev and resets == 0:
            print("stopping condition: cluster assignments stable and no resets")
            break
        prev = assign

    # ================= final evaluation (frozen network) =================
    lab = label_clusters(net, Xtr_t, ytr)
    print("\ncluster labels (majority letter):", {j + 1: l for j, l in sorted(lab.items())})
    C.plot_training_summary(mon.epoch_stats, "ART2 training summary", os.path.join(args.out, "art2_training_summary.png"))
    C.plot_cluster_gallery(mon.get_templates(), lab, "ART2 learned top-down weights t_J (positive part)",
                           os.path.join(args.out, "art2_cluster_templates.png"))
    names, accs, rej = [], [], []
    for ds in C.TEST_IDS + [C.EVAL_ID, C.NOISY_ID]:
        d = sets[ds]
        res = evaluate(net, torch.tensor(d["X"]), d["y"], lab)
        title = f"ART2 - {ds} ({d['font']})  accuracy {100 * res['acc']:.0f}%   ('?' = rejected by vigilance)"
        C.plot_recognition_grid(title, res["inp"], res["matched"], res["tpl"], d["y"], res["pred"],
                                os.path.join(args.out, f"art2_result_{ds}.png"), "winner t_J")
        names.append(ds); accs.append(res["acc"]); rej.append(res["rejected"])
        print(f"{ds:9s} {d['font']:28s} accuracy {100 * res['acc']:5.1f}%  predictions: {''.join(res['pred'])}  (true: {''.join(d['y'])})")
    C.plot_accuracy_summary(names, accs, rej, f"ART2 recognition (rho={args.rho})", os.path.join(args.out, "art2_accuracy.png"))
    print(f"\nall figures saved in '{args.out}/'")
    if not args.no_show and mon.live:
        plt.ioff(); plt.show()


if __name__ == "__main__":
    main()
