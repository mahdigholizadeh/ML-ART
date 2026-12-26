# ML-ART

<div align="center">

**A visual, implementation-oriented laboratory for Adaptive Resonance Theory**

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20%7C%20CPU-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-143D68?logo=numpy&logoColor=white)](https://numpy.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**ART1 binary clustering** · **ART2 analog clustering** · **English alphabet recognition**

</div>

---

## Overview

**ML-ART** implements and visualizes two classical Adaptive Resonance Theory (ART) networks:

| Network | Data type | Core state | Vigilance test |
|---|---|---|---|
| **ART1** | Binary `0/1` patterns | Bottom-up weights `b[i,j]`, top-down weights `t[j,i]` | `\|\|x\|\| / \|\|s\|\| >= rho` |
| **ART2** | Analog `-1/+1` or binary `0/1` patterns | Bottom-up weights `b[i,j]`, top-down weights `t[j,i]`, F1 states `u,w,p,x,q,v` | `\|\|r\|\| >= rho - e` |

The repository treats ART as an **explainable clustering system** rather than only a classifier. It presents 143-pixel alphabet patterns, competes F2 cluster nodes, performs vigilance-controlled reset, updates committed cluster weights, and exposes the internal gain/reset signals as plots.

An unsupervised network first forms clusters. Each cluster is then labeled by **majority vote** over the training letters that won that cluster. Labels are used only for evaluation; they are not used to form or update the clusters.

---

## Architectures

### ART1 architecture

ART1 is designed for binary inputs. It uses an F1(a) input layer, an F1(b) interface layer, and an F2 competitive cluster layer. `G1`, `G2`, and `R` model the gating and reset behavior.

<p align="center">
  <img src="art1_architecture.png" alt="ART1 architecture" width="900">
</p>

**Key ART1 equations**

```text
F2 activation:                 y_j = sum_i b_ij x_i
F1(b) activation:              x_i = s_i t_ji
Similarity / vigilance ratio:  ||x|| / ||s|| >= rho
Bottom-up fast learning:       b_ij = L x_i / (L - 1 + ||x||)
Top-down fast learning:        t_ji = x_i
```

* `rho` controls category granularity: larger values require closer matches.
* `L` controls bottom-up weight scaling; this implementation uses `L = 2`.
* A failed vigilance test inhibits the current F2 winner and retries the competition.

### ART2 architecture

ART2 extends the resonance principle to analog patterns. Its F1 section contains normalized and noise-suppressed state vectors, while F2 performs competitive activation and top-down matching.

<p align="center">
  <img src="art2_architecture.png" alt="ART2 architecture" width="900">
</p>

**Key ART2 equations**

```text
u_i = v_i / (e + ||v||)
w_i = s_i + a u_i
p_i = u_i + d t_ji
x_i = w_i / (e + ||w||)
q_i = p_i / (e + ||p||)
v_i = f(x_i) + b f(q_i)

f(z) = z,  if z >= theta
     = 0,  otherwise

F2 activation:  y_j = sum_i b_ij p_i
Reset test:     ||r|| = ||(u + c p)/(e + ||u|| + c||p||)|| < rho - e
```

* Normalization prevents vector magnitude from dominating similarity.
* `theta` suppresses low-amplitude noise in the F1 layer.
* Fast learning performs up to 60 weight iterations per pattern.
* Slow learning performs one weight update per presentation across more epochs.

---

## Dataset

The project uses `english_alphabet_art1_14_datasets.csv`, containing:

| Property | Value |
|---|---|
| Alphabet | `A, B, C, D, E, J, K, Q, X` |
| Grid | 13 rows × 11 columns |
| Vector length | 143 features |
| Samples | 126 |
| Training | 81 samples from 9 fonts |
| Test | 27 samples from 3 held-out fonts |
| Evaluation | 9 samples from Lato Black |
| Noise test | 9 evaluation samples with 7 bit flips each |

Every row represents one uppercase character. Pixels are ordered row-major from `p001` to `p143`; `-1` means background and `+1` means ink.

```text
CSV row
  dataset_id, split, dataset_order, source_font,
  noise_flips, noise_fraction, letter,
  p001, p002, ..., p143
```

ART1 converts `-1` to `0`. ART2 uses the raw `-1/+1` values by default and can use binary `0/1` values with `--binary-input`.

Dataset details:

- [Dataset specification](english_alphabet_art1_14_datasets.md)
- [Integrity report](english_alphabet_art1_dataset_info.txt)

---

## Quick Start

### 1. Create an environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install numpy pandas torch matplotlib
```

The scripts use PyTorch tensors and run on CPU by default. An NVIDIA build is not required.

### 2. Run ART1

```powershell
python art1_alphabet.py --no-live --no-show
```

Useful variants:

```powershell
# Higher vigilance
python art1_alphabet.py --rho 0.8 --no-live --no-show

# Live matplotlib monitor, refreshed after every pattern
python art1_alphabet.py --update pattern --pause 0.05

# Slowest and most detailed live monitor
python art1_alphabet.py --update step --pause 0.5

# Change output directory or network capacity
python art1_alphabet.py --clusters 50 --epochs 10 --out custom_art1_results
```

### 3. Run ART2

```powershell
python art2_alphabet.py --no-live --no-show
```

Useful variants:

```powershell
# Fast learning: 6 epochs, up to 60 weight iterations per pattern
python art2_alphabet.py --learning fast --no-live --no-show

# Slow learning: 25 epochs, one weight update per presentation
python art2_alphabet.py --learning slow --epochs 25 --no-live --no-show

# Convert the analog dataset to binary 0/1
python art2_alphabet.py --binary-input --no-live --no-show

# Live step-by-step network monitor
python art2_alphabet.py --update step --pause 0.5
```

---

## Algorithms

### ART1 pseudocode

```text
Initialize:
    0 < b_ij(0) < L / (L - 1 + n)
    t_ji(0) = 1
    committed_j = false

For each epoch:
    For each binary input pattern s:
        1. Apply s to F1(a); set F2 activations to zero.
        2. Compute bottom-up F2 activations:
              y_j = sum_i b_ij s_i
        3. Mask all uncommitted F2 nodes during recognition.

        Repeat:
            4. Select J with maximum y_J.
               Resolve ties in favor of the smallest node index.
            5. Compute F1(b):
               x = s AND t_J
            6. Test resonance:
               ||x|| / ||s|| >= rho

            7. If the test fails:
               Inhibit node J.
               Continue competition.

            8. If resonance succeeds:
               b_ij(J) = L x_i / (L - 1 + ||x||)
               t_ji(J) = x_i
               committed_J = true

    Stop when:
        - no weights change during an epoch, or
        - the maximum epoch count is reached
```

### ART2 pseudocode

```text
Initialize:
    t_ji(0) = 0
    b_ij(0) <= 1 / ((1 - d) sqrt(n))
    committed_j = false

For each epoch:
    For each analog input pattern s:
        1. Initialize F1:
              u=0, w=s, p=0,
              x=s/(e+||s||),
              q=0, v=f(x)
        2. Update F1 once more with no winning F2 node.
        3. Compute F2 activation:
              y_j = sum_i b_ij p_i

        Repeat:
            4. Select the maximum F2 node J.
            5. Turn on the top-down template of J:
                  p = u + d t_J
            6. Compute the F1/F2 match vector:
                  r = (u + c p)/(e + ||u|| + c||p||)
            7. Test vigilance:
                  ||r|| >= rho - e
            8. On reset, inhibit J and retry.

        If resonance succeeds:
            For up to N_IT iterations:
                t_Ji = alpha d u_i + (1 + alpha d(d-1)) t_Ji
                b_iJ = alpha d u_i + (1 + alpha d(d-1)) b_iJ
                Recompute the F1 states
                Stop when max|weight change| < WEIGHT_TOL

    Stop on stable cluster assignments with no reset,
    or after the configured epoch limit
```

---

## Repository Map

```text
.
|-- art1_alphabet.py                 ART1 teaching implementation and CLI
|-- art2_alphabet.py                 ART2 teaching implementation and CLI
|-- art_common.py                    Dataset loading and visualization utilities
|-- english_alphabet_art1_14_datasets.csv
|-- english_alphabet_art1_14_datasets.md
|-- english_alphabet_art1_dataset_info.txt
|-- art1_architecture.png            ART1 architecture diagram
|-- art2_architecture.png            ART2 architecture diagram
|-- art1_results/                    Generated ART1 plots
`-- art2_results/                    Generated ART2 plots
```

### Generated artifacts

| File | Meaning |
|---|---|
| `*_architecture.png` | Network diagram |
| `*_training_summary.png` | Clusters, resets, accuracy, and unclustered patterns per epoch |
| `*_cluster_templates.png` | Learned F2 templates |
| `epoch_*_signals.png` | Gain/reset and analog signal traces for an epoch |
| `epoch_*_signals_zoom.png` | First eight patterns of an epoch |
| `*_result_TEST_*.png` | Recognition grids for held-out fonts |
| `*_result_EVAL_01.png` | Recognition grid for the evaluation font |
| `*_result_NOISY_01.png` | Recognition grid after seven bit flips |
| `*_accuracy.png` | Accuracy and rejection summary |

---

## How the Training Loop Works

1. **Load and vectorize** the dataset as a 9 × 143 matrix for each dataset split.
2. **Stack** the nine training fonts into 81 training patterns.
3. **Initialize** every F2 node as an uncommitted node.
4. **Present** each pattern and perform competitive choice plus vigilance reset.
5. **Fast- or slow-learn** the winning node’s bottom-up and top-down weights.
6. **Label clusters** by majority letter among their training winners.
7. **Freeze learning** and evaluate the three test fonts, Lato Black, and the noisy set.
8. **Write plots** to the selected output directory.

Recognition never updates weights:

```python
net.recognize(s, rho=rho)  # ART1
net.recognize(s, rho=rho)  # ART2
```

In this implementation, the ART1 `evaluate` method skips uncommitted nodes. ART2 recognition applies the same rule. A pattern that activates no acceptable cluster produces `?` instead of a forced class label.

---

## Parameter Guide

### Shared CLI parameters

| Parameter | ART1 | ART2 | Purpose |
|---|---:|---:|---|
| `--csv` | yes | yes | Dataset path |
| `--out` | yes | yes | Generated-output directory |
| `--rho` | 0.50 default | 0.94 default | Vigilance threshold |
| `--clusters` | 50 default | 40 default | Maximum F2 node count |
| `--pause` | yes | yes | Delay between live refreshes |
| `--update` | step/pattern/epoch | step/pattern/epoch | Live redraw frequency |
| `--no-live` | yes | yes | Disable interactive plotting |
| `--no-show` | yes | yes | Do not open final figures |

### Important network constants

**ART1**

```text
L      = 2.0
rho    = 0.50
epochs = 10 maximum
shuffle = false
```

**ART2**

```text
a      = 10.0
b      = 10.0
theta  = 0.05
c      = 0.1
d      = 0.9
e      = 1e-7
alpha  = 0.6
rho    = 0.94
```

For ART2, the implementation checks the stability condition `c*d/(1-d) <= 1`.

---

## Typical Default Results

The pre-generated plots are examples of the default configurations.

| Dataset | ART1 default | ART2 fast default |
|---|---:|---:|
| TEST_01 | 67% | 78% |
| TEST_02 | 44% | 67% |
| TEST_03 | 89% | 89% |
| EVAL_01 | 56% | 89% |
| NOISY_01 | 44% | 89% |

These values depend on vigilance, learning mode, and tie-breaking behavior. Rejection also counts as an error in the accuracy calculation, unless an experiment intentionally separates rejected and misclassified patterns.

Representative summaries:

<p align="center">
  <img src="art1_results/art1_training_summary.png" alt="ART1 training summary" width="850">
</p>

<p align="center">
  <img src="art2_results/art2_training_summary.png" alt="ART2 training summary" width="850">
</p>

---

## Live Monitor

The `Monitor` class in `art_common.py` records every logged stage and redraws:

- The input pattern
- The F1 activation
- The winner template
- Committed F2 templates
- Gain/reset signals
- Vigilance ratio and threshold
- Accuracy and cluster counts over epochs

Use:

```powershell
python art1_alphabet.py --update step --pause 0.5
python art2_alphabet.py --update step --pause 0.5
```

On a headless or non-interactive backend, use `--no-live`.

---

## Example Experiments for Students

### 1. Increase ART1 vigilance

```powershell
python art1_alphabet.py --rho 0.60 --no-live --no-show
python art1_alphabet.py --rho 0.80 --no-live --no-show
python art1_alphabet.py --rho 0.95 --no-live --no-show
```

Observe whether:

- the number of clusters rises,
- reset counts increase,
- held-out patterns become more selective,
- more patterns are rejected.

### 2. Compare ART1 and ART2

```powershell
python art1_alphabet.py --no-live --no-show
python art2_alphabet.py --learning fast --no-live --no-show
```

Compare binary versus analog representations and the resulting cluster counts.

### 3. Compare ART2 learning modes

```powershell
python art2_alphabet.py --learning fast --epochs 6 --no-live --no-show
python art2_alphabet.py --learning slow --epochs 25 --no-live --no-show
```

Compare convergence speed, stable assignments, and final templates.

### 4. Test binary ART2

```powershell
python art2_alphabet.py --binary-input --no-live --no-show
```

ART2 is designed for analog values, so this is a useful representation-ablation experiment.

### 5. Inspect the noise robustness

Run each implementation and compare `NOISY_01` against `EVAL_01`. The noisy set differs by exactly seven pixel flips per character.

---

## Implementation Notes

- The teaching code follows Fausett's ART1 and ART2 steps explicitly.
- ART1 uses 64-bit PyTorch floating-point tensors through `torch.set_default_dtype(torch.float64)`.
- Both scripts use one CPU thread for reproducible, simple execution.
- Winner ties are resolved by the smallest F2 node index.
- ART1 uses fast learning.
- ART2 fast and slow modes differ in `N_IT`, with 60 iterations versus 1 iteration per pattern.
- Cluster labels come from majority voting after unsupervised training.
- Generated plots are recreated locally and are safe to delete and regenerate.

This repository is for educational visualization and experimentation. It is not a reusable production classifier package; it prioritizes readable algorithm steps and live state tracing over API abstraction.

---

## Troubleshooting

### Matplotlib cannot open a window

Use the headless flags:

```powershell
python art1_alphabet.py --no-live --no-show
python art2_alphabet.py --no-live --no-show
```

### PyTorch or package import fails

Verify the virtual environment and reinstall the dependencies:

```powershell
python -m pip install --upgrade numpy pandas torch matplotlib
```

### The scripts cannot find the CSV

Run them from the repository root, or pass an explicit path:

```powershell
python art1_alphabet.py --csv C:\absolute\path\to\english_alphabet_art1_14_datasets.csv
```

### Existing PNG files look stale

The scripts regenerate all plots in the selected output directory. Delete or change `--out` if you want a clean run.

---

## Contributing

Contributions are welcome. Good additions include:

- unit tests for winner selection and vigilance reset,
- additional alphabet or digit datasets,
- more learning and vigilance sweeps,
- confusion matrices,
- cluster assignment reproducibility reports,
- notebook tutorials explaining each algorithm step,
- equivalence or fuzz tests for the PyTorch implementation.

Please keep changes focused and preserve the repository's step-by-step teaching style.

---

## License

This project is licensed under the [MIT License](LICENSE).
