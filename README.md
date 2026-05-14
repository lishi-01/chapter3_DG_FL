# chapter3_DG_FL

This repository contains the Chapter 3 DG-FL experiments for long-tailed federated fault diagnosis. It includes the DG-FL training pipeline, baseline comparisons, reviewer-response experiment runners, result summarization utilities, and selected figures/result summaries used for manuscript revision.

## Main Features

- DG-FL training with gradient matching and classifier recalibration.
- Baselines for FedAvg, FedProx, and FedFocal.
- Long-tail data construction and cross-client quantity skew.
- Robustness settings for partial participation, local epoch jitter, label noise, feature noise, and adversarial clients.
- Metrics beyond accuracy, including Macro-F1, Macro-recall, minority-class recall, communication cost, and timing.
- Reviewer-response experiment runner and CSV summarizer.

## Repository Layout

```text
.
├── dg.py                              # Core DG-FL and baseline training/evaluation logic
├── main.py                            # IMF comparison entry point
├── options.py                         # Command-line arguments and default settings
├── reviewer_experiments.py            # Reviewer-response experiment suites
├── summarize_reviewer_results.py      # JSON-to-CSV result summarizer
├── plot_comment29_confusion.py        # Confusion-matrix plotting script
├── Dataset/                           # Long-tail, partitioning, and matching-loss helpers
├── fig/ and fig1/                     # Selected generated figures
├── result2/                           # Selected JSON/CSV summaries and manuscript figures
└── reviewer_experiment_map.md         # Mapping from reviewer comments to code/results
```

Large generated artifacts such as checkpoints, raw `.npy` result arrays, cache files, and logs are intentionally ignored by Git. They should be regenerated locally when needed.

## Data

The default data path is configured in `options.py`:

```text
dataset_thesis\foxconn_chapter2.npy
```

For MFPT experiments, `dg.py` looks for:

```text
dataset_thesis\mfpt_rate_0.6_chapter3.npy
```

Place `dataset_thesis` beside this repository directory, matching the original workspace layout:

```text
DGthesis_code/
├── chapter3_DG_FL/
└── dataset_thesis/
```

## Environment

Install the project dependencies used by the broader thesis workspace. The main runtime dependencies include:

- Python
- NumPy
- PyTorch
- scikit-learn
- matplotlib
- tqdm

If you use the parent workspace requirements file, install it from `DGthesis_code/requirements.txt`.

## Usage

Run the main IMF comparison:

```bash
python main.py --train_type dg-fl --device cuda:0
```

Run reviewer-response experiment suites:

```bash
python reviewer_experiments.py --suite alpha
python reviewer_experiments.py --suite loss_alpha
python reviewer_experiments.py --suite hyperparams
python reviewer_experiments.py --suite splitting_and_clients
python reviewer_experiments.py --suite robustness
python reviewer_experiments.py --suite statistics --seed_list 1,2,3,4,5
```

Use quick mode for a short smoke run:

```bash
python reviewer_experiments.py --suite robustness --quick --device cpu
```

Summarize generated JSON files:

```bash
python summarize_reviewer_results.py --result_dir result2
```

Generate the confusion-matrix figure:

```bash
python plot_comment29_confusion.py
```

## Important Options

- `--train_type`: `fedavg`, `fedprox`, `fedfocal`, `dg-fl`, `dg-fl-no-gm`, or `dg-fl-no-crt`
- `--alpha`: long-tail imbalance factor
- `--beta`: cross-client quantity-skew factor
- `--num_clients`: number of federated clients
- `--client_fraction`: partial-participation ratio
- `--local_epoch_jitter`: local training heterogeneity
- `--label_noise_rate`: label-noise robustness setting
- `--feature_noise_std`: feature-noise robustness setting
- `--adversarial_ratio`: adversarial-client ratio

## Notes

The committed `result2` files are selected summaries and figures for review/manuscript support. Full checkpoint directories and raw result arrays are excluded from version control to keep the GitHub repository lightweight.
