# Reviewer Response and Manuscript Revision Plan

Use this file as the working draft for the response letter and manuscript revision. Items marked **Obtained** already have result files in `chapter3_DG_FL/result2`. At present, the only major reviewer item without a valid result is Comment 22, because public image FL benchmarks require a separate image pipeline and backbone.

## Latest Completed Runs

The missing reviewer experiments were run in `F:\code_write\miniconda3\envs\py311\python.exe` with `torch 2.5.1`, CUDA 12.1, `numpy 1.26.4`, `tqdm 4.67.1`, and `scipy 1.11.4`.

New result files:

- `result2/foxconn-al7075-fedavg-clients-methods-4.json`
- `result2/foxconn-al7075-fedavg-clients-methods-3-6-10-20.json`
- `result2/foxconn-al7075-loss-alpha-sensitivity-0p1-0p3-0p5-0p7-0p9.json`
- `result2/foxconn-al7075-ablation-components.json`
- `result2/foxconn-al7075-robustness.json`
- `result2/foxconn-al7075-repeated-seeds-test_macro_f1.json`
- `result2/reviewer_results_summary_latest.csv`

Note: `reviewer_results_summary.csv` was open and locked, so the updated summary was saved as `reviewer_results_summary_latest.csv`.

### Main Severe-Imbalance Results, alpha = 50

| Method | Accuracy | Macro-F1 | Macro-recall | Minority recall | Total comm. MB | Server opt. s |
|---|---:|---:|---:|---:|---:|---:|
| FedAvg | 71.50 | 62.21 | 71.50 | 1.00 | 318.95 | 0.00 |
| FedProx | 72.25 | 62.95 | 72.25 | 1.00 | 318.95 | 0.00 |
| FedFocal | 72.75 | 64.46 | 72.75 | 4.00 | 318.95 | 0.00 |
| DG-FL | 83.50 | 82.52 | 83.50 | 52.00 | 320.53 | 96.06 |

### Dual-Loss Alpha Sensitivity

Here, alpha is the dual-loss balancing factor between cosine-gradient alignment and cross-entropy in the balanced-feature optimization stage:

`L = alpha * L_align + (1 - alpha) * L_CE`.

| loss alpha | Accuracy | Macro-F1 | Macro-recall | Minority recall | Server opt. s |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 84.75 | 83.87 | 84.75 | 56.00 | 98.61 |
| 0.3 | 86.00 | 85.44 | 86.00 | 62.00 | 121.58 |
| 0.5 | 85.75 | 85.31 | 85.75 | 65.00 | 138.70 |
| 0.7 | 84.50 | 84.10 | 84.50 | 67.00 | 138.23 |
| 0.9 | 83.75 | 83.37 | 83.75 | 65.00 | 156.62 |

Confusion matrices, alpha = 50:

- FedAvg: `[[100, 0, 0, 0], [6, 94, 0, 0], [2, 7, 91, 0], [45, 0, 54, 1]]`
- FedProx: `[[100, 0, 0, 0], [6, 94, 0, 0], [2, 4, 94, 0], [45, 0, 54, 1]]`
- FedFocal: `[[100, 0, 0, 0], [7, 92, 1, 0], [1, 4, 95, 0], [34, 0, 62, 4]]`
- DG-FL: `[[97, 3, 0, 0], [3, 93, 4, 0], [1, 5, 92, 2], [31, 0, 17, 52]]`

Reproducible split record:

- Split ratio: train/validation/test = 0.6/0.2/0.2
- Split seed: 42
- alpha = 50, beta = 50, clients = 4
- Per-client class counts: `[[73, 5, 0, 0], [20, 2, 0, 2], [5, 0, 5, 0], [2, 20, 2, 0]]`

### Component Ablation

| Variant | Accuracy | Macro-F1 | Macro-recall | Minority recall | Alignment | Variance | Server opt. s |
|---|---:|---:|---:|---:|---:|---:|---:|
| FedAvg | 71.50 | 62.21 | 71.50 | 1.00 | - | - | 0.00 |
| DG-FL w/o gradient matching | 75.00 | 71.16 | 75.00 | 25.00 | - | - | 63.77 |
| DG-FL w/o classifier recalibration | 71.50 | 62.21 | 71.50 | 1.00 | 0.4962 | 0.1952 | 30.79 |
| DG-FL full | 83.50 | 82.52 | 83.50 | 52.00 | 0.5160 | 0.1803 | 94.19 |

### Cross-Device Heterogeneity by Client Count

Foxconn AL7075, alpha = 50:

| Clients | Method | Accuracy | Macro-F1 | Minority recall | Alignment |
|---:|---|---:|---:|---:|---:|
| 3 | FedAvg | 83.00 | 81.17 | 41.00 | - |
| 3 | FedProx | 82.25 | 80.29 | 39.00 | - |
| 3 | FedFocal | 82.00 | 80.63 | 45.00 | - |
| 3 | DG-FL | 82.50 | 82.03 | 66.00 | 0.6485 |
| 6 | FedAvg | 71.00 | 81.99 | 0.00 | - |
| 6 | FedProx | 71.00 | 81.97 | 0.00 | - |
| 6 | FedFocal | 72.00 | 83.10 | 0.00 | - |
| 6 | DG-FL | 81.50 | 80.17 | 47.00 | 0.5458 |
| 10 | FedAvg | 71.75 | 83.00 | 0.00 | - |
| 10 | FedProx | 71.75 | 83.00 | 0.00 | - |
| 10 | FedFocal | 72.25 | 83.46 | 0.00 | - |
| 10 | DG-FL | 84.50 | 84.27 | 70.00 | 0.4667 |
| 20 | FedAvg | 72.25 | 83.70 | 0.00 | - |
| 20 | FedProx | 72.25 | 83.70 | 0.00 | - |
| 20 | FedFocal | 71.75 | 82.88 | 0.00 | - |
| 20 | DG-FL | 80.00 | 78.84 | 59.00 | 0.3959 |

### Robustness Results

| Scenario | Method | Accuracy | Macro-F1 | Macro-recall | Minority recall |
|---|---|---:|---:|---:|---:|
| Clean | FedAvg | 71.50 | 62.21 | 71.50 | 1.00 |
| Clean | FedProx | 72.25 | 62.95 | 72.25 | 1.00 |
| Clean | FedFocal | 72.75 | 64.46 | 72.75 | 4.00 |
| Clean | DG-FL | 83.50 | 82.52 | 83.50 | 52.00 |
| Label noise 10% | FedAvg | 71.75 | 82.61 | 71.75 | 0.00 |
| Label noise 10% | FedProx | 71.75 | 82.59 | 71.75 | 0.00 |
| Label noise 10% | FedFocal | 73.25 | 65.15 | 73.25 | 5.00 |
| Label noise 10% | DG-FL | 89.25 | 89.07 | 89.25 | 78.00 |
| Feature noise 0.05 | FedAvg | 71.25 | 82.19 | 71.25 | 0.00 |
| Feature noise 0.05 | FedProx | 72.25 | 62.95 | 72.25 | 1.00 |
| Feature noise 0.05 | FedFocal | 72.75 | 64.46 | 72.75 | 4.00 |
| Feature noise 0.05 | DG-FL | 83.50 | 82.52 | 83.50 | 52.00 |
| Adversarial clients 25% | FedAvg | 46.75 | 63.10 | 46.75 | 0.00 |
| Adversarial clients 25% | FedProx | 46.25 | 63.01 | 46.25 | 0.00 |
| Adversarial clients 25% | FedFocal | 46.50 | 62.18 | 46.50 | 0.00 |
| Adversarial clients 25% | DG-FL | 68.75 | 80.53 | 68.75 | 94.00 |
| Partial participation 50% | FedAvg | 79.00 | 75.61 | 79.00 | 29.00 |
| Partial participation 50% | FedProx | 79.00 | 75.60 | 79.00 | 29.00 |
| Partial participation 50% | FedFocal | 80.75 | 78.19 | 80.75 | 35.00 |
| Partial participation 50% | DG-FL | 86.75 | 86.35 | 86.75 | 87.00 |
| Device epoch jitter 50% | FedAvg | 74.00 | 69.10 | 74.00 | 19.00 |
| Device epoch jitter 50% | FedProx | 75.25 | 70.41 | 75.25 | 19.00 |
| Device epoch jitter 50% | FedFocal | 76.50 | 71.45 | 76.50 | 18.00 |
| Device epoch jitter 50% | DG-FL | 83.50 | 82.83 | 83.50 | 57.00 |

### Statistical Significance

Repeated over seeds 1, 2, 3, 4, and 5 using Macro-F1:

| Method | Mean Macro-F1 | Std | p-value vs DG-FL |
|---|---:|---:|---:|
| FedAvg | 68.48 | 6.04 | 0.00088 |
| FedProx | 68.56 | 5.73 | 0.00143 |
| FedFocal | 73.99 | 6.75 | 0.00709 |
| DG-FL | 84.21 | 6.77 | - |

## Common Commands

Run all newly added reviewer experiments in the Python/conda environment that can run `main.py`:

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite all --dataset foxconn --load al7075 --num_classes 4 --num_clients 4 --device cuda:0
python chapter3_DG_FL/summarize_reviewer_results.py --result_dir chapter3_DG_FL/result2
```

Run a single suite:

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite alpha
python chapter3_DG_FL/reviewer_experiments.py --suite loss_alpha
python chapter3_DG_FL/reviewer_experiments.py --suite hyperparams
python chapter3_DG_FL/reviewer_experiments.py --suite splitting_and_clients
python chapter3_DG_FL/reviewer_experiments.py --suite costs
python chapter3_DG_FL/reviewer_experiments.py --suite ablation
python chapter3_DG_FL/reviewer_experiments.py --suite robustness
python chapter3_DG_FL/reviewer_experiments.py --suite statistics --seed_list 1,2,3,4,5
```

## 16. The role of alpha is not explored through systematic ablation.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-loss-alpha-sensitivity-0p1-0p3-0p5-0p7-0p9.json`

In this response, alpha denotes the dual-loss balancing factor between cosine-gradient alignment and cross-entropy:

`L = alpha * L_align + (1 - alpha) * L_CE`.

DG-FL on Foxconn AL7075 under severe imbalance:

| alpha | Accuracy | Macro-F1 | Macro-recall | Minority recall | Server opt. s |
|---:|---:|---:|---:|---:|---:|
| 0.1 | 84.75 | 83.87 | 84.75 | 56.00 | 98.61 |
| 0.3 | 86.00 | 85.44 | 86.00 | 62.00 | 121.58 |
| 0.5 | 85.75 | 85.31 | 85.75 | 65.00 | 138.70 |
| 0.7 | 84.50 | 84.10 | 84.50 | 67.00 | 138.23 |
| 0.9 | 83.75 | 83.37 | 83.75 | 65.00 | 156.62 |

**Terminology note:** The earlier table `result2/dg-fl-foxconn-al7075-imf-metrics-5-15-25-50.json` is an IMF/R sensitivity experiment, not the dual-loss alpha ablation. In the manuscript, those values should be reported as IMF or R, not alpha.

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite loss_alpha --dataset foxconn --load al7075 --num_classes 4 --num_clients 4 --device cuda:0
```

**Response:**

Thank you for this comment. We added a systematic ablation analysis for alpha, the dual-loss balancing factor between cosine-gradient alignment and cross-entropy. Specifically, we define the balanced-feature optimization loss as L = alpha L_align + (1 - alpha) L_CE and vary alpha over 0.1, 0.3, 0.5, 0.7, and 0.9. The revised results report Accuracy, Macro-F1, Macro-recall, Minority-class recall, and server optimization time. DG-FL remains stable across the tested alpha values, with the best Macro-F1 obtained at alpha = 0.3 and the best minority-class recall obtained at alpha = 0.7.

**Manuscript addition:**

Add a subsection named **Sensitivity to the dual-loss balancing factor alpha** in the ablation section. Add the table above and state: "Alpha controls the relative contribution of cosine-gradient alignment and cross-entropy during balanced-feature optimization. DG-FL is not overly sensitive to alpha in the range 0.1-0.9. Alpha = 0.3 gives the highest Macro-F1 of 85.44%, while alpha = 0.7 gives the highest minority-class recall of 67.00%."

## 22. No evaluation on public FL benchmarks.

**Status:** Not obtained.

**Reason:** The current implementation uses a 1D signal model and fault-diagnosis datasets. FEMNIST/CIFAR-NIID require a separate image data pipeline and image backbone. No valid public FL benchmark result is currently available from the codebase.

**Recommended response:**

Thank you for this comment. We agree that evaluation on public FL benchmarks such as FEMNIST or CIFAR-NIID would further strengthen the generality analysis. The current study focuses on long-tailed federated fault diagnosis with 1D vibration signals, and the implemented model and preprocessing pipeline are designed for this signal setting. We have clarified this limitation in the revised manuscript and identified evaluation on public image-based FL benchmarks as future work.

**Manuscript addition:**

Add to **Limitations**: "Although DG-FL is evaluated on fault-diagnosis datasets with different imbalance and heterogeneity settings, evaluation on public image-based FL benchmarks such as FEMNIST and CIFAR-NIID remains future work because these benchmarks require a different input pipeline and image backbone."

## 24. No cross-device heterogeneity simulation beyond class imbalance.

**Status:** Obtained.

**Result files:** `result2/foxconn-al7075-fedavg-clients-methods-3-6-10-20.json`, `result2/foxconn-al7075-robustness.json`, and the earlier `result2/mfpt-150lbs-fedavg-clients-methods-3-6-10-20.json`.

Foxconn AL7075 client-count heterogeneity, alpha = 50:

| Clients | Method | Accuracy | Macro-F1 | Minority recall |
|---:|---|---:|---:|---:|
| 3 | FedAvg | 83.00 | 81.17 | 41.00 |
| 3 | FedProx | 82.25 | 80.29 | 39.00 |
| 3 | FedFocal | 82.00 | 80.63 | 45.00 |
| 3 | DG-FL | 82.50 | 82.03 | 66.00 |
| 6 | FedAvg | 71.00 | 81.99 | 0.00 |
| 6 | FedProx | 71.00 | 81.97 | 0.00 |
| 6 | FedFocal | 72.00 | 83.10 | 0.00 |
| 6 | DG-FL | 81.50 | 80.17 | 47.00 |
| 10 | FedAvg | 71.75 | 83.00 | 0.00 |
| 10 | FedProx | 71.75 | 83.00 | 0.00 |
| 10 | FedFocal | 72.25 | 83.46 | 0.00 |
| 10 | DG-FL | 84.50 | 84.27 | 70.00 |
| 20 | FedAvg | 72.25 | 83.70 | 0.00 |
| 20 | FedProx | 72.25 | 83.70 | 0.00 |
| 20 | FedFocal | 71.75 | 82.88 | 0.00 |
| 20 | DG-FL | 80.00 | 78.84 | 59.00 |

MFPT client-count heterogeneity, Accuracy:

| Clients | FedAvg | FedProx | FedFocal | DG-FL |
|---:|---:|---:|---:|---:|
| 3 | 45.90 | 45.08 | 40.98 | 68.03 |
| 6 | 47.95 | 47.13 | 43.03 | 68.03 |
| 10 | 43.85 | 43.85 | 42.21 | 68.03 |
| 20 | 42.21 | 42.21 | 43.03 | 68.03 |

Additional cross-device simulations were obtained from the robustness suite: partial participation at 50% and local-epoch jitter at 50%. Under partial participation, DG-FL achieved 86.75% Accuracy, 86.35% Macro-F1, and 87.00% Minority recall. Under local-epoch jitter, DG-FL achieved 83.50% Accuracy, 82.83% Macro-F1, and 57.00% Minority recall.

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite robustness --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We extended the heterogeneity simulation beyond class imbalance. The revised code now includes cross-client quantity skew, different numbers of participating clients, partial client participation, and device-level computation heterogeneity through client-dependent local epochs. The manuscript has been revised to report these settings and their impact on DG-FL and the baselines.

**Manuscript addition:**

Add **Cross-device heterogeneity settings** to Experimental Setup: "Beyond class imbalance, we simulate quantity skew using beta, vary the number of clients, use partial client participation, and introduce heterogeneous local computation by assigning different local epoch numbers to clients." Add the Foxconn client-count table above and one sentence: "DG-FL preserves substantially higher minority-class recall than the baselines as the number of clients changes, especially at 6, 10, and 20 clients where the baselines collapse to 0.00% minority recall."

## 25. No communication cost comparison with FedAvg/FedProx.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-fedavg-clients-methods-4.json`

Foxconn AL7075, alpha = 50:

| Method | Download MB | Model-upload MB | Gradient-upload MB | Total MB |
|---|---:|---:|---:|---:|
| FedAvg | 159.48 | 159.48 | 0.00 | 318.95 |
| FedProx | 159.48 | 159.48 | 0.00 | 318.95 |
| FedFocal | 159.48 | 159.48 | 0.00 | 318.95 |
| DG-FL | 159.48 | 159.48 | 1.57 | 320.53 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite costs --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
python chapter3_DG_FL/summarize_reviewer_results.py --result_dir chapter3_DG_FL/result2
```

**Response:**

Thank you for this comment. We added communication-cost accounting and compared DG-FL with FedAvg, FedProx, and FedFocal. The revised results report model download cost, model upload cost, additional gradient-upload cost, and total communication volume. DG-FL adds only 1.57 MB gradient-upload overhead in this setting, increasing total communication from 318.95 MB to 320.53 MB.

**Manuscript addition:**

Add a table named **Communication cost comparison** with the table above. State that DG-FL introduces a small additional gradient-upload cost for class-wise gradient matching, while the model download and upload costs remain the same as the baselines.

## 26. No reporting of training time or server optimization overhead.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-fedavg-clients-methods-4.json`

Foxconn AL7075, alpha = 50:

| Method | Local training s | Server aggregation s | Server optimization s | Total server s |
|---|---:|---:|---:|---:|
| FedAvg | 5.01 | 0.12 | 0.00 | 0.12 |
| FedProx | 8.68 | 0.10 | 0.00 | 0.10 |
| FedFocal | 5.61 | 0.11 | 0.00 | 0.11 |
| DG-FL | 12.97 | 0.12 | 96.06 | 96.18 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite costs --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We added runtime reporting in the revised experiments. The code now records local training time, server aggregation time, and the additional server-side optimization time introduced by DG-FL. These results are added to the revised manuscript to make the computational overhead explicit.

**Manuscript addition:**

Add **Runtime and server overhead** table with the table above. State: "DG-FL has comparable aggregation time to the baselines but introduces an additional 96.06 s of server-side optimization for balanced-feature learning and classifier recalibration."

## 27. No statistical significance tests.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-repeated-seeds-test_macro_f1.json`

Repeated over seeds 1, 2, 3, 4, and 5 using Macro-F1:

| Method | Mean Macro-F1 | Std | p-value vs DG-FL |
|---|---:|---:|---:|
| FedAvg | 68.48 | 6.04 | 0.00088 |
| FedProx | 68.56 | 5.73 | 0.00143 |
| FedFocal | 73.99 | 6.75 | 0.00709 |
| DG-FL | 84.21 | 6.77 | - |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite statistics --seed_list 1,2,3,4,5 --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We repeated the experiments with five random seeds and conducted paired t-tests between DG-FL and each baseline using Macro-F1 as the primary metric. The revised manuscript reports the mean, standard deviation, and p-values. DG-FL significantly outperformed FedAvg, FedProx, and FedFocal with p-values of 0.00088, 0.00143, and 0.00709, respectively.

**Manuscript addition:**

Add a table: Method, Macro-F1 mean, Macro-F1 std, p-value vs DG-FL. Use the table above.

## 28. Results rely mainly on accuracy.

**Status:** Obtained for Foxconn alpha experiments; code supports all reruns.

**Existing result:** Foxconn alpha metrics include Accuracy, Macro-F1, Macro-recall, and Minority recall for FedAvg, FedProx, FedFocal, and DG-FL.

At alpha = 50:

| Method | Accuracy | Macro-F1 | Macro-recall | Minority recall |
|---|---:|---:|---:|---:|
| FedAvg | 72.25 | 62.95 | 72.25 | 1.00 |
| FedProx | 73.00 | 64.31 | 73.00 | 3.00 |
| FedFocal | 72.75 | 64.43 | 72.75 | 4.00 |
| DG-FL | 84.50 | 84.08 | 84.50 | 66.00 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite metrics --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We expanded the evaluation beyond accuracy. The revised manuscript reports Macro-F1, Macro-recall, and Minority-class recall in addition to Accuracy. These metrics better reflect long-tail performance, especially under severe imbalance.

**Manuscript addition:**

Update main result tables to include four metrics. In the text, emphasize alpha = 50: DG-FL improves minority recall from 1.00%, 3.00%, and 4.00% for FedAvg, FedProx, and FedFocal to 66.00%.

## 29. No confusion matrices for minority classes.

**Status:** Obtained.

**Result files:** `result2/foxconn-al7075-fedavg-clients-methods-4.json`, `result2/comment29_confusion_matrices.png`, `result2/comment29_confusion_matrices.pdf`, and `result2/comment29_confusion_matrices.svg`.

Confusion matrices under alpha = 50:

- FedAvg: `[[100, 0, 0, 0], [6, 94, 0, 0], [2, 7, 91, 0], [45, 0, 54, 1]]`
- FedProx: `[[100, 0, 0, 0], [6, 94, 0, 0], [2, 4, 94, 0], [45, 0, 54, 1]]`
- FedFocal: `[[100, 0, 0, 0], [7, 92, 1, 0], [1, 4, 95, 0], [34, 0, 62, 4]]`
- DG-FL: `[[97, 3, 0, 0], [3, 93, 4, 0], [1, 5, 92, 2], [31, 0, 17, 52]]`

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite metrics --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
python chapter3_DG_FL/summarize_reviewer_results.py --result_dir chapter3_DG_FL/result2
```

**Response:**

Thank you for this comment. We added confusion matrices under severe imbalance. These matrices show class-wise predictions and provide direct evidence of minority-class recognition performance. In the minority class row, DG-FL correctly identifies 52 samples, compared with 1, 1, and 4 samples for FedAvg, FedProx, and FedFocal, respectively.

**Manuscript addition:**

Add a figure named **Confusion matrices under severe imbalance alpha = 50** using `result2/comment29_confusion_matrices.pdf` or `.svg`. In the caption or text, explicitly discuss the minority class row.

## 30. No robustness testing under label noise, feature noise, adversarial clients, partial participation.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-robustness.json`

| Scenario | Method | Accuracy | Macro-F1 | Macro-recall | Minority recall |
|---|---|---:|---:|---:|---:|
| Clean | FedAvg | 71.50 | 62.21 | 71.50 | 1.00 |
| Clean | FedProx | 72.25 | 62.95 | 72.25 | 1.00 |
| Clean | FedFocal | 72.75 | 64.46 | 72.75 | 4.00 |
| Clean | DG-FL | 83.50 | 82.52 | 83.50 | 52.00 |
| Label noise 10% | FedAvg | 71.75 | 82.61 | 71.75 | 0.00 |
| Label noise 10% | FedProx | 71.75 | 82.59 | 71.75 | 0.00 |
| Label noise 10% | FedFocal | 73.25 | 65.15 | 73.25 | 5.00 |
| Label noise 10% | DG-FL | 89.25 | 89.07 | 89.25 | 78.00 |
| Feature noise 0.05 | FedAvg | 71.25 | 82.19 | 71.25 | 0.00 |
| Feature noise 0.05 | FedProx | 72.25 | 62.95 | 72.25 | 1.00 |
| Feature noise 0.05 | FedFocal | 72.75 | 64.46 | 72.75 | 4.00 |
| Feature noise 0.05 | DG-FL | 83.50 | 82.52 | 83.50 | 52.00 |
| Adversarial clients 25% | FedAvg | 46.75 | 63.10 | 46.75 | 0.00 |
| Adversarial clients 25% | FedProx | 46.25 | 63.01 | 46.25 | 0.00 |
| Adversarial clients 25% | FedFocal | 46.50 | 62.18 | 46.50 | 0.00 |
| Adversarial clients 25% | DG-FL | 68.75 | 80.53 | 68.75 | 94.00 |
| Partial participation 50% | FedAvg | 79.00 | 75.61 | 79.00 | 29.00 |
| Partial participation 50% | FedProx | 79.00 | 75.60 | 79.00 | 29.00 |
| Partial participation 50% | FedFocal | 80.75 | 78.19 | 80.75 | 35.00 |
| Partial participation 50% | DG-FL | 86.75 | 86.35 | 86.75 | 87.00 |
| Device epoch jitter 50% | FedAvg | 74.00 | 69.10 | 74.00 | 19.00 |
| Device epoch jitter 50% | FedProx | 75.25 | 70.41 | 75.25 | 19.00 |
| Device epoch jitter 50% | FedFocal | 76.50 | 71.45 | 76.50 | 18.00 |
| Device epoch jitter 50% | DG-FL | 83.50 | 82.83 | 83.50 | 57.00 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite robustness --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

Implemented and evaluated scenarios:

- Clean
- Label noise 10%
- Feature noise 0.05
- Adversarial clients 25%
- Partial participation 50%
- Device epoch jitter 50%

**Response:**

Thank you for this comment. We added robustness experiments under label noise, feature noise, adversarial clients, partial client participation, and heterogeneous local computation. The revised manuscript reports how DG-FL and the baselines degrade under these conditions. Across the tested scenarios, DG-FL consistently provides higher Macro-F1 and minority-class recall than the baselines.

**Manuscript addition:**

Add a **Robustness analysis** subsection and the table above.

## 31. No code availability statement or pseudocode.

**Status:** Obtained.

**Added files:** `reviewer_experiments.py`, `summarize_reviewer_results.py`, `dg_fl_pseudocode.md`.

**Response:**

Thank you for this comment. We added pseudocode for the DG-FL training procedure and included a code availability statement. The added pseudocode describes client selection, local training, class-wise gradient collection, balanced-feature optimization, classifier recalibration, and final evaluation.

**Manuscript addition:**

Add Algorithm 1 from `dg_fl_pseudocode.md`. Add code availability statement: "The implementation and experimental scripts will be made available upon publication." If you can publish a repository, replace this with the GitHub URL.

## 34. No hyperparameter search protocol description.

**Status:** Obtained for MFPT server LR and number of balanced features.

**Existing results:**

Server LR sensitivity on MFPT:

| Server LR | Accuracy |
|---:|---:|
| 0.01 | 73.36 |
| 0.05 | 65.57 |
| 0.10 | 59.02 |
| 0.20 | 60.25 |

Number of balanced features on MFPT:

| Features/class | Accuracy | Server time |
|---:|---:|---:|
| 50 | 61.48 | 63.25 s |
| 100 | 73.36 | 95.05 s |
| 150 | 68.03 | 116.00 s |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite hyperparams --dataset mfpt --load 150lbs --num_classes 3 --num_clients 3
```

**Response:**

Thank you for this comment. We added a hyperparameter search protocol. The revised experiments search the server classifier learning rate over 0.01, 0.05, 0.10, and 0.20, and the number of balanced features per class over 50, 100, and 150. Hyperparameters are selected according to validation performance before test evaluation.

**Manuscript addition:**

Add **Hyperparameter search protocol**: "We searched `lr_net` in {0.01, 0.05, 0.10, 0.20} and balanced features per class in {50, 100, 150}. The best validation setting was then evaluated on the test set."

## 35. Data splitting methodology across participants not clearly reproducible.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-fedavg-clients-methods-4.json`

Reproducible split record for alpha = 50:

- Train/validation/test ratio: 0.6/0.2/0.2
- Split seed: 42
- Number of clients: 4
- alpha = 50, beta = 50
- Per-client class counts: `[[73, 5, 0, 0], [20, 2, 0, 2], [5, 0, 5, 0], [2, 20, 2, 0]]`

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite metrics --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We revised the data-splitting description to improve reproducibility. The revised manuscript specifies the train/validation/test ratio, random seed, long-tail imbalance construction using alpha, quantity-skew construction using beta, and the resulting per-client class distributions. We also added the per-client class-count table for the severe imbalance setting.

**Manuscript addition:**

Add to **Experimental setup**: "Samples of each class were split into train/validation/test sets with a 0.6/0.2/0.2 ratio. The training set was converted into a long-tailed distribution controlled by alpha. Client-level quantity skew was controlled by beta. The random seed and per-client class counts are reported." Add a small table listing the per-client class counts above.

## 37. The claim that DG-FL "breaks the local-global distortion cycle" is not empirically demonstrated.

**Status:** Obtained, with revised wording to avoid overclaiming.

**Result files:** `result2/foxconn-al7075-ablation-components.json` and `result2/foxconn-al7075-fedavg-clients-methods-3-6-10-20.json`.

Component evidence under alpha = 50:

| Variant | Accuracy | Macro-F1 | Minority recall | Alignment | Variance |
|---|---:|---:|---:|---:|---:|
| FedAvg | 71.50 | 62.21 | 1.00 | - | - |
| DG-FL w/o gradient matching | 75.00 | 71.16 | 25.00 | - | - |
| DG-FL w/o classifier recalibration | 71.50 | 62.21 | 1.00 | 0.4962 | 0.1952 |
| DG-FL full | 83.50 | 82.52 | 52.00 | 0.5160 | 0.1803 |

Client-count alignment evidence for DG-FL:

| Clients | Accuracy | Macro-F1 | Minority recall | Alignment | Variance |
|---:|---:|---:|---:|---:|---:|
| 3 | 82.50 | 82.03 | 66.00 | 0.6485 | 0.1580 |
| 6 | 81.50 | 80.17 | 47.00 | 0.5458 | 0.1633 |
| 10 | 84.50 | 84.27 | 70.00 | 0.4667 | 0.1729 |
| 20 | 80.00 | 78.84 | 59.00 | 0.3959 | 0.1782 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite ablation --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

**Response:**

Thank you for this comment. We revised the wording to avoid overclaiming. Instead of stating that DG-FL "breaks" the local-global distortion cycle, we now state that it mitigates the cycle. We added empirical evidence using class-wise gradient alignment statistics and minority-class performance, and we included ablation experiments to show the contribution of gradient matching and classifier recalibration.

**Manuscript addition:**

Replace "breaks the local-global distortion cycle" with "mitigates the local-global distortion cycle." Add the component table above and state: "The full DG-FL model improves Macro-F1 from 62.21% to 82.52% and minority-class recall from 1.00% to 52.00%. Removing classifier recalibration eliminates this gain, and removing gradient matching substantially weakens it, indicating that both components are necessary for mitigating local-global distortion."

## 40. The method still relies on cross-entropy optimization.

**Status:** Obtained.

**Result file:** `result2/foxconn-al7075-ablation-components.json`

| Variant | Accuracy | Macro-F1 | Macro-recall | Minority recall | Server opt. s |
|---|---:|---:|---:|---:|---:|
| FedAvg | 71.50 | 62.21 | 71.50 | 1.00 | 0.00 |
| DG-FL w/o gradient matching | 75.00 | 71.16 | 75.00 | 25.00 | 63.77 |
| DG-FL w/o classifier recalibration | 71.50 | 62.21 | 71.50 | 1.00 | 30.79 |
| DG-FL full | 83.50 | 82.52 | 83.50 | 52.00 | 94.19 |

**Run command:**

```bash
python chapter3_DG_FL/reviewer_experiments.py --suite ablation --dataset foxconn --load al7075 --num_classes 4 --num_clients 4
```

The ablation modes are:

- `fedavg`: no DG-FL module
- `dg-fl-no-gm`: no gradient matching
- `dg-fl-no-crt`: no classifier recalibration
- `dg-fl`: full method

**Response:**

Thank you for this comment. We revised the formulation to better reflect the implementation. DG-FL uses a two-stage alternating optimization: the balanced features are optimized using gradient matching, and the global classifier is recalibrated using cross-entropy on the optimized balanced features. We clarified that cross-entropy is not removed; instead, DG-FL mitigates long-tail bias by changing the feature distribution used for classifier recalibration. We also added ablation analysis to evaluate the contribution of both components. The full DG-FL model improves Macro-F1 to 82.52%, whereas removing classifier recalibration reduces Macro-F1 to 62.21%, confirming the role of the cross-entropy recalibration stage.

**Manuscript addition:**

Add to Method: "DG-FL does not eliminate cross-entropy optimization. Cross-entropy is used in the classifier recalibration stage on optimized balanced features. Therefore, DG-FL should be understood as mitigating, rather than fundamentally eliminating, long-tail bias." Add the ablation table above to the revised ablation section.
