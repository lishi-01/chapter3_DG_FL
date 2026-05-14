# Reviewer Experiment Map

This file maps each reviewer comment to the added code, expected output files, and manuscript additions.

## 16. Alpha Ablation

- Code: `compare_alpha_sensitivity()` in `dg.py`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite alpha`
- Output: `chapter3_DG_FL/result2/*-imf-metrics-5-15-25-50.json`
- Manuscript addition: add an alpha sensitivity table with Accuracy, Macro-F1, Macro-recall, and Minority-class recall.

## 22. Public FL Benchmarks

- Code status: not added to the current fault-signal pipeline because the current `SiT` model and datasets are 1D signal based, while FEMNIST/CIFAR-NIID require an image benchmark pipeline.
- Manuscript addition: add a limitation statement that public image-based FL benchmarks are future work, unless a separate image benchmark pipeline is implemented and run.

## 24. Cross-device Heterogeneity

- Code: `client_fraction`, `beta`, and `local_epoch_jitter` in `options.py` and `dg.py`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite splitting_and_clients`
- Robustness runner: `python chapter3_DG_FL/reviewer_experiments.py --suite robustness`
- Output: `chapter3_DG_FL/result2/*-clients-methods-*.json` and `chapter3_DG_FL/result2/*-robustness.json`
- Manuscript addition: describe quantity skew, partial participation, and heterogeneous local epochs.

## 25. Communication Cost

- Code: `communication_cost` in `DG()` records download bytes, model-upload bytes, gradient-upload bytes, and total bytes.
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite costs`
- Output: `communication_cost` field in result JSON; CSV summary columns `download_MB`, `upload_model_MB`, `upload_gradient_MB`, and `total_communication_MB`
- Manuscript addition: add a communication-cost table comparing FedAvg, FedProx, FedFocal, and DG-FL.

## 26. Training Time and Server Overhead

- Code: `local_training_time_sec`, `server_aggregation_time_sec`, `server_optimization_time_sec`, and `server_training_time_sec` in `DG()`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite costs`
- Output: timing fields in result JSON and CSV summary
- Manuscript addition: report local training time, server aggregation time, and DG-FL server optimization overhead.

## 27. Statistical Significance

- Code: `compare_methods_repeated_seeds()` and `_paired_ttest()` in `dg.py`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite statistics --seed_list 1,2,3,4,5`
- Output: `chapter3_DG_FL/result2/*-repeated-seeds-test_macro_f1.json`
- Manuscript addition: add mean +/- std and paired t-test p-values using Macro-F1.

## 28. Metrics Beyond Accuracy

- Code: `_compute_metrics_from_confusion()` and `global_eval_metrics()` in `dg.py`
- Runner: any suite that calls `DG()`
- Output: `test_macro_f1`, `test_macro_recall`, `test_minority_class_recall`, `test_per_class_recall`, and `test_per_class_f1`
- Manuscript addition: update all main result tables to include Accuracy, Macro-F1, Macro-recall, and Minority-class recall.

## 29. Confusion Matrices

- Code: `test_confusion_matrix` in the returned metrics of `DG()`
- Runner: any suite that calls `DG()`
- Output: `test_confusion_matrix` in result JSON and CSV summary
- Manuscript addition: add confusion matrices under severe imbalance, especially for the minority class.

## 30. Robustness Tests

- Code: `label_noise_rate`, `feature_noise_std`, `adversarial_ratio`, `client_fraction`, and `local_epoch_jitter`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite robustness`
- Output: `chapter3_DG_FL/result2/*-robustness.json`
- Manuscript addition: add a robustness table for label noise, feature noise, adversarial clients, partial participation, and device epoch jitter.

## 31. Code Availability and Pseudocode

- Code: reviewer experiment runner and result summarizer are added.
- Pseudocode file: `chapter3_DG_FL/dg_fl_pseudocode.md`
- Manuscript addition: add Algorithm 1 and a code availability statement.

## 34. Hyperparameter Search Protocol

- Code: `compare_server_lr_sensitivity()` and `compare_num_feature_sensitivity()` in `dg.py`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite hyperparams`
- Output: `chapter3_DG_FL/result2/*-server-lr-sensitivity-*.json` and `chapter3_DG_FL/result2/*-num-feature-sensitivity-*.json`
- Manuscript addition: specify search ranges and validation-based model selection.

## 35. Reproducible Data Splitting

- Code: `split_protocol` and `client_class_counts` fields in `DG()` output
- Runner: any suite that calls `DG()`
- Output: `split_protocol` and `client_class_counts` in result JSON and CSV summary
- Manuscript addition: report train/validation/test ratio, seed, alpha, beta, and per-client class distributions.

## 37. Local-global Distortion Cycle

- Code: `_compute_alignment_stats()` records class-wise gradient alignment mean and variance.
- Runner: any DG-FL suite
- Output: `mean_alignment` and `variance`
- Manuscript addition: replace "breaks the cycle" with "mitigates the cycle" and support it using alignment statistics and minority-class metrics.

## 40. Cross-entropy and Long-tail Bias

- Code: `dg-fl-no-gm` and `dg-fl-no-crt` ablation modes in `dg.py`
- Runner: `python chapter3_DG_FL/reviewer_experiments.py --suite ablation`
- Output: `chapter3_DG_FL/result2/*-ablation-components.json`
- Manuscript addition: clarify the two-stage optimization: gradient matching for balanced features and cross-entropy for classifier recalibration.

## Result Summary

- Summarizer: `python chapter3_DG_FL/summarize_reviewer_results.py --result_dir chapter3_DG_FL/result2`
- Output: `chapter3_DG_FL/result2/reviewer_results_summary.csv`
