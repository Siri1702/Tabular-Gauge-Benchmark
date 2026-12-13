# Reproducibility and Implementation Details

This document describes the software environment, model configurations, data preparation, hyperparameter optimization, cross-validation, evaluation, and computational profiling used in **“Tabular Foundation Models Across Data Regimes: A Multi-Dimensional Comparison with Traditional Learners.”** It accompanies the Stage I, Stage II, and label-permutation results in this directory.

The experiments are organized into two stages. Stage I compares two tabular foundation models with conventional learners across a broad set of OpenML-CC18 classification tasks. Stage II examines how model performance changes across training-set sizes using matched subsamples and repeated runs. A label-permutation control provides an additional diagnostic of the role of feature–label correspondence.

## 1. Experimental Overview

| Component | Datasets | Models | Repeated runs |
|---|---:|---|---:|
| Stage I | 15 OpenML-CC18 binary-classification datasets | TabPFN-v2, SAP-RPT-1, XGBoost, LightGBM, CatBoost, and MLP | 5 seeds per dataset |
| Stage II | 8 OpenML-CC18 binary-classification datasets | TabPFN-v2, XGBoost, LightGBM, CatBoost, and MLP | 5 seeds at each training size |
| Label-permutation control | Banknote Authentication, KC1, and Spambase | TabPFN-v2 | 3 seeds, 5 training sizes, clean and shuffled-label conditions |

SAP-RPT-1 is included in the Stage-I foundation-model comparison. TabPFN-v2 is carried forward to the Stage-II training-size analysis.

## 2. Dataset Selection and Preparation

### 2.1 Selection criteria

Datasets were selected from OpenML-CC18 using the following criteria:

1. Binary-classification tasks.
2. More than 1,000 training observations after an 80:20 train-test split.
3. At least 100 observations in the held-out test partition.
4. At most one selected dataset from each application domain.

### 2.2 Stage-II dataset inventory

| Dataset | OpenML ID | Application domain | Training rows | Test rows |
|---|---:|---|---:|---:|
| Australian | 40536 | Finance | 6,702 | 1,676 |
| Banknote Authentication | 1462 | Security | 1,097 | 275 |
| KC1 | 1067 | Software engineering | 1,687 | 422 |
| Ozone Level | 1487 | Environmental monitoring | 2,027 | 507 |
| Phoneme | 1489 | Audio | 4,323 | 1,081 |
| Sick | 1050 | Healthcare | 3,017 | 755 |
| Spambase | 44 | Text-derived features | 3,680 | 921 |
| Titanic | 40945 | Historical data | 1,047 | 262 |

### 2.3 Train-test split and preprocessing

For Stage II, each dataset is partitioned using a stratified 80:20 train-test split with `random_state=42`. The held-out test partition remains fixed across models, training sizes, and seeds within each dataset.

Preprocessing is performed through the respective model implementations and wrappers. Categorical features are handled according to each model's supported input representation, including native categorical handling where available. Missing values are handled using model-specific behaviour. The MLP uses a `StandardScaler` followed by an `MLPClassifier` pipeline.

## 3. Stage-II Training-Size and Subsampling Protocol

The Stage-II training-size grid is:

\[
N \in \{25, 50, 100, 200, 300, 500, 750, 1000, \text{full}\}.
\]

Five random seeds are used: `0, 1, 2, 3, 4`. For each dataset, seed, and training size, a stratified subsample is drawn without replacement using:

```text
numpy.random.default_rng(seed * 1000 + 31)
```

The same sampled training observations are used by every model within a `(dataset, seed, N)` condition. This creates matched model comparisons while varying the labelled context across seeds. The `full` condition uses the entire post-split training partition for the corresponding dataset; therefore, its sample count is dataset-specific.

The Stage-II experiment grid contains 8 datasets, 5 models, 9 training-size conditions, and 5 seeds, for a total of 1,800 model–dataset–size–seed evaluations.

## 4. Model Implementations and Configurations

### 4.1 Software versions

The Stage-II experiments use the following software environment.

| Component | Package | Version |
|---|---|---:|
| Python | Python | 3.13.5 |
| TabPFN-v2 | `tabpfn` | 8.0.8 |
| XGBoost | `xgboost` | 3.3.0 |
| LightGBM | `lightgbm` | 4.6.0 |
| CatBoost | `catboost` | 1.2.10 |
| MLP implementation | `scikit-learn` | 1.9.0 |
| Hyperparameter optimization | `optuna` | 4.9.0 |
| Deep-learning backend | `torch` | 2.12.1 |
| OpenML interface | `openml` | 0.15.1 |
| Tabular-Gauge benchmark package | `tabular-gauge` | 0.1.0 |

### 4.2 TabPFN-v2

TabPFN-v2 is evaluated in zero-shot in-context learning mode. The labelled training subset is supplied as context at inference time; no task-specific gradient-based parameter updates or Optuna search are performed.

| Parameter | Setting |
|---|---|
| `n_estimators` | `8` |
| `max_context_size` | `8000` |
| `ignore_pretraining_limits` | `True` |
| Task-specific HPO | None (zero-shot) |

### 4.3 SAP-RPT-1

SAP-RPT-1 is evaluated in Stage I as the semantics-aware tabular foundation-model comparator. It uses column-header and cell-content semantic representations and a PyTorch/CUDA inference backend.

### 4.4 XGBoost

XGBoost is trained separately for each Stage-II `(dataset, N, seed)` condition. The fixed model settings are `objective=binary:logistic`, `tree_method=hist`, and `eval_metric=auc`. The remaining model parameters are selected through the Optuna search described in Section 5.

### 4.5 LightGBM

LightGBM is trained separately for each Stage-II `(dataset, N, seed)` condition. The fixed model settings are `objective=binary`, `metric=auc`, and `verbosity=-1`. The remaining model parameters are selected through Optuna.

### 4.6 CatBoost

CatBoost is trained separately for each Stage-II `(dataset, N, seed)` condition. File writing is disabled using `allow_writing_files=False`, and a per-instance training directory is used for each run to avoid run-directory collisions. Model parameters are selected through Optuna.

### 4.7 Multilayer perceptron

The MLP is implemented as a scikit-learn pipeline with `StandardScaler` followed by `MLPClassifier`. The hidden-layer architecture and optimization parameters are selected through Optuna. `early_stopping=False` is used.

## 5. Optuna Hyperparameter Optimization

### 5.1 Common tuning protocol

Conventional baselines are tuned independently for each Stage-II dataset, training size, and seed. Optuna's TPE sampler is used for the search. The search budget and timeout are model-specific.

| Model | Optuna trials per condition | Cross-validation | Timeout per Optuna run |
|---|---:|---|---:|
| XGBoost | 10 | 3-fold stratified | 120 seconds |
| LightGBM | 10 | 3-fold stratified | 120 seconds |
| CatBoost | 10 | 3-fold stratified | 120 seconds |
| MLP | 8 | 3-fold stratified | 90 seconds |
| TabPFN-v2 | 0 | Not applicable | Not applicable |

The per-cell model `random_state` is set using the corresponding experimental seed. TabPFN-v2 is evaluated without downstream hyperparameter optimization.

### 5.2 XGBoost search space

| Hyperparameter | Search range / distribution |
|---|---|
| `n_estimators` | Integer: 100–1,000 |
| `max_depth` | Integer: 3–10 |
| `learning_rate` | Log-uniform: 0.01–0.3 |
| `min_child_weight` | 1–10 |
| `reg_alpha` | 0–1 |
| `reg_lambda` | 0.5–2 |
| `subsample` | 0.6–1.0 |
| `colsample_bytree` | 0.6–1.0 |

Fixed settings: `objective=binary:logistic`, `tree_method=hist`, and `eval_metric=auc`.

### 5.3 LightGBM search space

| Hyperparameter | Search range / distribution |
|---|---|
| `n_estimators` | Integer: 100–1,000 |
| `max_depth` | Integer: 3–12 |
| `learning_rate` | Log-uniform: 0.01–0.3 |
| `min_child_samples` | Integer: 5–50 |
| `num_leaves` | Integer: 15–255 |
| `subsample` | 0.6–1.0 |
| `colsample_bytree` | 0.6–1.0 |

Fixed settings: `objective=binary`, `metric=auc`, and `verbosity=-1`.

### 5.4 CatBoost search space

| Hyperparameter | Search range / distribution |
|---|---|
| `iterations` | Integer: 100–1,000 |
| `depth` | Integer: 4–10 |
| `learning_rate` | Log-uniform: 0.01–0.3 |
| `l2_leaf_reg` | 1–10 |
| `border_count` | Integer: 32–255 |

Fixed setting: `allow_writing_files=False`; each run uses a separate training directory.

### 5.5 MLP search space

| Hyperparameter | Search range / distribution |
|---|---|
| `hidden_layer_sizes` | Categorical: `(64,)`, `(128,)`, `(256,)`, `(128, 64)`, `(256, 128)`, `(256, 128, 64)` |
| `learning_rate_init` | Log-uniform: \(10^{-4}\)–\(10^{-2}\) |
| `alpha` (L2 regularization) | Log-uniform: \(10^{-5}\)–\(10^{-1}\) |
| `max_iter` | Integer: 400–1,000 |
| `tol` | Log-uniform: \(10^{-5}\)–\(10^{-3}\) |

The MLP pipeline applies standardization before fitting the selected `MLPClassifier` configuration, with `early_stopping=False`.

## 6. Cross-Validation Procedure

Three-fold stratified cross-validation is used within each Stage-II `(dataset, N, seed)` condition for Optuna tuning. The folds preserve class proportions as far as the available minority-class observations permit. Each trial is evaluated using the training subset for that condition, and the selected configuration is used for the corresponding model run.

For the two smallest, highly imbalanced conditions—Sick at `N=25` and Ozone Level at `N=25`—the available minority-class observations do not support the planned three stratified folds. A single-fit fallback is used for these conditions.

## 7. Evaluation Metrics and Statistical Analysis

### 7.1 Predictive performance and calibration

ROC-AUC is the primary predictive metric. The additional recorded metrics are PR-AUC, Brier score, log-loss, and balanced accuracy. Calibration is evaluated using Expected Calibration Error with 10 equal-width bins (ECE-10). The reported calibration metrics are computed from raw model probabilities without post-hoc calibration.

### 7.2 Statistical comparisons

For inferential comparisons, repeated seed-level scores are averaged within each dataset so that the dataset is the unit of analysis.

- **Stage I:** Two-sided exact Wilcoxon signed-rank tests compare TabPFN-v2 with each comparator across the 15 dataset-level observations. Holm correction is applied across the five comparator tests.
- **Stage II omnibus analysis:** Friedman tests compare the five model families at each training size. Holm correction is applied across the nine training-size-specific omnibus tests.
- **Stage II pairwise analysis:** Two-sided exact Wilcoxon signed-rank tests compare TabPFN-v2 with each of the four conventional baselines over the eight dataset-level observations at each training size. Holm correction is applied jointly across the 36 pairwise tests.
- **Uncertainty intervals:** The hierarchical bootstrap resamples dataset clusters and seeds within selected datasets. The Stage-II gap analysis uses 20,000 replicates and analysis seed `20261128`.

The five seeds characterize variability across labelled training subsamples; they are not treated as independent tabular tasks. Comparisons across training sizes are interpreted within the same benchmark datasets and fixed test partitions.

## 8. Computational Environment and Resource Profiling

The Stage-II experiments are run on Windows 11 (x86-64), using a single process per experimental cell and CPU execution. The TabPFN CPU configuration enables large-dataset execution with:

```text
TABPFN_ALLOW_CPU_LARGE_DATASET=1
```

SAP-RPT-1 uses a GPU-resident PyTorch/CUDA backend in the Stage-I comparison.

The resource measurements are defined as follows:

- **Peak memory (`peak_memory_mb`):** operating-system-measured peak resident-set memory during the model fit-and-predict run.
- **Inference latency (`ms_per_test_row`):** prediction time normalized by the number of test observations, reported in milliseconds per test row.
- **Tuning time:** time spent on the model-specific Optuna search; TabPFN-v2 has no task-specific tuning stage.

Memory, inference latency, and tuning time are reported separately because they characterize different computational costs.

## 9. Label-Permutation Negative Control

The label-permutation control evaluates TabPFN-v2 on Banknote Authentication, KC1, and Spambase across five training sizes and three seeds. It compares the clean-label condition with a shuffled-label condition while retaining the feature observations. The control is designed to disrupt the original feature–label correspondence in the supplied examples and assess whether predictive performance depends on informative supervised context.

The corresponding run-level records are provided in `Ablation/shuffled_labels_results.csv`.

## 10. Supporting Research Evidence

The files in this directory provide the run-level outputs and visual summaries associated with the manuscript.

| Directory / file | Contents |
|---|---|
| `Stage I/results.csv` | Stage-I model-level results across datasets and seeds |
| `Stage I/paired_stats.csv` | Stage-I paired-comparison statistics |
| `Stage II/multiseed_few_shot_results.csv` | Stage-II model results across datasets, training sizes, and seeds |
| `Stage II/per_dataset_crossover_with_ci.csv` | Dataset-level crossover summary |
| `Ablation/shuffled_labels_results.csv` | Clean and shuffled-label ablation results |
| `Figures/` | Learning curves, performance-gap, calibration, resource-profile, label-permutation, and Pareto trade-off figures in PDF and PNG formats |

The benchmark implementation and evaluation workflow are available in the [Tabular-Gauge-Benchmark repository](https://github.com/Siri1702/Tabular-Gauge-Benchmark). This directory contains the paper-specific results and the implementation details needed to interpret the reported experiments.
