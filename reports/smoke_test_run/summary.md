# 📊 Benchmark Results: ROC-AUC
## ⚙️ Run Overview
- **Scope**: 1 Datasets | 5 Models | 3 Seeds
- **Overall Winner**: **TabPFN_3.5** (0.6364 mean roc_auc)

## 📈 Performance Ranking
| Rank | Model | Mean Score | 95% CI | n datasets |
|---|---|---|---|---|| 1 | TabPFN_3.5 | 0.6364 | [0.6364, 0.6364] | 1 || 2 | CatBoost | 0.6195 | [0.5960, 0.6566] | 1 || 3 | MLP | 0.5690 | [0.5455, 0.5859] | 1 || 4 | LightGBM | 0.5572 | [0.5455, 0.5758] | 1 || 5 | XGBoost | 0.4512 | [0.3535, 0.5253] | 1 |
![](figures/average_ranks.png)

## 🏆 Dimensional Winners
Comparing trust (Calibration) and cost (Efficiency):
| Dimension | Winner | Value | Rationale |
|---|---|---|---|
| **Predictive Power** | **TabPFN_3.5** | 0.6364 | Highest mean roc_auc |
| **Calibration** | **TabPFN_3.5** | 0.0781 | Lowest Mean ECE-10 |
| **Efficiency** | **LightGBM** | 3.69s | Lowest Total Wall-time |
| **Footprint** | **CatBoost** | 465MB | Lowest Peak RAM |

## 🔍 Deep Dive Pointers
- **Full Metric Matrix**: `tables/headline_metrics.csv`
- **Per-Dataset Results**: `tables/per_dataset_metrics.csv`
- **Statistical Significance**: `tables/wilcoxon_significance.csv`
