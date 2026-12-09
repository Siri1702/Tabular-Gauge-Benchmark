# Few-Shot Learning Analysis: smoke_test_run

This report analyzes model performance as the training set size increases from 20 to full.

## 📈 Key Findings
- **Smallest Regime (20 samples)**: The top performer is **MLP**.
- **Largest Regime (full)**: The top performer is **TabPFN_3.5**.
- **Trend**: There is a shift in leadership from MLP to TabPFN_3.5 as more data is provided.

## 🖼️ Visualizations
- **Learning Curves**: `figures/learning_curves_roc_auc.png`
- **Efficiency Scaling**: `figures/time_scaling.png` and `figures/memory_scaling.png`
- **Stability Heatmap**: `figures/stability_heatmap.png`

## 📊 Data Tables
- Detailed performance by size: `tables/performance_by_size.csv`
- Seed-stability analysis: `tables/stability_by_size.csv`
