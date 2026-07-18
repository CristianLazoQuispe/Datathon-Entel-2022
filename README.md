# 🏆 Entel Telecom Forecasting Datathon 2022 — 1st Place

Weekly **demand forecasting** for telecom devices across brands, models, regions and points of
sale. This solution won **1st place** in the Entel 2022 datathon (Kaggle).

> **Author:** Cristian Lazo Quispe · [LinkedIn](https://www.linkedin.com/in/cristian-lazo-quispe) · [Portfolio](https://cristianlazoquispe.github.io)

---

## Problem

Given historical weekly sales per SKU and location, forecast the demand for upcoming weeks.
Each row is a `(brand, product range, model, department, point of sale)` combination with a
time series of weekly units (`SEMANA_01 … SEMANA_NN`). The evaluation metric is **RMSE**.

## Approach

| Stage | What I did |
|-------|-----------|
| **EDA & preprocessing** | Explored seasonality and sparsity across thousands of SKU/location series; handled long-tailed, intermittent demand. |
| **Feature engineering** | Built lag / shift features, rolling-window aggregates and demand ratios; framed the horizon with a configurable `SHIFT`. |
| **Modeling** | Trained and tuned three gradient-boosting models — **LightGBM, XGBoost, CatBoost** — with K-Fold / Stratified K-Fold validation. |
| **Validation** | Used **adversarial validation** to check train/test distribution shift and select a robust validation scheme. |
| **Ensembling** | Blended the three boosters into a final ensemble that minimized RMSE. |
| **Submission** | Generated forecasts (including a demand-ratio variant) for the final leaderboard. |

## Repository structure

```
Codes/    Jupyter notebooks: preprocessing → EDA → feature/dataset creation →
          per-model training (LGBM / XGBoost / CatBoost) → ensemble → submission → adversarial
Src/      Reusable training utilities (training.py, model wrappers, submission analysis)
Data/     Input data (see note below)
Results/  Model outputs and feature-importance plots
```

## Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `LightGBM` · `XGBoost` · `CatBoost` · `matplotlib` · `seaborn`

## Key takeaways

- Gradient-boosting ensembles with careful lag/ratio feature engineering outperform heavier
  deep-learning approaches on tabular, intermittent-demand forecasting.
- **Adversarial validation** is essential when the test period distribution differs from training —
  the same class of problem as production **model drift**.

---

> ⚠️ **Data notice:** the competition dataset belongs to Entel and is included here only for
> reproducibility context. It is not licensed for redistribution — remove or replace it before
> making this repository public.
