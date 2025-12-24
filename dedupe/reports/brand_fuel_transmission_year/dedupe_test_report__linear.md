# Dedupe evaluation report

- Generated: `2025-12-24T17:40:40`
- Mode: `linear`
- Strategy: `brand_fuel_transmission_year`
- Settings: `models_total/brand_fuel_transmission_year/learned_settings_classifier_only__linear.pkl`
- Dataset: `data_tot/brand_fuel_transmission_year/dedupe_test.json`
- Optimize: `macro_f1`
- Threshold: `0.625`

## Dataset

- Pairs: **12085** (match=4577, distinct=7508)

## Threshold-free metrics

- ROC-AUC: **0.993730**
- PR-AUC: **0.992939**

## Metrics @ chosen threshold

- Precision (class 1): **0.990654**
- Recall (class 1): **0.926371**
- F1 (class 1): **0.957435**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 7468 | 40 |
| True 1 | 337 | 4240 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9568    0.9947    0.9754      7508
           1     0.9907    0.9264    0.9574      4577

    accuracy                         0.9688     12085
   macro avg     0.9737    0.9605    0.9664     12085
weighted avg     0.9696    0.9688    0.9686     12085
```
