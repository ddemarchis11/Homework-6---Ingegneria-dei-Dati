# Dedupe evaluation report

- Generated: `2025-12-24T17:43:42`
- Mode: `nonlinear`
- Strategy: `brand_fuel_transmission_year`
- Settings: `models_total/brand_fuel_transmission_year/learned_settings_classifier_only__nonlinear.pkl`
- Dataset: `data_tot/brand_fuel_transmission_year/dedupe_test.json`
- Optimize: `macro_f1`
- Threshold: `0.1225`

## Dataset

- Pairs: **12085** (match=4577, distinct=7508)

## Threshold-free metrics

- ROC-AUC: **0.999547**
- PR-AUC: **0.999503**

## Metrics @ chosen threshold

- Precision (class 1): **0.996283**
- Recall (class 1): **0.995630**
- F1 (class 1): **0.995957**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 7491 | 17 |
| True 1 | 20 | 4557 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9973    0.9977    0.9975      7508
           1     0.9963    0.9956    0.9960      4577

    accuracy                         0.9969     12085
   macro avg     0.9968    0.9967    0.9967     12085
weighted avg     0.9969    0.9969    0.9969     12085
```
