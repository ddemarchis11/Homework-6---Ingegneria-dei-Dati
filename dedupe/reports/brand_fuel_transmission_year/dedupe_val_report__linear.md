# Dedupe evaluation report

- Generated: `2025-12-24T17:37:37`
- Mode: `linear`
- Strategy: `brand_fuel_transmission_year`
- Settings: `models_total/brand_fuel_transmission_year/learned_settings_classifier_only__linear.pkl`
- Dataset: `data_tot/brand_fuel_transmission_year/dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.625`

## Dataset

- Pairs: **9151** (match=3293, distinct=5858)

## Threshold-free metrics

- ROC-AUC: **0.993451**
- PR-AUC: **0.993960**

## Threshold sweep

- Best threshold (F1): **0.625**  (F1=0.973509)
- Best threshold (macro-F1): **0.625**  (macro-F1=0.979537)

## Metrics @ chosen threshold

- Precision (class 1): **0.993675**
- Recall (class 1): **0.954145**
- F1 (class 1): **0.973509**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 5838 | 20 |
| True 1 | 151 | 3142 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9748    0.9966    0.9856      5858
           1     0.9937    0.9541    0.9735      3293

    accuracy                         0.9813      9151
   macro avg     0.9842    0.9754    0.9795      9151
weighted avg     0.9816    0.9813    0.9812      9151
```
