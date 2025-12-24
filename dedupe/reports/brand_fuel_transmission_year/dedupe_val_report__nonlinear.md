# Dedupe evaluation report

- Generated: `2025-12-24T17:41:38`
- Mode: `nonlinear`
- Strategy: `brand_fuel_transmission_year`
- Settings: `models_total/brand_fuel_transmission_year/learned_settings_classifier_only__nonlinear.pkl`
- Dataset: `data_tot/brand_fuel_transmission_year/dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.1225`

## Dataset

- Pairs: **9151** (match=3293, distinct=5858)

## Threshold-free metrics

- ROC-AUC: **0.999505**
- PR-AUC: **0.999299**

## Threshold sweep

- Best threshold (F1): **0.1225**  (F1=0.993749)
- Best threshold (macro-F1): **0.1225**  (macro-F1=0.995129)

## Metrics @ chosen threshold

- Precision (class 1): **0.997857**
- Recall (class 1): **0.989675**
- F1 (class 1): **0.993749**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 5851 | 7 |
| True 1 | 34 | 3259 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9942    0.9988    0.9965      5858
           1     0.9979    0.9897    0.9937      3293

    accuracy                         0.9955      9151
   macro avg     0.9960    0.9942    0.9951      9151
weighted avg     0.9955    0.9955    0.9955      9151
```
