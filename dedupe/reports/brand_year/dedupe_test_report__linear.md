# Dedupe evaluation report

- Generated: `2025-12-24T17:40:52`
- Mode: `linear`
- Strategy: `brand_year`
- Settings: `models_total/brand_year/learned_settings_classifier_only__linear.pkl`
- Dataset: `data_tot/brand_year/dedupe_test.json`
- Optimize: `macro_f1`
- Threshold: `0.4`

## Dataset

- Pairs: **16535** (match=4819, distinct=11716)

## Threshold-free metrics

- ROC-AUC: **0.992243**
- PR-AUC: **0.986100**

## Metrics @ chosen threshold

- Precision (class 1): **0.953610**
- Recall (class 1): **0.942727**
- F1 (class 1): **0.948137**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 11495 | 221 |
| True 1 | 276 | 4543 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9766    0.9811    0.9788     11716
           1     0.9536    0.9427    0.9481      4819

    accuracy                         0.9699     16535
   macro avg     0.9651    0.9619    0.9635     16535
weighted avg     0.9699    0.9699    0.9699     16535
```
