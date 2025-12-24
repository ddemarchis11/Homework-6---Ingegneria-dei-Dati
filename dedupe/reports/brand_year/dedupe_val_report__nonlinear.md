# Dedupe evaluation report

- Generated: `2025-12-24T17:41:29`
- Mode: `nonlinear`
- Strategy: `brand_year`
- Settings: `models_total/brand_year/learned_settings_classifier_only__nonlinear.pkl`
- Dataset: `data_tot/brand_year/dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.33`

## Dataset

- Pairs: **13924** (match=3481, distinct=10443)

## Threshold-free metrics

- ROC-AUC: **0.999616**
- PR-AUC: **0.999131**

## Threshold sweep

- Best threshold (F1): **0.33**  (F1=0.992938)
- Best threshold (macro-F1): **0.33**  (macro-F1=0.995297)

## Metrics @ chosen threshold

- Precision (class 1): **0.996241**
- Recall (class 1): **0.989658**
- F1 (class 1): **0.992938**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 10430 | 13 |
| True 1 | 36 | 3445 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9966    0.9988    0.9977     10443
           1     0.9962    0.9897    0.9929      3481

    accuracy                         0.9965     13924
   macro avg     0.9964    0.9942    0.9953     13924
weighted avg     0.9965    0.9965    0.9965     13924
```
