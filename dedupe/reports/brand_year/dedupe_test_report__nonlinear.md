# Dedupe evaluation report

- Generated: `2025-12-24T17:43:03`
- Mode: `nonlinear`
- Strategy: `brand_year`
- Settings: `models_total/brand_year/learned_settings_classifier_only__nonlinear.pkl`
- Dataset: `data_tot/brand_year/dedupe_test.json`
- Optimize: `macro_f1`
- Threshold: `0.33`

## Dataset

- Pairs: **16535** (match=4819, distinct=11716)

## Threshold-free metrics

- ROC-AUC: **0.999625**
- PR-AUC: **0.999346**

## Metrics @ chosen threshold

- Precision (class 1): **0.993555**
- Recall (class 1): **0.991700**
- F1 (class 1): **0.992626**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 11685 | 31 |
| True 1 | 40 | 4779 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9966    0.9974    0.9970     11716
           1     0.9936    0.9917    0.9926      4819

    accuracy                         0.9957     16535
   macro avg     0.9951    0.9945    0.9948     16535
weighted avg     0.9957    0.9957    0.9957     16535
```
