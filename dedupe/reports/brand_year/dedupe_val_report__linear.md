# Dedupe evaluation report

- Generated: `2025-12-24T17:37:35`
- Mode: `linear`
- Strategy: `brand_year`
- Settings: `models_total/brand_year/learned_settings_classifier_only__linear.pkl`
- Dataset: `data_tot/brand_year/dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.4`

## Dataset

- Pairs: **13924** (match=3481, distinct=10443)

## Threshold-free metrics

- ROC-AUC: **0.994626**
- PR-AUC: **0.989724**

## Threshold sweep

- Best threshold (F1): **0.4**  (F1=0.962259)
- Best threshold (macro-F1): **0.4**  (macro-F1=0.974863)

## Metrics @ chosen threshold

- Precision (class 1): **0.965039**
- Recall (class 1): **0.959494**
- F1 (class 1): **0.962259**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 10322 | 121 |
| True 1 | 141 | 3340 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9865    0.9884    0.9875     10443
           1     0.9650    0.9595    0.9623      3481

    accuracy                         0.9812     13924
   macro avg     0.9758    0.9740    0.9749     13924
weighted avg     0.9812    0.9812    0.9812     13924
```
