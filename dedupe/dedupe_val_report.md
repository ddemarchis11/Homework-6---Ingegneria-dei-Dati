# Dedupe evaluation report

- Generated: `2025-12-23T21:51:39`
- Settings: `learned_settings_classifier_only`
- Dataset: `dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.325`

## Dataset

- Pairs: **5664** (match=2832, distinct=2832)

## Threshold-free metrics

- ROC-AUC: **0.991787**
- PR-AUC: **0.991555**

## Threshold sweep

- Best threshold (F1): **0.3175**  (F1=0.968000)
- Best threshold (macro-F1): **0.325**  (macro-F1=0.967507)

## Metrics @ chosen threshold

- Precision (class 1): **0.954358**
- Recall (class 1): **0.981992**
- F1 (class 1): **0.967978**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 2699 | 133 |
| True 1 | 51 | 2781 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9815    0.9530    0.9670      2832
           1     0.9544    0.9820    0.9680      2832

    accuracy                         0.9675      5664
   macro avg     0.9679    0.9675    0.9675      5664
weighted avg     0.9679    0.9675    0.9675      5664
```
