# Dedupe evaluation report

- Generated: `2025-12-23T21:47:36`
- Settings: `learned_settings_classifier_only`
- Dataset: `dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.1775`

## Dataset

- Pairs: **5664** (match=2832, distinct=2832)

## Threshold-free metrics

- ROC-AUC: **0.999506**
- PR-AUC: **0.999591**

## Threshold sweep

- Best threshold (F1): **0.1775**  (F1=0.996645)
- Best threshold (macro-F1): **0.1775**  (macro-F1=0.996645)

## Metrics @ chosen threshold

- Precision (class 1): **0.996821**
- Recall (class 1): **0.996469**
- F1 (class 1): **0.996645**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 2823 | 9 |
| True 1 | 10 | 2822 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9965    0.9968    0.9966      2832
           1     0.9968    0.9965    0.9966      2832

    accuracy                         0.9966      5664
   macro avg     0.9966    0.9966    0.9966      5664
weighted avg     0.9966    0.9966    0.9966      5664
```
