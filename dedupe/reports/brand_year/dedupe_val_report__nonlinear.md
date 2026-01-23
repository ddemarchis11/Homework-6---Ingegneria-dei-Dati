# Dedupe evaluation report

- Generated: `2026-01-22T17:20:37`
- Mode: `nonlinear`
- Strategy: `brand_year`
- Settings: `models_total/brand_year/learned_settings_classifier_only__nonlinear_old.pkl`
- Dataset: `data_tot/brand_year/dedupe_val.json`
- Optimize: `macro_f1`
- Threshold: `0.0075`

## Dataset

- Pairs: **14024** (match=3506, distinct=10518)

## Threshold-free metrics

- ROC-AUC: **0.999511**
- PR-AUC: **0.998826**

## Threshold sweep

- Best threshold (F1): **0.0075**  (F1=0.987284)
- Best threshold (macro-F1): **0.0075**  (macro-F1=0.991528)

## Metrics @ chosen threshold

- Precision (class 1): **0.989121**
- Recall (class 1): **0.985454**
- F1 (class 1): **0.987284**

## Confusion matrix

| | Pred 0 | Pred 1 |
|---|---:|---:|
| True 0 | 10480 | 38 |
| True 1 | 51 | 3455 |

## Classification report

```
precision    recall  f1-score   support

           0     0.9952    0.9964    0.9958     10518
           1     0.9891    0.9855    0.9873      3506

    accuracy                         0.9937     14024
   macro avg     0.9921    0.9909    0.9915     14024
weighted avg     0.9936    0.9937    0.9936     14024
```
