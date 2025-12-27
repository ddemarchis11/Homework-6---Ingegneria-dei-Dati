# Ditto — Evaluation report

## Config
- model_pt: `trained_models/model_S2.pt`
- base_model/lm: `distilbert`
- val: `data/brand_year/val.txt`
- test: `data/brand_year/test.txt`
- batch_size: `32`
- metric_for_tuning: `f1`
- step: `0.01`

## Quick losses
- val CE loss: **0.017600**
- test CE loss: **0.017959**

## Selected threshold (from validation)
- **threshold = 0.3600**

## Validation metrics @ selected threshold
- Accuracy: **0.9948**
- Precision: **0.9954**
- Recall: **0.9839**
- F1: **0.9896**
- ROC-AUC: **0.9997819382179557**
- PR-AUC (AvgPrecision): **0.9993807977611767**

### Confusion matrix (val)
| | Pred 0 | Pred 1 |
|---:|---:|---:|
| True 0 | 10427 | 16 |
| True 1 | 56 | 3425 |

### Classification report (val)
```text
              precision    recall  f1-score   support

           0     0.9947    0.9985    0.9966     10443
           1     0.9954    0.9839    0.9896      3481

    accuracy                         0.9948     13924
   macro avg     0.9950    0.9912    0.9931     13924
weighted avg     0.9948    0.9948    0.9948     13924

```
## Validation sweep — top 20 by F1
| thr | acc | prec | rec | f1 |
|---:|---:|---:|---:|---:|
| 0.36 | 0.9948 | 0.9954 | 0.9839 | 0.9896 |
| 0.37 | 0.9947 | 0.9953 | 0.9833 | 0.9893 |
| 0.38 | 0.9947 | 0.9953 | 0.9833 | 0.9893 |
| 0.47 | 0.9947 | 0.9968 | 0.9819 | 0.9893 |
| 0.49 | 0.9947 | 0.9971 | 0.9816 | 0.9893 |
| 0.50 | 0.9947 | 0.9971 | 0.9816 | 0.9893 |
| 0.53 | 0.9947 | 0.9980 | 0.9808 | 0.9893 |
| 0.54 | 0.9947 | 0.9980 | 0.9808 | 0.9893 |
| 0.55 | 0.9947 | 0.9982 | 0.9805 | 0.9893 |
| 0.32 | 0.9946 | 0.9936 | 0.9848 | 0.9892 |
| 0.35 | 0.9946 | 0.9945 | 0.9839 | 0.9892 |
| 0.40 | 0.9946 | 0.9956 | 0.9828 | 0.9892 |
| 0.41 | 0.9946 | 0.9956 | 0.9828 | 0.9892 |
| 0.42 | 0.9946 | 0.9959 | 0.9825 | 0.9892 |
| 0.48 | 0.9946 | 0.9968 | 0.9816 | 0.9891 |
| 0.51 | 0.9946 | 0.9977 | 0.9808 | 0.9891 |
| 0.52 | 0.9946 | 0.9977 | 0.9808 | 0.9891 |
| 0.31 | 0.9945 | 0.9930 | 0.9851 | 0.9890 |
| 0.33 | 0.9945 | 0.9936 | 0.9845 | 0.9890 |
| 0.34 | 0.9945 | 0.9942 | 0.9839 | 0.9890 |

---
## Test metrics (using selected threshold)
- threshold: `0.3600`

- Accuracy: **0.9931**
- Precision: **0.9878**
- Recall: **0.9886**
- F1: **0.9882**
- ROC-AUC: **0.9997500682083006**
- PR-AUC (AvgPrecision): **0.9994279517562307**

### Confusion matrix (test)
| | Pred 0 | Pred 1 |
|---:|---:|---:|
| True 0 | 11657 | 59 |
| True 1 | 55 | 4764 |

### Classification report (test)
```text
              precision    recall  f1-score   support

           0     0.9953    0.9950    0.9951     11716
           1     0.9878    0.9886    0.9882      4819

    accuracy                         0.9931     16535
   macro avg     0.9915    0.9918    0.9917     16535
weighted avg     0.9931    0.9931    0.9931     16535

```
