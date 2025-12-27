# Ditto — Evaluation report

## Config
- model_pt: `trained_models/model_S1.pt`
- base_model/lm: `distilbert`
- val: `data/brand_fuel_transmission_year/val.txt`
- test: `data/brand_fuel_transmission_year/test.txt`
- batch_size: `32`
- metric_for_tuning: `f1`
- step: `0.01`

## Quick losses
- val CE loss: **0.027390**
- test CE loss: **0.021300**

## Selected threshold (from validation)
- **threshold = 0.3200**

## Validation metrics @ selected threshold
- Accuracy: **0.9927**
- Precision: **0.9978**
- Recall: **0.9818**
- F1: **0.9897**
- ROC-AUC: **0.9996477003009892**
- PR-AUC (AvgPrecision): **0.9994077421631232**

### Confusion matrix (val)
| | Pred 0 | Pred 1 |
|---:|---:|---:|
| True 0 | 5851 | 7 |
| True 1 | 60 | 3233 |

### Classification report (val)
```text
              precision    recall  f1-score   support

           0     0.9898    0.9988    0.9943      5858
           1     0.9978    0.9818    0.9897      3293

    accuracy                         0.9927      9151
   macro avg     0.9938    0.9903    0.9920      9151
weighted avg     0.9927    0.9927    0.9927      9151

```
## Validation sweep — top 20 by F1
| thr | acc | prec | rec | f1 |
|---:|---:|---:|---:|---:|
| 0.32 | 0.9927 | 0.9978 | 0.9818 | 0.9897 |
| 0.30 | 0.9926 | 0.9975 | 0.9818 | 0.9896 |
| 0.31 | 0.9926 | 0.9975 | 0.9818 | 0.9896 |
| 0.34 | 0.9926 | 0.9981 | 0.9812 | 0.9896 |
| 0.35 | 0.9926 | 0.9981 | 0.9812 | 0.9896 |
| 0.37 | 0.9926 | 0.9988 | 0.9806 | 0.9896 |
| 0.38 | 0.9926 | 0.9991 | 0.9803 | 0.9896 |
| 0.39 | 0.9926 | 0.9994 | 0.9800 | 0.9896 |
| 0.25 | 0.9925 | 0.9960 | 0.9830 | 0.9895 |
| 0.29 | 0.9925 | 0.9972 | 0.9818 | 0.9894 |
| 0.33 | 0.9925 | 0.9978 | 0.9812 | 0.9894 |
| 0.36 | 0.9925 | 0.9981 | 0.9809 | 0.9894 |
| 0.40 | 0.9925 | 0.9994 | 0.9797 | 0.9894 |
| 0.26 | 0.9924 | 0.9960 | 0.9827 | 0.9893 |
| 0.41 | 0.9924 | 0.9994 | 0.9794 | 0.9893 |
| 0.28 | 0.9922 | 0.9966 | 0.9818 | 0.9891 |
| 0.42 | 0.9922 | 0.9994 | 0.9790 | 0.9891 |
| 0.27 | 0.9921 | 0.9960 | 0.9821 | 0.9890 |
| 0.43 | 0.9921 | 0.9994 | 0.9787 | 0.9890 |
| 0.24 | 0.9920 | 0.9945 | 0.9833 | 0.9889 |

---
## Test metrics (using selected threshold)
- threshold: `0.3200`

- Accuracy: **0.9932**
- Precision: **0.9934**
- Recall: **0.9886**
- F1: **0.9910**
- ROC-AUC: **0.9996154418754728**
- PR-AUC (AvgPrecision): **0.9994342767268718**

### Confusion matrix (test)
| | Pred 0 | Pred 1 |
|---:|---:|---:|
| True 0 | 7478 | 30 |
| True 1 | 52 | 4525 |

### Classification report (test)
```text
              precision    recall  f1-score   support

           0     0.9931    0.9960    0.9945      7508
           1     0.9934    0.9886    0.9910      4577

    accuracy                         0.9932     12085
   macro avg     0.9933    0.9923    0.9928     12085
weighted avg     0.9932    0.9932    0.9932     12085

```
