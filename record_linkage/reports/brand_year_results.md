# Record Linkage Report — brand_year

- Generated: **2026-01-22 19:21:07**
- Output File: `reports/brand_year_results.md`

## Parametri Usati
```json
{
  "T_TIME_THRESHOLD": 7.0,
  "TH_PRICE_NEAR": 0.03,
  "TH_MILEAGE_NEAR": 0.03,
  "TH_PRICE_FAR": 0.15,
  "TH_MILEAGE_FAR": 0.1,
  "TH_GEO_MAX_KM": 15.0,
  "TH_MODEL_COSINE": 0.8,
  "MIN_MATCH_SCORE": 0.8
}
```

## Risultati per Split
### TRAIN

- Records Left/Right: **13609 / 13460**
- Candidate Pairs: **130652**
- Ground Truth (Matches): **32663**
- Predicted Matches: **34142**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.9084 |
| Recall | 0.9495 |
| F1 Score | 0.9285 |

#### Confusion Counts
```text
TP=31013  FP=3129  FN=1650  TN=94860

```

---
### VAL

- Records Left/Right: **1557 / 1559**
- Candidate Pairs: **14024**
- Ground Truth (Matches): **3506**
- Predicted Matches: **3456**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.9387 |
| Recall | 0.9253 |
| F1 Score | 0.9319 |

#### Confusion Counts
```text
TP=3244  FP=212  FN=262  TN=10306

```

---
### TEST

- Records Left/Right: **1753 / 1730**
- Candidate Pairs: **19316**
- Ground Truth (Matches): **4829**
- Predicted Matches: **4937**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.9228 |
| Recall | 0.9435 |
| F1 Score | 0.9330 |

#### Confusion Counts
```text
TP=4556  FP=381  FN=273  TN=14106

```

---
