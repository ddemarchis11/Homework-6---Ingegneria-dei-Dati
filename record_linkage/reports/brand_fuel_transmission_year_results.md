# Record Linkage Report — brand_fuel_transmission_year

- Generated: **2026-01-22 19:22:48**
- Output File: `reports/brand_fuel_transmission_year_results.md`

## Parametri Usati
```json
{
  "T_TIME_THRESHOLD": 7.0,
  "TH_PRICE_NEAR": 0.03,
  "TH_MILEAGE_NEAR": 0.03,
  "TH_PRICE_FAR": 0.15,
  "TH_MILEAGE_FAR": 0.1,
  "TH_GEO_MAX_KM": 5.0,
  "TH_MODEL_COSINE": 0.9,
  "MIN_MATCH_SCORE": 0.8
}
```

## Risultati per Split
### TRAIN

- Records Left/Right: **12766 / 12691**
- Candidate Pairs: **122768**
- Ground Truth (Matches): **30692**
- Predicted Matches: **33589**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.8791 |
| Recall | 0.9621 |
| F1 Score | 0.9187 |

#### Confusion Counts
```text
TP=29529  FP=4060  FN=1163  TN=88016

```

---
### VAL

- Records Left/Right: **1462 / 1465**
- Candidate Pairs: **13228**
- Ground Truth (Matches): **3307**
- Predicted Matches: **3320**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.9325 |
| Recall | 0.9362 |
| F1 Score | 0.9344 |

#### Confusion Counts
```text
TP=3096  FP=224  FN=211  TN=9697

```

---
### TEST

- Records Left/Right: **1602 / 1602**
- Candidate Pairs: **18141**
- Ground Truth (Matches): **4586**
- Predicted Matches: **4909**
- Blocking Recall: 100.00%

| Metric | Value |
|---|---:|
| Precision | 0.8941 |
| Recall | 0.9570 |
| F1 Score | 0.9245 |

#### Confusion Counts
```text
TP=4389  FP=520  FN=197  TN=13035

```

---
