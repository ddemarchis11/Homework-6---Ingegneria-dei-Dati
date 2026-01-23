# Record Linkage Report — brand_year (TEST)

- Generated: **2026-01-22 19:30:49**
- Params file: `reports/brand_year_best_params.json`
- Output File: `reports/brand_year_test_best_report.md`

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

## Risultati

- Records Left/Right: **1753 / 1730**
- Candidate Pairs: **19316**
- Ground Truth (Matches): **4829**
- Predicted Matches: **4937**

| Metric | Value |
|---|---:|
| Precision | 0.9228 |
| Recall | 0.9435 |
| F1 Score | 0.9330 |

### Confusion Counts (su candidate pairs)
```text
TP=4556  FP=381  FN=273  TN=14106

```
