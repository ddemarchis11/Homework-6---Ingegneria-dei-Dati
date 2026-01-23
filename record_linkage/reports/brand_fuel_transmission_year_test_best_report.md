# Record Linkage Report — brand_fuel_transmission_year (TEST)

- Generated: **2026-01-22 19:33:22**
- Params file: `reports/brand_fuel_transmission_year_best_params.json`
- Output File: `reports/brand_fuel_transmission_year_test_best_report.md`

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

## Risultati

- Records Left/Right: **1602 / 1602**
- Candidate Pairs: **18141**
- Ground Truth (Matches): **4586**
- Predicted Matches: **4909**

| Metric | Value |
|---|---:|
| Precision | 0.8941 |
| Recall | 0.9570 |
| F1 Score | 0.9245 |

### Confusion Counts (su candidate pairs)
```text
TP=4389  FP=520  FN=197  TN=13035

```
