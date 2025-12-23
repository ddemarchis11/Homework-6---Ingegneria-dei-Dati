# Stratification Stats (No Negatives Phase)

- Input: `mediated/mediated_dataset.csv`
- Records totali: 131,297
- Records con VIN duplicato (>=2): 20,152
- VIN duplicati: 6,403
- Thresholds: Medium>=0.5, Easy>=0.8, V.Easy>=0.9

## VIN per strato (prima del sampling)
| strato | VIN |
| :--- | ---: |
| hard | 218 |
| medium | 3,425 |
| easy | 1,489 |
| very_easy | 1,271 |

## Sampling bilanciato
- hard + medium tenuti tutti: **3,643 VIN**
- easy + very_easy campionati: **2,760 VIN**

## Distribuzione Match Score
| Match Pct | VIN Count |
| :---: | ---: |
| 0-10% | 0 |
| 10-20% | 2 |
| 20-30% | 12 |
| 30-40% | 68 |
| 40-50% | 136 |
| 50-60% | 527 |
| 60-70% | 1,431 |
| 70-80% | 1,467 |
| 80-90% | 1,489 |
| 90-100% | 1,271 |

## Coppie Positive Generate (Negativi delegati alla fase successiva)
| strato | pos | neg (placeholder) |
| :--- | ---: | ---: |
| easy | 4,782 | 0 |
| very_easy | 4,787 | 0 |

## Output salvati
- `pairs_easy.json` (Solo positivi)
- `pairs_very_easy.json` (Solo positivi)
- `hard_medium_todo.json`
- `vin_metrics.json`
- `stats.md`
