# Blocking evaluation (GT-based)

- `blocked_sets/` scanned under: `/Users/domenicodemarchis/Desktop/Homework_6_backup/ground_truth/blocked_sets`
- Ground truth directory: `/Users/domenicodemarchis/Desktop/Homework_6_backup/ground_truth/final_splits/raw_sets`

Legenda metriche:
- **Precision**: TP / (TP + FP) calcolata *solo* sulle candidate pairs presenti nella GT (labeled subset).
- **Recall** (pair completeness): TP / (tutte le coppie positive nella GT dello split).
- Le candidate pairs non presenti nella GT sono marcate come **unknown** e non entrano in precision.

## Strategy: `brand_fuel_transmission_year`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 501,005 | 24,845 | 476,160 | 25,692 | 22,785 | 2,060 | 0.9171 | 0.8869 | 0.9017 |
| val | 9,151 | 2,781 | 6,370 | 2,832 | 2,593 | 188 | 0.9324 | 0.9156 | 0.9239 |
| test | 12,085 | 3,794 | 8,291 | 3,851 | 3,526 | 268 | 0.9294 | 0.9156 | 0.9224 |

## Strategy: `brand_year`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 905,861 | 27,434 | 878,427 | 25,692 | 24,633 | 2,801 | 0.8979 | 0.9588 | 0.9273 |
| val | 14,600 | 3,051 | 11,549 | 2,832 | 2,765 | 286 | 0.9063 | 0.9763 | 0.9400 |
| test | 16,535 | 4,147 | 12,388 | 3,851 | 3,768 | 379 | 0.9086 | 0.9784 | 0.9422 |

## Strategy: `union_block`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 10,537,545 | 33,893 | 10,503,652 | 25,692 | 25,367 | 8,526 | 0.7484 | 0.9874 | 0.8515 |
| val | 153,926 | 3,749 | 150,177 | 2,832 | 2,826 | 923 | 0.7538 | 0.9979 | 0.8588 |
| test | 175,036 | 5,102 | 169,934 | 3,851 | 3,820 | 1,282 | 0.7487 | 0.9920 | 0.8533 |

