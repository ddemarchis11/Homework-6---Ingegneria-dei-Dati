# Blocking evaluation (GT-based)

- `blocked_sets/` scanned under: `/Users/domenicodemarchis/Desktop/Homework_6_De_Marchis_Fontanesi/ground_truth/blocked_sets`
- Ground truth directory: `/Users/domenicodemarchis/Desktop/Homework_6_De_Marchis_Fontanesi/ground_truth/final_splits`

Legenda metriche:
- **Precision**: TP / (TP + FP) calcolata *solo* sulle candidate pairs presenti nella GT (labeled subset).
- **Recall** (pair completeness): TP / (tutte le coppie positive nella GT dello split).
- Le candidate pairs non presenti nella GT sono marcate come **unknown** e non entrano in precision.

## Strategy: `brand_fuel_transmission_year`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 912,246 | 25,431 | 886,815 | 25,692 | 22,873 | 2,558 | 0.8994 | 0.8903 | 0.8948 |
| val | 14,683 | 2,842 | 11,841 | 2,832 | 2,604 | 238 | 0.9163 | 0.9195 | 0.9179 |
| test | 18,141 | 3,835 | 14,306 | 3,851 | 3,535 | 300 | 0.9218 | 0.9179 | 0.9199 |

## Strategy: `brand_year`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 1,678,541 | 28,144 | 1,650,397 | 25,692 | 24,747 | 3,397 | 0.8793 | 0.9632 | 0.9193 |
| val | 24,453 | 3,122 | 21,331 | 2,832 | 2,787 | 335 | 0.8927 | 0.9841 | 0.9362 |
| test | 26,898 | 4,228 | 22,670 | 3,851 | 3,778 | 450 | 0.8936 | 0.9810 | 0.9353 |

## Strategy: `union_block`

| split | candidate pairs | labeled in GT | unknown | GT positives | TP | FP | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 14,982,761 | 34,949 | 14,947,812 | 25,692 | 25,383 | 9,566 | 0.7263 | 0.9880 | 0.8372 |
| val | 216,828 | 3,839 | 212,989 | 2,832 | 2,826 | 1,013 | 0.7361 | 0.9979 | 0.8472 |
| test | 247,625 | 5,227 | 242,398 | 3,851 | 3,821 | 1,406 | 0.7310 | 0.9922 | 0.8418 |

