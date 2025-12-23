# Dataset Split Statistics

## General Overview
| Split | Total Pairs | Positive (1) | Negative (0) | Pos % | Neg % |
| :--- | ---: | ---: | ---: | ---: | ---: |
| TRAIN | 51,384 | 25,692 | 25,692 | 50.00% | 50.00% |
| VAL | 5,664 | 2,832 | 2,832 | 50.00% | 50.00% |
| TEST | 7,702 | 3,851 | 3,851 | 50.00% | 50.00% |

## Stratum Distribution
| Split | easy | negative_mining | positives_only | very_easy |
| :--- | ---: | ---: | ---: | ---: |
| TRAIN | 3,928 | 25,692 | 17,915 | 3,849 |
| VAL | 400 | 2,832 | 1,978 | 454 |
| TEST | 454 | 3,851 | 2,913 | 484 |

> **Note:** 'negative_mining' indicates sophisticated hard-negatives generated during splitting.