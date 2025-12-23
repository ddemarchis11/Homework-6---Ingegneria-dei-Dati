# Overlap Report (Real Matches): mediated

## Definizione di Match
Un campo è considerato in **MATCH** per un VIN se:
1. I `NaN` vengono esclusi.
2. Rimangono **almeno 2 record** valorizzati.
3. Tutti i valori rimasti sono **identici**.

> Esempio: `['A', 'A', NaN]` -> **MATCH** (2 valori identici).
> Esempio: `['A', NaN, NaN]` -> **NO MATCH** (Non c'è sovrapposizione, solo un dato singolo).

## Dimensioni

- **VIN duplicati analizzati**: 6,403
- **Campi totali analizzati**: 15

## Distribuzione Match (Frequenza Assoluta)
Quanti VIN hanno un match confermato su esattamente X campi?

| Livello | Numero VIN |
| :---: | ---: |
| 1 | 1 |
| 2 | 21 |
| 3 | 48 |
| 4 | 122 |
| 5 | 207 |
| 6 | 468 |
| 7 | 791 |
| 8 | 1,055 |
| 9 | 865 |
| 10 | 786 |
| 11 | 634 |
| 12 | 582 |
| 13 | 686 |
| 14 | 133 |
| 15 | 4 |

## Distribuzione Match (Percentuale)
Su quale percentuale dei **campi comparabili** (>=2 valori non-NaN per VIN) i VIN trovano un accordo (match)?

| % Campi in Match | Numero VIN |
| :---: | ---: |
| 0-10 | 1 |
| 10-20 | 14 |
| 20-30 | 56 |
| 30-40 | 210 |
| 40-50 | 742 |
| 50-60 | 1,284 |
| 60-70 | 1,457 |
| 70-80 | 1,355 |
| 80-90 | 148 |
| 90-100 | 1,136 |

