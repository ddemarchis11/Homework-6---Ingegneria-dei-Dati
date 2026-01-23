# 🚗 Car Data Integration & Record Linkage

Questo repository contiene il codice sorgente per un progetto di **Data Integration** su annunci automobilistici provenienti da due diverse sorgenti: **Craigslist** e **US Used Cars**.

Il progetto copre l’intero ciclo: **profiling**, definizione dello **schema mediato**, costruzione di una **Ground Truth affidabile**, e valutazione comparativa di strategie di **Record Linkage / Entity Resolution** (rule-based, ML, deep learning), includendo risultati quantitativi e trade-off prestazioni/costi.

Le tecniche esplorate:
- Rule-based (Record Linkage Toolkit)
- Machine Learning (Dedupe)
- Deep Learning (Ditto, DistilBERT)

---

## 📋 Indice

- [🎯 Obiettivo del progetto](#-obiettivo-del-progetto)
- [💾 Dataset](#-dataset)
- [⚙️ Installazione e requisiti](#️-installazione-e-requisiti)
- [🛠 Pipeline di lavoro](#-pipeline-di-lavoro)
- [🔗 Strategia di Record Linkage](#-strategia-di-record-linkage)
- [🧱 Blocking](#-blocking)
- [📊 Risultati e valutazione](#-risultati-e-valutazione)
- [⏱️ Costi computazionali](#️-costi-computazionali)
- [👤 Autori](#-autori)

---

## 🎯 Obiettivo del progetto

Creare una **vista unificata** dei veicoli integrando due dataset eterogenei e risolvendo il problema di **Entity Resolution** (identificare la stessa auto tra le sorgenti) **senza** usare il VIN in training/test (anti data-leakage).

---

## 💾 Dataset

Dati grezzi da Kaggle:

- **Sorgente A:** *Craigslist Cars+Trucks Data*
- **Sorgente B:** *US Used Cars Dataset*

> Nota: US Used Cars risulta sensibilmente più “pulita” (es. VIN quasi sempre presente e poco rumoroso), mentre Craigslist tende ad avere campi più “liberi” e meno atomici.

---

## ⚙️ Installazione e requisiti

### Prerequisiti
- Python **3.8+**
- Supporto **GPU** (opzionale ma raccomandato per Ditto)

### Setup

```bash
git clone https://github.com/tuo-username/car-data-integration.git
cd car-data-integration
pip install -r requirements.txt
```

### Setup Ditto (Deep Entity Matching)
Il progetto usa una versione specifica di Ditto (pipeline FAIR-DA4ER):
```bash
https://github.com/MarcoNapoleone/FAIR-DA4ER
```

---

## 🛠 Pipeline di lavoro

### 1) Data Profiling
- Nulls per attributo, cardinalità, coerenza e qualità dei campi.

### 2) Schema Definition + Alignment
- Schema mediato e normalizzazioni per rendere confrontabili le sorgenti.

### 3) Ground Truth (GT) da VIN + anti-leakage
- Il VIN è un segnale forte ma **non va “fidato spudoratamente”**: vengono applicate euristiche di normalizzazione/validazione e isolamento dei casi dubbi per evitare contaminazione della GT.
- Validazione a campione con **Label Studio** sui casi “medium/hard”: rumore stimato basso (≈3% non-match nei medium), utile anche come leggera regolarizzazione.
- Split con attenzione al **data leakage**: evitare che lo stesso veicolo/record finisca in split diversi (split “per entità/VIN group”, non per coppia).
- Costruzione di negative pairs **controllate e non banali** (incluse hard negatives).
- Scelta pratica: **droppare `description`** perché pesa molto su Dedupe/Ditto e non porta benefici misurabili sul task in questo caso.

---

## 🔗 Strategia di Record Linkage

Confrontiamo tre approcci (su due dataset generati dalle strategie di blocking):

- **Rule-based:** Record Linkage Toolkit (regole + threshold tuning).
- **ML:** Dedupe (modello lineare vs **HistGradientBoosting** + threshold tuning).
- **DL:** Ditto DistilBERT (serializzazione COL/VAL + threshold tuning su validation).

---

## 🧱 Blocking

Nel progetto sono state usate due granularità di blocking (più una variante discussa ma scartata):

- **S2 (Broad):** `brand + year` → blocchi più ampi, **recall ceiling più alta**, più coppie da confrontare.
- **S1 (Strict):** `brand + fuel + transmission + year` → blocchi più piccoli, meno coppie, recall leggermente inferiore.
- **Union block (discussa):** unione di più chiavi per aumentare copertura; raggiunge recall ceiling >99% ma aumenta drasticamente le coppie (ordine di grandezza ≈15x; ~10.5M coppie nel train), quindi non portata in training.

> Nota concettuale: la **recall massima** raggiungibile dalla pipeline è vincolata dal blocking (bottleneck):  
> `Recall_totale = Recall_blocking × Recall_classificatore`

### Qualità del blocking (metriche su Train/Val/Test)

**Test split**:
- **S1 (brand+fuel+trans+year):** Precision **0.9218**, Recall **0.9179**, F1 **0.9199**
- **S2 (brand+year):** Precision **0.8936**, Recall **0.9810**, F1 **0.9353**
- **Union block:** Precision **0.7310**, Recall **0.9922**, F1 **0.8418**

---

## 📊 Risultati e valutazione

### Performance finali (Test set) — migliore configurazione per metodo
- **Dedupe (best):** F1 **0.9975** (Nonlinear / HistGradientBoosting, S1)
- **Ditto:** F1 **0.9910** (S1) e **0.9882** (S2)
- **Record Linkage (rule-based):** F1 **0.8783** (S2)

### Tabella risultati (Test)
```text
Pipeline (Test)                      Precision   Recall     F1-score    Training time            Inference
Record Linkage (S1: brand+fuel+...)  0.8941     0.9570      0.9245      ~dipende                 ~trascurabile
Record Linkage (S2: brand+year)      0.9226     0.9435      0.9330      ~dipende                 ~trascurabile

Dedupe - Linear (S1)                 0.9568      0.9947     0.9754      ~lineare (ordine)       ~83.3k coppie/s
Dedupe - Nonlinear (S1)              0.9973      0.9977     0.9975      ~nonlineare (ordine)    ~62.6k coppie/s
Dedupe - Linear (S2)                 0.9766      0.9811     0.9788      ~trascurabile (ordine)  ~87.1k coppie/s
Dedupe - Nonlinear (S2)              0.9966      0.9974     0.9970      ~trascurabile (ordine)  ~72.2k coppie/s

Ditto (S1, DistilBERT)               0.9934      0.9886     0.9910      ~16 min (RTX A4500)     ~38 es./s
Ditto (S2, DistilBERT)               0.9878      0.9886     0.9882      ~17 min (RTX A4500)     ~37 es./s
```

---

## ⏱️ Costi computazionali

- **Blocking + preprocessing**: tempi trascurabili, in realtà dipende dal Threshold tuning; tipicamente ce ne sono molte ed approcci come Grid Search sono onerosi
- **Ditto** richiede GPU e training dell’ordine di **~16–17 minuti** (RTX A4500), ma ha inferenza molto più lenta (decine di esempi/s).
- **Dedupe** domina in pratica su dati (semi-)strutturati: prestazioni quasi perfette con costi computazionali molto più bassi.

---

## ✅ Considerazioni chiave (takeaways)

1) **Migliore strategia globale: Dedupe (Gradient Boosting)**  
   Miglior bilanciamento tra performance e complessità: su dati automobilistici parzialmente strutturati cattura bene dipendenze non lineari senza “overkill” da Transformer.

2) **Più robusta “in generale”: Ditto**  
   In questo dataset non supera Dedupe, ma è interessante quando i dati sono molto più rumorosi/non strutturati o con sorgenti davvero diverse (serve comprensione semantica).

3) **Peggiore: regole manuali (Record Linkage Toolkit)**  
   Richiedono grande conoscenza di dominio e generalizzano peggio rispetto a ML/DL, come accennato prima il tradeoff sul costo computazionale non è nemmeno così a favore.

---

## 👤 Autori
- Domenico De Marchis
- Francesco Fontanesi
