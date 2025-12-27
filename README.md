# 🚗 Car Data Integration & Record Linkage

Questo repository contiene il codice sorgente per un progetto di **Data Integration** su annunci automobilistici provenienti da due diverse sorgenti: **Craigslist** e **US Used Cars**.

Il codice copre l'intero ciclo di vita del progetto: dal **profiling** iniziale e definizione dello **schema mediato**, fino all’implementazione e valutazione comparativa di diverse strategie di **Record Linkage / Entity Resolution**, insieme a tutti i risultati quantitativi su cui ci siamo basati per prendere le decisioni progettuali.

Le tecniche che abbiamo esplorato appartengono alle famiglie:
- Rule-based
- Machine Learing
- Deep Learning

---

## 📋 Indice

- [🎯 Obiettivo del progetto](#-obiettivo-del-progetto)
- [💾 Dataset](#-dataset)
- [⚙️ Installazione e requisiti](#️-installazione-e-requisiti)
- [🛠 Pipeline di lavoro](#-pipeline-di-lavoro)
- [🔗 Strategia di Record Linkage](#-strategia-di-record-linkage)
- [📊 Risultati e valutazione](#-risultati-e-valutazione)
- [📂 Struttura della repository](#-struttura-della-repository)
- [👤 Autori](#-autori)

---

## 🎯 Obiettivo del progetto

L’obiettivo principale è creare una **vista unificata** dei veicoli disponibili sul mercato integrando due dataset eterogenei.

Il cuore del progetto è la fase di **Entity Resolution (Record Linkage)**, in cui si identificano le stesse entità (automobili) tra le due sorgenti **senza** usare l’identificatore univoco (**VIN**) in training/test, simulando uno scenario realistico con dati “sporchi”.

---

## 💾 Dataset

I dati grezzi sono stati ottenuti da Kaggle:

- **Sorgente A:** *Craigslist Cars+Trucks Data*
- **Sorgente B:** *US Used Cars Dataset*

> **Nota:** i file CSV originali non sono inclusi nella repo per motivi di spazio.  
> Scaricarli e posizionarli in: `data/raw/`

---

## ⚙️ Installazione e requisiti

### Prerequisiti
- Python **3.8+**
- Supporto **GPU** (opzionale ma raccomandato per Ditto)

### Setup

Clona la repository:
```bash
git clone https://github.com/tuo-username/car-data-integration.git
cd car-data-integration
```

Installa le dipendenze:

```bash
pip install -r requirements.txt
```
#### Setup Ditto (Deep Entity Matching)
Il progetto utilizza una versione specifica di Ditto
Segui le istruzioni qui:
``` bash
https://github.com/MarcoNapoleone/FAIR-DA4ER
```
## 🛠 Pipeline di lavoro

Il progetto è strutturato in 4 fasi sequenziali:

### Data Profiling

- Analisi esplorativa per comprendere la qualità dei dati

- Percentuale di valori nulli per attributo

- Cardinalità (valori unici) per individuare attributi utili o chiavi candidate

### Schema Definition

Definizione di uno schema mediato globale che possa accomodare entrambe le sorgenti
(es. mappatura manufacturer -> make, standardizzazione price, ecc.).

### Schema Alignment

Trasformazione e pulizia dei dataset originali per conformarli allo schema mediato.

### Record Linkage (Core)

Implementazione e confronto delle strategie di matching (vedi sezione successiva).

## 🔗 Strategia di Record Linkage

Questa è la fase più complessa del progetto.

### Generazione Ground Truth (GT)

- Creazione di una Ground Truth usando l’attributo VIN (Vehicle Identification Number):

- Cleaning: pulizia preliminare del VIN (rimozione rumore/formati errati)

- Pairing: generazione coppie positive (stesso VIN) e negative

- Verifica: validazione a campione (o tramite Label Studio) per garantire qualità

### Mascheramento (anti data leakage)

Per training e test, l’attributo VIN viene rimosso dai dataset e dalla GT.
I modelli devono basarsi su attributi “deboli” (modello, anno, colore, città, ecc.).

### Split dataset

La Ground Truth è divisa in:

- Train (addestramento Dedupe e Ditto)

- Validation (tuning)

- Test (valutazione finale)

### Blocking

Sono definite due strategie di blocking per ridurre lo spazio di ricerca:

- B1: (es. blocco su Manufacturer + prime 3 cifre del prezzo)

- B2: (es. blocco su State + Year)

Suggerimento: quando puoi, descrivi qui le regole reali usate (campi, normalizzazioni, etc.)
perché è una parte “chiave” della pipeline.

### Modelli implementati

Confrontiamo tre approcci diversi su entrambe le strategie di blocking (6 pipeline totali):

#### Rule-based
Libreria: Record Linkage Toolkit
Regole deterministiche basate su similarità di stringhe (Jaro-Winkler, Levenshtein, …)

#### Active Learning / ML
Libreria: Dedupe (regressione logistica + active learning)

#### Deep Learning
Modello: Ditto (Deep Entity Matching, es. RoBERTa/BERT) tramite FAIR-DA4ER

## 📊 Risultati e valutazione

Le performance sono valutate sul set di Test in termini di:

- Precision, Recall, F1

- Tempo di training

- Tempo di inferenza

Compila la tabella quando hai i risultati finali.

```bash
Pipeline	Precision	Recall	F1-score	Training time	Inference time
B1 - RecordLinkage	—	—	N/A	—	—
B2 - RecordLinkage	—	—	N/A	—	—
B1 - Dedupe	—	—	—	—	—
B2 - Dedupe	—	—	—	—	—
B1 - Ditto	—	—	—	—	—
B2 - Ditto	—	—	—	—	—
```

Per dettagli e grafici: consulta la relazione

# 📂 Struttura della repository
```bash
.
├── data/
│   ├── raw/                 # Dataset originali (non in git)
│   ├── processed/           # Dataset allineati allo schema mediato
│   └── gold_standard/       # Train/Val/Test split (senza VIN)
├── notebooks/
│   ├── 1_data_profiling.ipynb
│   ├── 2_schema_alignment.ipynb
│   ├── 3_ground_truth_generation.ipynb
│   ├── 4_model_training_dedupe.ipynb
│   ├── 5_model_training_ditto.ipynb
│   └── 6_evaluation.ipynb
├── src/
│   ├── blocking.py          # Funzioni di blocking B1 e B2
│   ├── preprocessing.py     # Funzioni di pulizia dati
│   └── utils.py
├── requirements.txt
└── README.md
```