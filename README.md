# Analisi Predittiva del Turnover Dipendenti

## Autori
- **Gabriele Anteghini** (Matricola: 859769)
- **Federico Salvo** (Matricola: 851620)

---

## Descrizione Progetto

Questo progetto implementa un'analisi completa di **data science e machine learning** per predire il turnover (abbandono) dei dipendenti in un'azienda. L'obiettivo principale è identificare i fattori che influenzano la decisione di un dipendente di lasciare l'azienda e costruire modelli predittivi accurati.

### Fonte dei Dati
Il dataset è fornito da **Kaggle**: [Employee Future Prediction](https://www.kaggle.com/datasets/tejashvi14/employee-future-prediction)

---

## Contenuto del Repository

### File Principali
- **`ProgArch.ipynb`** - Notebook Jupyter con l'analisi completa del progetto
- **`Employee.csv`** - Dataset con 4.655 record di dipendenti
- **`README.md`** - Questo file di documentazione

---

## Dataset

### Descrizione dei Dati
Il dataset contiene informazioni su **4.655 dipendenti** con le seguenti caratteristiche:

| Colonna | Tipo | Descrizione |
|---------|------|-------------|
| **Education** | Categorico | Livello di istruzione (Bachelors, Masters, PhD) |
| **JoiningYear** | Numerico | Anno di assunzione (2012-2018) |
| **City** | Categorico | Città sede di lavoro (Bangalore, Pune, New Delhi) |
| **PaymentTier** | Ordinale | Livello di stipendio (1, 2, 3) |
| **Age** | Numerico | Età del dipendente |
| **Gender** | Categorico | Genere (Male, Female) |
| **EverBenched** | Categorico | Se il dipendente è stato in bench (Yes/No) |
| **ExperienceInCurrentDomain** | Numerico | Anni di esperienza nel dominio attuale |
| **LeaveOrNot** | Categorico | **Target**: Se il dipendente ha abbandonato (0=Rimane, 1=Parte) |

### Caratteristiche del Dataset
- **Numero totale di record**: 4.655
- **Numero di colonne**: 9
- **Dati mancanti**: Nessuno (dataset completo)
- **Classe target**: LeaveOrNot (binaria)

---

## Metodologia e Fasi del Progetto

### 1. **Esplorazione dei Dati (EDA)**
   - Caricamento e analisi preliminare del dataset
   - Verifica della completezza dei dati
   - Analisi della distribuzione delle variabili
   - Identificazione di valori outlier
   - Correlazioni tra features

### 2. **Preprocessing e Data Cleaning**
   - Gestione dei valori mancanti (se presenti)
   - Encoding delle variabili categoriche:
     - OneHotEncoding per variabili nominali
     - LabelEncoding per variabili ordinali
   - Normalizzazione/Standardizzazione dei dati numerici
   - Gestione dello sbilanciamento di classe

### 3. **Feature Engineering**
   - Creazione di nuove features da quelle esistenti
   - Analisi dell'importanza delle variabili
   - Selezione delle features rilevanti

### 4. **Gestione dello Sbilanciamento di Classe**
   Il progetto utilizza tecniche avanzate per affrontare lo sbilanciamento:
   - **RandomOverSampler**: Oversampling casuale della classe minoritaria
   - **SMOTE** (Synthetic Minority Over-sampling Technique): Generazione sintetica di campioni

### 5. **Modelli Predittivi Implementati**

#### a) **Albero di Decisione (Decision Tree)**
   - **Descrizione**: Modello interpretabile che crea regole di decisione gerarchiche
   - **Vantaggi**: Alta interpretabilità, non richiede normalizzazione
   - **Utilizzo**: Baseline e modello interpretabile

#### b) **Support Vector Machine (SVM)**
   - **Descrizione**: Modello robusto basato su margini massimi
   - **Vantaggi**: Buone performance, efficace con dati ad alta dimensionalità
   - **Utilizzo**: Modello potente per classificazione

#### c) **Regressione Logistica (Logistic Regression)**
   - **Descrizione**: Modello lineare probabilistico
   - **Vantaggi**: Interpretabile, veloce, fornisce probabilità
   - **Utilizzo**: Baseline probabilistico

### 6. **Validazione e Tuning dei Modelli**
   - **Train-Test Split**: Divisione 80-20 del dataset
   - **GridSearchCV**: Ricerca esaustiva dei parametri ottimali
   - **Cross-Validation**: Validazione incrociata per stimare performance generali

### 7. **Metriche di Valutazione**
   - **Accuracy**: Percentuale di predizioni corrette
   - **Precision**: Percentuale di dipendenti predetti come "in partenza" che effettivamente lasciano
   - **Recall**: Percentuale di dipendenti che lasciano effettivamente identificati
   - **F1-Score**: Media armonica di Precision e Recall
   - **Confusion Matrix**: Matrice di confusione per analisi dettagliata
   - **ROC Curve e AUC**: Curva caratteristica operativa del ricevitore

### 8. **Visualizzazioni**
   - Grafici di distribuzione delle variabili
   - Heatmap di correlazione
   - Confusion Matrix visualizzata
   - ROC Curves confrontate tra modelli
   - Feature Importance plots
   - Grafici interattivi con Plotly

---

## Analisi Principale

### Domande di Ricerca
1. **Quali fattori maggiormente influenzano l'abbandono dei dipendenti?**
2. **Quali città hanno i tassi di turnover più alti?**
3. **Come il livello di istruzione influenza la permanenza?**
4. **Qual è l'impatto del benching sulla decisione di abbandonare?**
5. **Come varia il turnover per fascia di età?**

### Insight Chiave (da scoprire nell'analisi)
- Distribuzione del target (LeaveOrNot)
- Relazioni tra features e target
- Feature più discriminanti
- Pattern nascosti nei dati

---

## Tecnologie Utilizzate

### Linguaggio e Framework
- **Python 3.x** - Linguaggio di programmazione
- **Jupyter Notebook** - Ambiente di sviluppo interattivo

### Librerie di Data Science
| Libreria | Utilizzo |
|----------|----------|
| **pandas** | Manipolazione e analisi dati |
| **NumPy** | Operazioni numeriche e array |
| **Scikit-learn** | Machine learning e preprocessing |
| **Imbalanced-learn** | Gestione sbilanciamento di classe |
| **Matplotlib** | Visualizzazione statica |
| **Seaborn** | Visualizzazione statistica |
| **Plotly** | Visualizzazione interattiva |
| **Graphviz** | Visualizzazione alberi di decisione |

---

## Risultati e Performance

### Modello Migliore
Il progetto identifica il modello con migliore performance in base alle metriche di valutazione scelte.

### Confronto Modelli
Viene eseguito un confronto completo tra:
- Decision Tree
- SVM
- Logistic Regression

Con visualizzazione di:
- Accuracy comparison
- Precision-Recall trade-offs
- ROC curves sovrapposte

---

## Istruzioni per l'Esecuzione

### Prerequisiti
```bash
# Installare Python 3.7+
# Installare le dipendenze:
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn plotly jupyter
```

### Esecuzione del Notebook
1. Aprire il terminale nella directory del progetto
2. Avviare Jupyter:
   ```bash
   jupyter notebook
   ```
3. Aprire `ProgArch.ipynb`
4. Eseguire tutte le celle in ordine (Shift + Enter)

### Note Importanti
- Verificare che il file `Employee.csv` sia nella stessa directory del notebook
- Alcuni percorsi hardcoded nel codice potrebbero necessitare di essere aggiornati
- Le visualizzazioni Plotly sono interattive e best visualizzate in un browser moderno

---

## Struttura del Notebook

### Sezioni Principali
1. **Importazioni e Setup** - Caricamento di tutte le librerie necessarie
2. **Data Loading** - Lettura del dataset
3. **Exploratory Data Analysis (EDA)** - Analisi preliminare approfondita
4. **Data Preprocessing** - Pulizia e trasformazione dati
5. **Model Building** - Addestramento di Decision Tree, SVM, Logistic Regression
6. **Model Evaluation** - Valutazione e confronto prestazioni
7. **Predictions** - Generazione di predizioni sul test set
8. **Advanced Analysis** - Analisi approfondita dei risultati
9. **Conclusions** - Conclusioni e raccomandazioni

---

## Interpretazione dei Risultati

### Confusion Matrix
```
                Predetto
                Rimane  Parte
Effettivo Rimane    TN     FP
          Parte     FN     TP
```

### Metriche Spiegate
- **True Negatives (TN)**: Dipendenti predetti e effettivamente rimasti
- **False Positives (FP)**: Dipendenti predetti in partenza ma rimasti (errore)
- **False Negatives (FN)**: Dipendenti predetti di rimanere ma partiti (errore)
- **True Positives (TP)**: Dipendenti predetti e effettivamente partiti

---

## Limitazioni e Considerazioni

1. **Sbilanciamento di Classe**: La variabile target potrebbe essere sbilanciata
2. **Dati Storici**: Il dataset contiene dati storici che potrebbero non riflettere tendenze attuali
3. **Feature Limitato**: Solo 8 features disponibili (oltre al target)
4. **Causalità vs Correlazione**: I modelli identificano correlazioni, non causa-effetto

---

## Possibili Miglioramenti Futuri

1. **Ensemble Methods**: Implementare Random Forest, Gradient Boosting
2. **Deep Learning**: Utilizzare reti neurali per pattern complessi
3. **Feature Engineering Avanzato**: Creare interazioni tra features
4. **Temporal Analysis**: Analizzare trend nel tempo
5. **API REST**: Deployare il modello come servizio web
6. **Cost-Sensitive Learning**: Pesare gli errori diversamente

---

## Note sulla Consegna

Questa è la consegna ufficiale del progetto per il corso di **Programmazione ad Architetture**.

**Data Consegna**: Febbraio 2026

---

## Licenza

Questo progetto utilizza il dataset di Kaggle sotto le condizioni specificate dal proprietario del dataset.
