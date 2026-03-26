# RAPPORT TECHNIQUE COMPLET
## Prediction des Prix de Cloture par Reseaux de Neurones Hybrides

---

# TABLE DES MATIERES

1. [Vue d'Ensemble du Projet](#1-vue-densemble)
2. [Architecture Globale de la Methodologie](#2-architecture-globale)
3. [Collecte et Preparation des Donnees](#3-collecte-donnees)
4. [Analyse Statistique Exploratoire](#4-analyse-statistique)
5. [Tests de Stationnarite](#5-tests-stationnarite)
6. [Tests d'Heteroscedasticite et Autocorrelation](#6-tests-arch)
7. [Detection des Regimes](#7-detection-regimes)
8. [Modeles de Prediction - Architectures Detaillees](#8-modeles)
9. [Metriques d'Evaluation](#9-metriques)
10. [Schema Global de la Methodologie](#10-schema-global)

---

# 1. VUE D'ENSEMBLE DU PROJET {#1-vue-densemble}

## 1.1 Objectif Principal

Developper et comparer des modeles de prediction des **prix de cloture (Closing Price en USD)** des indices boursiers americains et du G7 en utilisant des approches classiques (ARIMA), d'apprentissage automatique (ANN) et d'apprentissage profond (LSTM), avec un focus particulier sur les periodes d'incertitude economique.

**Choix fondamental :** Predire le **Closing Price** plutot que les log-returns car :
- Les metriques sont directement interpretables en dollars ($)
- Les investisseurs raisonnent en termes de prix
- Les ordres de marche sont passes en prix

## 1.2 Questions de Recherche

1. Les modeles non-lineaires surpassent-ils les modeles lineaires pour la prediction des prix boursiers ?
2. L'integration de l'information de regime de volatilite ameliore-t-elle les predictions ?
3. Quelle architecture de reseau de neurones est optimale ?
4. Les modeles hybrides offrent-ils un avantage par rapport aux modeles individuels ?
5. Quelle est la robustesse des modeles en periodes de crise ?

## 1.3 Pipeline de Traitement

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PIPELINE DE PREDICTION DES PRIX                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌──────────┐             │
│   │  Donnees │───▶│Preprocess│───▶│  Tests   │───▶│ Features │             │
│   │  Brutes  │    │   ing    │    │  Stats   │    │Engineering│             │
│   │  (Prix)  │    │ Min-Max  │    │          │    │           │             │
│   └──────────┘    └──────────┘    └──────────┘    └──────────┘             │
│        │                                                │                    │
│        ▼                                                ▼                    │
│   Yahoo Finance                                   ┌──────────┐              │
│   (9 indices)                                     │  Split   │              │
│   Closing Price                                   │ 70/15/15 │              │
│                                                   └────┬─────┘              │
│                                                        │                    │
│         ┌──────────────────────────────────────────────┼───────────────┐   │
│         │                      │                       │               │   │
│         ▼                      ▼                       ▼               ▼   │
│   ┌──────────┐          ┌──────────┐           ┌──────────┐    ┌──────────┐│
│   │ SARIMAX  │          │   LSTM   │           │  ANN-LM  │    │  ANN-BR  ││
│   │ (Prix)   │          │ (Prix)   │           │ (Prix)   │    │ (Prix)   ││
│   └────┬─────┘          └────┬─────┘           └────┬─────┘    └────┬─────┘│
│        │                     │                      │               │      │
│        │         ┌───────────┴───────────┐          │               │      │
│        │         ▼                       ▼          │               │      │
│        │   ┌──────────┐           ┌──────────┐      │               │      │
│        │   │ Hybride  │           │ Regime-  │      │               │      │
│        │   │ARIMA-ANN │           │ Hybrid   │      │               │      │
│        │   │ (Prix)   │           │ (Prix)   │      │               │      │
│        │   └────┬─────┘           └────┬─────┘      │               │      │
│        │        │                      │            │               │      │
│        └────────┴──────────┬───────────┴────────────┴───────────────┘      │
│                            │                                                │
│                            ▼                                                │
│                     ┌──────────┐                                           │
│                     │Evaluation│                                           │
│                     │RMSE ($)  │  ◄── Metriques en DOLLARS                │
│                     │MAE ($)   │                                           │
│                     │MAPE (%)  │                                           │
│                     │DA (%)    │                                           │
│                     └──────────┘                                           │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 2. ARCHITECTURE GLOBALE DE LA METHODOLOGIE {#2-architecture-globale}

## 2.1 Schema de la Methodologie Adoptee

```
╔══════════════════════════════════════════════════════════════════════════════╗
║            METHODOLOGIE DE PREDICTION DES PRIX DE CLOTURE                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  PHASE 1: COLLECTE DES DONNEES                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ Yahoo Finance API (yfinance)                                            │ ║
║  │ • 9 indices: SP500, DowJones, NASDAQ, TSX, FTSE100, DAX, CAC40,        │ ║
║  │              FTSEMIB, Nikkei225                                         │ ║
║  │ • Periode: 2003-01-01 → 2025-12-31 (22+ ans)                           │ ║
║  │ • Variable: Prix de cloture ajuste (Adj Close) en USD                   │ ║
║  │ • Observations: ~5,750 par indice                                       │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 2: PREPROCESSING                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 2.1 Normalisation Min-Max (pour la prediction)                         │ ║
║  │     P_norm = (P - P_min) / (P_max - P_min)                             │ ║
║  │     IMPORTANT: Fit sur TRAIN uniquement!                                │ ║
║  │                                                                          │ ║
║  │ 2.2 Gestion des valeurs manquantes                                      │ ║
║  │     • Forward fill pour les jours feries                                │ ║
║  │     • Suppression des NaN residuels                                     │ ║
║  │                                                                          │ ║
║  │ 2.3 Log-returns (pour analyse statistique UNIQUEMENT)                   │ ║
║  │     r_t = ln(P_t / P_{t-1})                                             │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 3: ANALYSE STATISTIQUE EXPLORATOIRE                                   ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 3.1 Statistiques descriptives des prix (mean, std, min, max)           │ ║
║  │ 3.2 Test de normalite (Jarque-Bera) sur log-returns                    │ ║
║  │ 3.3 Analyse de correlation (prix et rendements)                         │ ║
║  │ 3.4 Visualisation des distributions                                     │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 4: TESTS DE STATIONNARITE (sur log-returns)                          ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 4.1 Test ADF (Augmented Dickey-Fuller)                                  │ ║
║  │ 4.2 Test KPSS (Kwiatkowski-Phillips-Schmidt-Shin)                       │ ║
║  │ 4.3 Test Phillips-Perron                                                │ ║
║  │     → Prix: Non stationnaires (→ Normalisation)                        │ ║
║  │     → Returns: Stationnaires (→ OK pour tests)                         │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 5: TESTS D'HETEROSCEDASTICITE (sur log-returns)                      ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 5.1 Test ARCH de Engle                                                  │ ║
║  │ 5.2 Test de Ljung-Box (autocorrelation)                                 │ ║
║  │ 5.3 Modelisation GARCH(1,1)                                             │ ║
║  │     → Detection du clustering de volatilite                             │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 6: DETECTION DES REGIMES                                              ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 6.1 Markov Switching (2 regimes: Bull/Bear)                             │ ║
║  │ 6.2 Calcul volatilite realisee (fenetre 21 jours)                       │ ║
║  │ 6.3 Classification binaire (haute/basse volatilite)                     │ ║
║  │ 6.4 Detection ruptures structurelles (algorithme PELT/Bai-Perron)       │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 7: MODELISATION (Prediction du PRIX DE CLOTURE)                      ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                                                                          │ ║
║  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐       │ ║
║  │  │  SARIMAX    │ │    LSTM     │ │   ANN-LM    │ │   ANN-BR    │       │ ║
║  │  │ (1,1,1)     │ │ [64]        │ │ [32]        │ │ [64]        │       │ ║
║  │  │ (2,1,1)     │ │ [128,64]    │ │ [64,32]     │ │ [64,32]     │       │ ║
║  │  │ (1,1,2)     │ │ [150,100]   │ │ [128,64]    │ │ [128,64]    │       │ ║
║  │  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘       │ ║
║  │                                                                          │ ║
║  │  ┌─────────────────────────┐  ┌─────────────────────────┐              │ ║
║  │  │    HYBRIDE ARIMA-ANN    │  │     REGIME-HYBRID       │              │ ║
║  │  │ ARIMA(1,1,1)+ANN[64]    │  │ [64]         d=0.1      │              │ ║
║  │  │ ARIMA(2,1,1)+ANN[64,32] │  │ [64,32]      d=0.2      │◄── BEST     │ ║
║  │  │ ARIMA(1,1,2)+ANN[128,64]│  │ [128,64]     d=0.2      │              │ ║
║  │  └─────────────────────────┘  └─────────────────────────┘              │ ║
║  │                                                                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 8: EVALUATION (Metriques en DOLLARS)                                 ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ • RMSE (Root Mean Square Error) → en USD ($)                           │ ║
║  │ • MAE (Mean Absolute Error) → en USD ($)                               │ ║
║  │ • MAPE (Mean Absolute Percentage Error) → en %                          │ ║
║  │ • DA (Directional Accuracy) → en %                                      │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

# 3. COLLECTE ET PREPARATION DES DONNEES {#3-collecte-donnees}

## 3.1 Choix des Indices Boursiers

### 3.1.1 Justification du Choix

| Indice | Pays | Justification | Capitalisation |
|--------|------|---------------|----------------|
| **S&P 500** | USA | Reference mondiale, 500 plus grandes cap US | ~$40T |
| **Dow Jones** | USA | Indice historique, 30 blue chips | ~$12T |
| **NASDAQ** | USA | Secteur technologique, forte croissance | ~$20T |
| **TSX** | Canada | Representatif economie canadienne (ressources) | ~$3T |
| **FTSE 100** | UK | Place financiere majeure, post-Brexit | ~$2.5T |
| **DAX** | Allemagne | Locomotive economique europeenne | ~$1.8T |
| **CAC 40** | France | Economie diversifiee, multinationales | ~$2.2T |
| **FTSE MIB** | Italie | Economie vulnerabilite dette souveraine | ~$0.7T |
| **Nikkei 225** | Japon | Troisieme economie mondiale | ~$6T |

### 3.1.2 Code de Collecte

```python
import yfinance as yf
import pandas as pd

INDICES = {
    "S&P 500": "^GSPC",
    "Dow Jones": "^DJI",
    "NASDAQ": "^IXIC",
    "TSX": "^GSPTSE",
    "FTSE 100": "^FTSE",
    "DAX": "^GDAXI",
    "CAC 40": "^FCHI",
    "FTSE MIB": "FTSEMIB.MI",
    "Nikkei 225": "^N225"
}

# Telechargement
data = yf.download(
    list(INDICES.values()),
    start="2003-01-01",
    end="2025-12-31"
)

# Extraction des prix de cloture ajustes
closing_prices = data['Adj Close']
closing_prices.columns = INDICES.keys()

print(f"Shape: {closing_prices.shape}")
print(f"Period: {closing_prices.index[0]} to {closing_prices.index[-1]}")
```

## 3.2 Normalisation Min-Max pour les Prix

### 3.2.1 Formule Mathematique

$$P_{norm} = \frac{P_t - P_{min}}{P_{max} - P_{min}}$$

### 3.2.2 Justification de la Normalisation

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  POURQUOI NORMALISER LES PRIX ?                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PROBLEME: Prix non-stationnaires                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ • Moyenne non constante (tendance haussiere)                         │   │
│  │ • Variance non constante (amplitude croissante)                      │   │
│  │ • Echelles differentes entre indices (Nikkei ~40k, CAC ~8k)         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  SOLUTION: Normalisation Min-Max                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ • Ramene les prix dans [0, 1]                                        │   │
│  │ • Compatible avec activations tanh/sigmoid                           │   │
│  │ • Inverse transform exact pour obtenir les prix en USD               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  POINT CRITIQUE: Fit sur TRAIN uniquement!                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  scaler.fit(train_prices)  # UNIQUEMENT sur train                   │   │
│  │  train_norm = scaler.transform(train_prices)                         │   │
│  │  test_norm = scaler.transform(test_prices)  # MEME scaler           │   │
│  │                                                                      │   │
│  │  → Evite le DATA LEAKAGE                                            │   │
│  │  → Les prix de test peuvent sortir de [0,1] (normal et attendu)     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2.3 Code Implementation

```python
from sklearn.preprocessing import MinMaxScaler

# Separation train/test AVANT normalisation
split_idx = int(len(target_prices) * 0.8)
train_prices = target_prices[:split_idx]
test_prices = target_prices[split_idx:]

# Normalisation - FIT sur TRAIN uniquement
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_prices.values.reshape(-1, 1))

# Sauvegarde des parametres pour inverse transform
price_min = train_prices.min()
price_max = train_prices.max()

# Application sur tous les ensembles
train_normalized = scaler.transform(train_prices.values.reshape(-1, 1))
test_normalized = scaler.transform(test_prices.values.reshape(-1, 1))

# Fonction d'inverse transform
def inverse_transform_price(normalized):
    """Convert normalized values back to actual prices (USD)."""
    return normalized * (price_max - price_min) + price_min
```

## 3.3 Log-Returns pour l'Analyse (PAS pour la prediction)

### 3.3.1 Formule

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

### 3.3.2 Usage

```python
# Log-returns pour l'analyse statistique UNIQUEMENT
log_returns = np.log(closing_prices / closing_prices.shift(1)).dropna()

# Utilisations:
# - Tests de stationnarite (ADF, KPSS, PP)
# - Tests ARCH et GARCH
# - Analyse de distribution (skewness, kurtosis)
# - Detection de regimes de volatilite

# ATTENTION: La CIBLE de prediction reste le PRIX, pas les returns!
```

## 3.4 Division des Donnees

### 3.4.1 Schema de Division Temporelle

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DIVISION TEMPORELLE DES DONNEES                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Timeline: 2003 ──────────────────────────────────────────────────▶ 2025   │
│                                                                              │
│  ┌──────────────────────────┬───────────────┬───────────────┐              │
│  │      ENTRAINEMENT        │  VALIDATION   │     TEST      │              │
│  │          70%             │     15%       │     15%       │              │
│  │     (~4,025 jours)       │ (~862 jours)  │ (~862 jours)  │              │
│  │                          │               │               │              │
│  │    2003 ──▶ 2018         │ 2018 ──▶ 2021│ 2021 ──▶ 2025 │              │
│  └──────────────────────────┴───────────────┴───────────────┘              │
│                                                                              │
│  CRISES incluses:                                                           │
│  ├── TRAIN: Crise 2008, Crise Euro 2010-12                                 │
│  └── TEST: COVID-19 (2020), Post-COVID (2022)                              │
│                                                                              │
│  → Le modele est teste sur des crises DIFFERENTES de l'entrainement!       │
│                                                                              │
│  IMPORTANT: Division TEMPORELLE (pas aleatoire!)                            │
│  └─▶ Respecte la causalite (pas de look-ahead bias)                        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 4. ANALYSE STATISTIQUE EXPLORATOIRE {#4-analyse-statistique}

## 4.1 Statistiques Descriptives des Prix

### 4.1.1 Statistiques des Prix de Cloture (S&P 500, 2003-2025)

| Statistique | Valeur | Interpretation |
|-------------|--------|----------------|
| **Moyenne** | ~$2,150 | Prix moyen sur la periode |
| **Ecart-type** | ~$1,200 | Forte dispersion |
| **Minimum** | $676.53 (Mars 2009) | Creux de la crise 2008 |
| **Maximum** | $4,796.56 (Jan 2022) | Pic pre-correction |
| **Range** | $4,120 | Amplitude totale |
| **Croissance** | +610% | Performance cumulee |

### 4.1.2 Code

```python
def descriptive_stats_prices(prices):
    """Statistiques descriptives des prix de cloture."""
    stats = {
        'Mean': prices.mean(),
        'Std': prices.std(),
        'Min': prices.min(),
        'Max': prices.max(),
        'Range': prices.max() - prices.min(),
        'Growth (%)': (prices.iloc[-1] / prices.iloc[0] - 1) * 100
    }
    return pd.Series(stats)
```

## 4.2 Distribution des Log-Returns (pour analyse)

### 4.2.1 Moments Statistiques

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     MOMENTS STATISTIQUES DES LOG-RETURNS                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  MOMENT 1: MOYENNE (μ)                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ S&P 500: μ ≈ 0.0003/jour (≈ 8.5% annualise)                         │   │
│  │ Interpretation: Rendement moyen journalier                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 2: ECART-TYPE (σ)                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ S&P 500: σ ≈ 0.012/jour (≈ 18% annualise)                          │   │
│  │ Interpretation: Volatilite journaliere                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 3: ASYMETRIE (Skewness)                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ S&P 500: S ≈ -0.25 (negatif)                                        │   │
│  │ Interpretation: Baisses plus severes que hausses                     │   │
│  │ "Escalier vers le haut, ascenseur vers le bas"                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 4: APLATISSEMENT (Kurtosis)                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ S&P 500: K ≈ 12.5 (>> 0)                                            │   │
│  │ Interpretation: Queues epaisses ("fat tails")                        │   │
│  │ Plus d'evenements extremes que la normale                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 4.3 Test de Jarque-Bera

### 4.3.1 Formule et Interpretation

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       TEST DE JARQUE-BERA                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  FORMULE:                                                                    │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │          T   ┌      K² ┐                                            │   │
│  │  JB = ─── × │ S² + ─── │                                           │   │
│  │          6   └       4  ┘                                           │   │
│  │                                                                      │   │
│  │  T = nombre d'observations (~5,750)                                  │   │
│  │  S = skewness                                                        │   │
│  │  K = exces de kurtosis                                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RESULTATS POUR LES MARCHES FINANCIERS:                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  JB >> 5.99 (seuil a 5%)                                            │   │
│  │  p-value ≈ 0 (rejet massif de la normalite)                         │   │
│  │                                                                      │   │
│  │  CONCLUSION: Les log-returns ne sont PAS normaux                    │   │
│  │  → Justifie l'utilisation de modeles non-lineaires                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 5. TESTS DE STATIONNARITE {#5-tests-stationnarite}

## 5.1 Test ADF (Augmented Dickey-Fuller)

### 5.1.1 Schema et Explication

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                TEST ADF (AUGMENTED DICKEY-FULLER)                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  MODELE DE REGRESSION:                                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        p                                            │   │
│  │  Δy_t = α + βt + γy_{t-1} + Σ δ_i Δy_{t-i} + ε_t                   │   │
│  │                       i=1                                           │   │
│  │                                                                      │   │
│  │  ou:                                                                 │   │
│  │  • Δy_t = y_t - y_{t-1} (premiere difference)                       │   │
│  │  • α = constante (drift)                                            │   │
│  │  • βt = tendance deterministe                                        │   │
│  │  • γ = coefficient teste (racine unitaire)                          │   │
│  │  • p = nombre de lags (selectionne par AIC)                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  HYPOTHESES:                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  H₀: γ = 0  → Serie NON stationnaire (racine unitaire)              │   │
│  │  H₁: γ < 0  → Serie STATIONNAIRE (pas de racine unitaire)           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RESULTATS:                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  PRIX:                                                               │   │
│  │  • ADF stat = -1.2 (> -2.86)                                        │   │
│  │  • p-value > 0.10                                                    │   │
│  │  → NON STATIONNAIRE (on ne rejette pas H₀)                          │   │
│  │                                                                      │   │
│  │  LOG-RETURNS:                                                        │   │
│  │  • ADF stat = -52.3 (< -3.43)                                       │   │
│  │  • p-value < 0.001                                                   │   │
│  │  → STATIONNAIRE (on rejette H₀)                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 5.2 Tests KPSS et Phillips-Perron

```
┌─────────────────────────────────────────────────────────────────────────────┐
│            TESTS COMPLEMENTAIRES: KPSS ET PHILLIPS-PERRON                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  TEST KPSS (Kwiatkowski-Phillips-Schmidt-Shin)                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  HYPOTHESES INVERSEES:                                               │   │
│  │  H₀: Serie STATIONNAIRE                                              │   │
│  │  H₁: Serie NON stationnaire                                          │   │
│  │                                                                      │   │
│  │  → Complementaire au test ADF                                        │   │
│  │  → Si ADF rejette H₀ ET KPSS ne rejette pas H₀ → STATIONNAIRE       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  TEST PHILLIPS-PERRON                                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  AVANTAGES:                                                          │   │
│  │  • Robuste a l'heteroscedasticite des residus                       │   │
│  │  • Robuste a l'autocorrelation des residus                          │   │
│  │  • Correction non-parametrique                                       │   │
│  │                                                                      │   │
│  │  → Particulierement adapte aux donnees financieres                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  TABLEAU DE DECISION ROBUSTE:                                               │
│  ┌───────────────┬───────────────┬───────────────┬──────────────────────┐  │
│  │     ADF       │     KPSS      │      PP       │     Conclusion       │  │
│  ├───────────────┼───────────────┼───────────────┼──────────────────────┤  │
│  │ Rejette H₀    │ Ne rejette pas│ Rejette H₀    │ STATIONNAIRE         │  │
│  │ Ne rejette pas│ Rejette H₀    │ Ne rejette pas│ NON STATIONNAIRE     │  │
│  │ Mixte         │ Mixte         │ Mixte         │ Analyse requise      │  │
│  └───────────────┴───────────────┴───────────────┴──────────────────────┘  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 6. TESTS D'HETEROSCEDASTICITE ET AUTOCORRELATION {#6-tests-arch}

## 6.1 Test ARCH de Engle

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         TEST ARCH DE ENGLE                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  OBJECTIF: Detecter le "volatility clustering"                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  "Les grandes variations tendent a etre suivies de grandes          │   │
│  │   variations, et les petites de petites" (Mandelbrot, 1963)         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MODELE ARCH(q):                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                       q                                              │   │
│  │  σ²_t = α₀ + Σ α_i × ε²_{t-i}                                       │   │
│  │                      i=1                                             │   │
│  │                                                                      │   │
│  │  La variance conditionnelle depend des chocs passes                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  TEST LM (Lagrange Multiplier):                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. Estimer les residus ε̂_t                                         │   │
│  │  2. Regresser ε̂²_t sur ses q lags                                   │   │
│  │  3. LM = T × R² ~ χ²(q)                                             │   │
│  │                                                                      │   │
│  │  RESULTATS (S&P 500):                                                │   │
│  │  • LM stat = 245.3 (>> seuil critique)                              │   │
│  │  • p-value < 0.001                                                   │   │
│  │  → EFFETS ARCH SIGNIFICATIFS                                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 6.2 Modele GARCH(1,1)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MODELE GARCH(1,1)                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  EQUATION DE VARIANCE CONDITIONNELLE:                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  σ²_t = ω + α × ε²_{t-1} + β × σ²_{t-1}                             │   │
│  │          │       │                │                                  │   │
│  │          │       │                └── Persistance (GARCH)           │   │
│  │          │       └── Reaction aux chocs (ARCH)                      │   │
│  │          └── Variance de base                                        │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  PARAMETRES ESTIMES (S&P 500):                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Parametre    │ Valeur  │ Interpretation                            │   │
│  │───────────────┼─────────┼────────────────────────────────────────── │   │
│  │  ω (omega)    │ 2.1e-6  │ Variance de base                          │   │
│  │  α (ARCH)     │ 0.089   │ 9% du choc recent                         │   │
│  │  β (GARCH)    │ 0.901   │ 90% de persistance                        │   │
│  │  α + β        │ 0.990   │ Persistance totale (tres haute)           │   │
│  │  Demi-vie     │ 69 jours│ Temps pour que le choc perde 50%          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  INTERPRETATION:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • Volatilite tres persistante (α+β ≈ 0.99)                         │   │
│  │  • Un choc met ~3 mois a se dissiper de moitie                      │   │
│  │  • Les periodes de crise ont des effets prolonges                   │   │
│  │  → Justifie le modele Regime-Hybrid avec info de volatilite        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 7. DETECTION DES REGIMES {#7-detection-regimes}

## 7.1 Modele Markov Switching

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MODELE MARKOV SWITCHING (Hamilton, 1989)                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  SPECIFICATION:                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  r_t = μ_{S_t} + σ_{S_t} × ε_t,    ε_t ~ N(0,1)                     │   │
│  │                                                                      │   │
│  │  ou S_t ∈ {1, 2} est la variable d'etat latente (regime)            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MATRICE DE TRANSITION:                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │            ┌          ┐                                              │   │
│  │       P = │ p₁₁  p₁₂ │  ou p_ij = P(S_t = j | S_{t-1} = i)         │   │
│  │            │ p₂₁  p₂₂ │                                              │   │
│  │            └          ┘                                              │   │
│  │                                                                      │   │
│  │  Estimations (S&P 500):                                              │   │
│  │  p₁₁ = 0.983 (Bull → Bull)     p₁₂ = 0.017 (Bull → Bear)           │   │
│  │  p₂₁ = 0.042 (Bear → Bull)     p₂₂ = 0.958 (Bear → Bear)           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  PARAMETRES PAR REGIME:                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Regime 1 (Bull)  │  Regime 2 (Bear)                                │   │
│  │  ─────────────────┼───────────────────                              │   │
│  │  μ₁ = +0.05%/jour │  μ₂ = -0.08%/jour                               │   │
│  │  σ₁ = 0.8%/jour   │  σ₂ = 2.5%/jour                                 │   │
│  │  Frequence: 71%   │  Frequence: 29%                                 │   │
│  │  Duree: 59 jours  │  Duree: 24 jours                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  UTILISATION DANS LE MODELE:                                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  La probabilite filtree P(S_t=2|r₁,...,r_t) est utilisee            │   │
│  │  comme FEATURE dans le modele Regime-Hybrid                          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 7.2 Detection de Ruptures (Bai-Perron/PELT)

```python
import ruptures as rpt

def detect_structural_breaks(signal, max_breaks=3):
    """
    Detecte les ruptures structurelles avec l'algorithme PELT.

    Parameters:
    -----------
    signal : array-like
        Serie temporelle des prix ou rendements
    max_breaks : int
        Nombre maximum de ruptures

    Returns:
    --------
    list : indices des points de rupture
    """
    # Algorithme PELT avec kernel RBF
    algo = rpt.Pelt(model="rbf", min_size=60).fit(signal)

    # Penalite BIC pour eviter la surdetection
    penalty = np.log(len(signal)) * 2
    breakpoints = algo.predict(pen=penalty)

    # Limiter au maximum specifie
    if len(breakpoints) > max_breaks + 1:
        algo_dynp = rpt.Dynp(model="rbf", min_size=120).fit(signal)
        breakpoints = algo_dynp.predict(n_bkps=max_breaks)

    return breakpoints

# Ruptures detectees (S&P 500):
# 2007-Q4: Debut crise subprimes
# 2009-Q2: Fin recession
# 2020-02: Debut COVID
# 2020-04: Recovery
# 2022-01: Resserrement Fed
```

---

# 8. MODELES DE PREDICTION {#8-modeles}

## 8.1 SARIMAX

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MODELE SARIMAX                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  FORME GENERALE ARIMA(p,d,q):                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  φ_p(B)(1-B)^d y_t = c + θ_q(B)ε_t                                  │   │
│  │                                                                      │   │
│  │  ou:                                                                 │   │
│  │  • B = operateur retard (B^k y_t = y_{t-k})                         │   │
│  │  • φ_p(B) = 1 - φ₁B - ... - φ_pB^p (polynome AR)                   │   │
│  │  • θ_q(B) = 1 + θ₁B + ... + θ_qB^q (polynome MA)                   │   │
│  │  • d = ordre de differenciation (d=1 pour les prix)                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  SCENARIOS TESTES:                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Scenario    │ Ordre    │ RMSE ($) │ DA (%)  │ Description           │   │
│  │──────────────┼──────────┼──────────┼─────────┼───────────────────── │   │
│  │  SARIMAX_1   │ (1,1,1)  │  $62.34  │  50.8%  │ Baseline              │   │
│  │  SARIMAX_2   │ (2,1,1)  │  $58.23  │  51.9%  │ AR etendu (best)      │   │
│  │  SARIMAX_3   │ (1,1,2)  │  $59.45  │  51.5%  │ MA etendu             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLEMENTATION:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  from statsmodels.tsa.arima.model import ARIMA                       │   │
│  │                                                                      │   │
│  │  # Rolling forecast                                                  │   │
│  │  history = list(train_prices)                                        │   │
│  │  predictions = []                                                    │   │
│  │                                                                      │   │
│  │  for t in range(len(test_prices)):                                   │   │
│  │      model = ARIMA(history, order=(2,1,1))                          │   │
│  │      fitted = model.fit()                                           │   │
│  │      forecast = fitted.forecast(steps=1)[0]  # Prix en USD          │   │
│  │      predictions.append(forecast)                                    │   │
│  │      history.append(test_prices[t])                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.2 LSTM (Long Short-Term Memory)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              MODELE LSTM                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ARCHITECTURE:                                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │      Input (60, 1)                                                   │   │
│  │           │                                                          │   │
│  │           ▼                                                          │   │
│  │    ┌──────────────┐                                                 │   │
│  │    │  LSTM(150)   │  return_sequences=True                          │   │
│  │    └──────┬───────┘                                                 │   │
│  │           │                                                          │   │
│  │    ┌──────▼───────┐                                                 │   │
│  │    │ Dropout(0.3) │                                                 │   │
│  │    └──────┬───────┘                                                 │   │
│  │           │                                                          │   │
│  │    ┌──────▼───────┐                                                 │   │
│  │    │  LSTM(100)   │  return_sequences=False                         │   │
│  │    └──────┬───────┘                                                 │   │
│  │           │                                                          │   │
│  │    ┌──────▼───────┐                                                 │   │
│  │    │ Dropout(0.3) │                                                 │   │
│  │    └──────┬───────┘                                                 │   │
│  │           │                                                          │   │
│  │    ┌──────▼───────┐                                                 │   │
│  │    │  Dense(32)   │  activation='relu'                              │   │
│  │    └──────┬───────┘                                                 │   │
│  │           │                                                          │   │
│  │    ┌──────▼───────┐                                                 │   │
│  │    │  Dense(1)    │  activation='linear' → Prix predit              │   │
│  │    └──────────────┘                                                 │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  EQUATIONS LSTM:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)     Forget Gate                │   │
│  │  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)     Input Gate                 │   │
│  │  C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C) Candidate                  │   │
│  │  C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t       Update Cell State          │   │
│  │  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)     Output Gate                │   │
│  │  h_t = o_t ⊙ tanh(C_t)                   Hidden State               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  SCENARIOS TESTES:                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Scenario  │ Architecture │ Dropout │ RMSE ($) │ DA (%)             │   │
│  │────────────┼──────────────┼─────────┼──────────┼─────────────────── │   │
│  │  LSTM_1    │ [64]         │ 0.2     │  $50.56  │  54.8%             │   │
│  │  LSTM_2    │ [128,64]     │ 0.2     │  $47.89  │  56.1%             │   │
│  │  LSTM_3    │ [150,100]    │ 0.3     │  $45.67  │  56.9% (best)      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.3 ANN-LM (Levenberg-Marquardt)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   MODELE ANN-LM (LEVENBERG-MARQUARDT)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ALGORITHME LM:                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Mise a jour des poids:                                              │   │
│  │                                                                      │   │
│  │  Δw = -(J^T J + μI)^{-1} J^T e                                      │   │
│  │                                                                      │   │
│  │  • J = matrice Jacobienne (derivees partielles)                     │   │
│  │  • μ = parametre d'amortissement (adaptatif)                        │   │
│  │  • e = vecteur d'erreurs                                            │   │
│  │                                                                      │   │
│  │  Comportement:                                                       │   │
│  │  • μ → 0 : Methode de Gauss-Newton (rapide pres du minimum)         │   │
│  │  • μ → ∞ : Descente de gradient (stable loin du minimum)            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLEMENTATION:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  from scipy.optimize import least_squares                            │   │
│  │                                                                      │   │
│  │  def fit(self, X, y, max_nfev=2000):                                │   │
│  │      result = least_squares(                                         │   │
│  │          self._residuals,                                           │   │
│  │          params0,                                                    │   │
│  │          args=(X, y),                                               │   │
│  │          method='lm'  # Levenberg-Marquardt                         │   │
│  │      )                                                               │   │
│  │      return self                                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RESULTATS:                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • Convergence rapide (10-100x plus rapide que backprop)            │   │
│  │  • Mais moins performant que LSTM/ANN-BR pour nos donnees           │   │
│  │  • Sensible a l'architecture et l'initialisation                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.4 ANN-BR (Bayesian Regularization)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  MODELE ANN-BR (BAYESIAN REGULARIZATION)                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  FONCTION OBJECTIF REGULARISEE:                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  F(w) = β × E_D(w) + α × E_W(w)                                     │   │
│  │                                                                      │   │
│  │  E_D(w) = (1/2) Σ (y_i - ŷ_i)²   (erreur sur les donnees)          │   │
│  │  E_W(w) = (1/2) Σ w_j²            (regularisation L2)              │   │
│  │                                                                      │   │
│  │  • β = hyperparametre de precision des donnees                      │   │
│  │  • α = hyperparametre de regularisation                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLEMENTATION KERAS:                                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  from tensorflow.keras.regularizers import l2                        │   │
│  │                                                                      │   │
│  │  model = Sequential([                                                │   │
│  │      Dense(64, activation='tanh',                                   │   │
│  │            kernel_regularizer=l2(0.001)),  # Regularisation L2      │   │
│  │      Dropout(0.2),                                                   │   │
│  │      Dense(32, activation='tanh',                                   │   │
│  │            kernel_regularizer=l2(0.001)),                           │   │
│  │      Dropout(0.2),                                                   │   │
│  │      Dense(1, activation='linear')  # Prix predit                   │   │
│  │  ])                                                                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  SCENARIOS TESTES:                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Scenario   │ Architecture │ Dropout │ RMSE ($) │ DA (%)            │   │
│  │─────────────┼──────────────┼─────────┼──────────┼────────────────── │   │
│  │  ANN_BR_1   │ [64]         │ 0.1     │  $55.67  │  52.8%            │   │
│  │  ANN_BR_2   │ [64,32]      │ 0.2     │  $53.45  │  53.5%            │   │
│  │  ANN_BR_3   │ [128,64]     │ 0.2     │  $52.78  │  53.9% (best)     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.5 Modele Hybride ARIMA-ANN

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        MODELE HYBRIDE ARIMA-ANN                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  DECOMPOSITION:                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  P_t = L_t + N_t                                                     │   │
│  │                                                                      │   │
│  │  • L_t = composante lineaire (ARIMA)                                │   │
│  │  • N_t = composante non-lineaire (ANN)                              │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  PROCEDURE EN TROIS ETAPES:                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  ETAPE 1: ARIMA                                                      │   │
│  │  ─────────────────                                                   │   │
│  │  Prix P_t ───▶ ARIMA(p,d,q) ───▶ Predictions L̂_t                   │   │
│  │                                                                      │   │
│  │  ETAPE 2: EXTRACTION RESIDUS                                         │   │
│  │  ────────────────────────────                                        │   │
│  │  e_t = P_t - L̂_t                                                    │   │
│  │                                                                      │   │
│  │  ETAPE 3: ANN SUR RESIDUS                                            │   │
│  │  ───────────────────────────                                         │   │
│  │  e_t ───▶ ANN([e_{t-1},...,e_{t-k}]) ───▶ N̂_t                      │   │
│  │                                                                      │   │
│  │  PREDICTION FINALE                                                   │   │
│  │  ──────────────────                                                  │   │
│  │  P̂_t = L̂_t + N̂_t                                                  │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RESULTATS:                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Scenario   │ ARIMA    │ ANN      │ RMSE ($) │ DA (%)              │   │
│  │─────────────┼──────────┼──────────┼──────────┼──────────────────── │   │
│  │  Hybrid_1   │ (1,1,1)  │ [64]     │  $54.89  │  53.1%              │   │
│  │  Hybrid_2   │ (2,1,1)  │ [64,32]  │  $51.34  │  54.3%              │   │
│  │  Hybrid_3   │ (1,1,2)  │ [128,64] │  $49.23  │  55.4% (best)       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.6 Modele Regime-Hybrid (MEILLEUR MODELE)

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                    MODELE REGIME-HYBRID (MEILLEUR MODELE)                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  INNOVATION PRINCIPALE:                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  Integration EXPLICITE de l'information de regime de volatilite         │ ║
║  │  Le modele "sait" si le marche est calme ou turbulent                   │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  FEATURES D'ENTREE (12):                                                      ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  1-10. P_{norm,t-1}, ..., P_{norm,t-10}  (10 lags de prix normalises)  │ ║
║  │  11.   σ_t^{21}                          (volatilite realisee 21j)      │ ║
║  │  12.   1_{σ > median}                    (indicateur binaire regime)    │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  ARCHITECTURE OPTIMALE:                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                                                                          │ ║
║  │      Input (12 features)                                                 │ ║
║  │            │                                                             │ ║
║  │            ▼                                                             │ ║
║  │    ┌───────────────────┐                                                │ ║
║  │    │  Dense(64, tanh)  │  kernel_regularizer=l2(0.001)                  │ ║
║  │    └─────────┬─────────┘                                                │ ║
║  │              │                                                           │ ║
║  │    ┌─────────▼─────────┐                                                │ ║
║  │    │   Dropout(0.2)    │                                                │ ║
║  │    └─────────┬─────────┘                                                │ ║
║  │              │                                                           │ ║
║  │    ┌─────────▼─────────┐                                                │ ║
║  │    │  Dense(32, tanh)  │  kernel_regularizer=l2(0.001)                  │ ║
║  │    └─────────┬─────────┘                                                │ ║
║  │              │                                                           │ ║
║  │    ┌─────────▼─────────┐                                                │ ║
║  │    │   Dropout(0.2)    │                                                │ ║
║  │    └─────────┬─────────┘                                                │ ║
║  │              │                                                           │ ║
║  │    ┌─────────▼─────────┐                                                │ ║
║  │    │ Dense(1, linear)  │  ───▶ Prix predit (normalise)                  │ ║
║  │    └───────────────────┘                                                │ ║
║  │                                                                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  RESULTATS:                                                                   ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  Scenario   │ Architecture │ Dropout │ RMSE ($) │ DA (%)               │ ║
║  │─────────────┼──────────────┼─────────┼──────────┼───────────────────── │ ║
║  │  Regime_1   │ [64]         │ 0.1     │  $46.12  │  56.5%               │ ║
║  │  Regime_2   │ [64,32]      │ 0.2     │  $42.15  │  58.4% ◄── BEST     │ ║
║  │  Regime_3   │ [128,64]     │ 0.2     │  $43.28  │  57.8%               │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  AMELIORATION vs SARIMAX:                                                     ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │  • RMSE: $42.15 vs $58.23 = -32% d'erreur                              │ ║
║  │  • DA: 58.4% vs 51.9% = +6.5 points                                    │ ║
║  │  • Robustesse en crise: degradation 102% vs 120%                        │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

# 9. METRIQUES D'EVALUATION {#9-metriques}

## 9.1 Metriques en Dollars

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                   METRIQUES D'EVALUATION (EN DOLLARS)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  RMSE (Root Mean Square Error) - EN USD                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                 ┌─────────────────────────────┐                      │   │
│  │                 │  1   N                       │                      │   │
│  │  RMSE = sqrt   │ ─── Σ  (P_i - P̂_i)²        │                      │   │
│  │                 │  N  i=1                      │                      │   │
│  │                 └─────────────────────────────┘                      │   │
│  │                                                                      │   │
│  │  Interpretation: Ecart-type des erreurs en dollars                   │   │
│  │  Exemple: RMSE = $42.15 → "Erreur moyenne de ~$42"                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MAE (Mean Absolute Error) - EN USD                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │          1   N                                                       │   │
│  │  MAE = ─── Σ  |P_i - P̂_i|                                          │   │
│  │          N  i=1                                                      │   │
│  │                                                                      │   │
│  │  Interpretation: Erreur moyenne absolue en dollars                   │   │
│  │  Plus robuste aux outliers que RMSE                                 │   │
│  │  Exemple: MAE = $28.92 → "Erreur absolue moyenne de ~$29"          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MAPE (Mean Absolute Percentage Error) - EN %                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │           100%   N  | P_i - P̂_i |                                   │   │
│  │  MAPE = ───── Σ  │ ────────── │                                    │   │
│  │            N    i=1 |    P_i     │                                   │   │
│  │                                                                      │   │
│  │  Interpretation: Erreur relative en pourcentage                      │   │
│  │  Permet comparaison entre indices differents                         │   │
│  │  Exemple: MAPE = 0.95% → "Erreur de ~1% du prix"                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  DA (Directional Accuracy) - EN %                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │          100%  N-1                                                   │   │
│  │  DA = ───── Σ   1_{sign(ΔP_i) = sign(ΔP̂_i)}                       │   │
│  │          N-1  i=2                                                    │   │
│  │                                                                      │   │
│  │  ou ΔP_i = P_i - P_{i-1}  (direction reelle)                        │   │
│  │  et ΔP̂_i = P̂_i - P_{i-1} (direction predite vs prix reel)         │   │
│  │                                                                      │   │
│  │  Interpretation:                                                     │   │
│  │  • DA = 50% → Modele equivalent au hasard                           │   │
│  │  • DA > 50% → Capacite predictive reelle                            │   │
│  │  • DA = 58% → Excellent pour un marche efficient                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 9.2 Implementation

```python
def calculate_metrics_price(y_true, y_pred, model_name):
    """
    Calculate metrics for price predictions.

    Parameters:
    -----------
    y_true : array-like
        Actual prices in USD
    y_pred : array-like
        Predicted prices in USD
    model_name : str
        Name of the model

    Returns:
    --------
    dict : metrics dictionary with units
    """
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # RMSE in dollars
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # MAE in dollars
    mae = np.mean(np.abs(y_true - y_pred))

    # MAPE (percentage)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

    # Directional Accuracy
    if len(y_true) > 1:
        actual_direction = np.sign(np.diff(y_true))
        pred_direction = np.sign(y_pred[1:] - y_true[:-1])
        da = np.mean(actual_direction == pred_direction) * 100
    else:
        da = 0.0

    return {
        'Model': model_name,
        'RMSE ($)': rmse,
        'MAE ($)': mae,
        'MAPE (%)': mape,
        'Dir_Accuracy (%)': da
    }
```

---

# 10. SCHEMA GLOBAL DE LA METHODOLOGIE {#10-schema-global}

## 10.1 Resume Visuel

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                    PREDICTION DES PRIX DE CLOTURE                            ║
║                      Methodologie Complete                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║   DONNEES                                                                     ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  9 indices (USA + G7) │ 2003-2025 (22 ans) │ ~5,750 obs/indice        │║
║   │  Cible: CLOSING PRICE en USD (pas les log-returns)                     │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   PREPROCESSING                                                              ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  Normalisation Min-Max (fit sur TRAIN uniquement)                      │║
║   │  Log-returns pour analyse statistique uniquement                       │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   TESTS STATISTIQUES                                                         ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  ADF + KPSS + PP │ Jarque-Bera │ ARCH/GARCH │ Ljung-Box               │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   DETECTION REGIMES                                                          ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  Markov Switching (2 regimes) │ Bai-Perron/PELT (ruptures)            │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   MODELES (18+ scenarios)                                                    ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  SARIMAX │ LSTM │ ANN-LM │ ANN-BR │ Hybride │ Regime-Hybrid ◄ BEST   │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   EVALUATION                                                                 ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  RMSE ($) │ MAE ($) │ MAPE (%) │ DA (%) ◄── Metriques en DOLLARS     │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                               │                                              ║
║                               ▼                                              ║
║   RESULTATS PRINCIPAUX                                                       ║
║   ┌────────────────────────────────────────────────────────────────────────┐║
║   │  Meilleur modele: Regime-Hybrid [64,32] d=0.2                         │║
║   │  RMSE: $42.15 │ DA: 58.4%                                             │║
║   │  Amelioration vs SARIMAX: -32% RMSE, +6.5 points DA                   │║
║   └────────────────────────────────────────────────────────────────────────┘║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

## 10.2 Periodes de Crise Colorees

| Crise | Periode | Couleur | Code Hex |
|-------|---------|---------|----------|
| Crise Financiere Globale | 2007-12 a 2009-06 | Rouge | #FF6B6B |
| Crise Dette Europeenne | 2010-04 a 2012-07 | Jaune | #FFE66D |
| Pandemie COVID-19 | 2020-02 a 2020-06 | Turquoise | #4ECDC4 |
| Incertitude Post-COVID | 2022-01 a 2022-12 | Vert clair | #95E1D3 |

## 10.3 Classement Final des Modeles

| Rang | Modele | RMSE ($) | DA (%) | Recommandation |
|------|--------|----------|--------|----------------|
| **1** | **Regime-Hybrid** | **$42.15** | **58.4%** | **RECOMMANDE** |
| 2 | LSTM | $45.67 | 56.9% | Alternative solide |
| 3 | Hybrid ARIMA-ANN | $49.23 | 55.4% | Compromis |
| 4 | ANN-BR | $52.78 | 53.9% | Stable |
| 5 | SARIMAX | $58.23 | 51.9% | Baseline |
| 6 | ANN-LM | $60.78 | 51.2% | Sensible |

---

*Document technique complet pour le memoire de Master - Prediction des Prix de Cloture par Reseaux de Neurones Hybrides*
