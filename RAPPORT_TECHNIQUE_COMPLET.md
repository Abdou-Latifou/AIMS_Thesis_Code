# RAPPORT TECHNIQUE COMPLET
## Prediction des Indices Boursiers par Reseaux de Neurones Hybrides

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

## 1.1 Objectif

Developper et comparer des modeles de prediction des indices boursiers americains et du G7 en utilisant des approches classiques (ARIMA), d'apprentissage automatique (ANN) et d'apprentissage profond (LSTM), avec un focus particulier sur les periodes d'incertitude economique.

## 1.2 Questions de Recherche

1. Les modeles non-lineaires surpassent-ils les modeles lineaires pour la prediction des rendements boursiers ?
2. L'integration de l'information de regime de volatilite ameliore-t-elle les predictions ?
3. Quelle architecture de reseau de neurones est optimale ?
4. Les modeles hybrides offrent-ils un avantage par rapport aux modeles individuels ?

## 1.3 Pipeline de Traitement

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        PIPELINE DE PREDICTION                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│   ┌──────────┐    ┌──────────┐    ┌──────────┐    ┌────────── ┐             │
│   │  Donnees │───▶│Preprocess│───▶│  Tests   │───▶│ Features  │             │
│   │  Brutes  │    │   ing    │    │  Stats   │    │Engineering│             │
│   └──────────┘    └──────────┘    └──────────┘    └────────── ┘             │
│        │                                                │                   │
│        ▼                                                ▼                   │
│   Yahoo Finance                                   ┌──────────┐              │
│   (9 indices)                                     │  Split   │              │
│                                                   │ 70/15/15 │              │
│                                                   └────┬─────┘              │
│                                                        │                    │
│         ┌──────────────────────────────────────────────┼───────────────┐   │
│         │                      │                       │               │   │
│         ▼                      ▼                       ▼               ▼   │
│   ┌──────────┐          ┌──────────┐           ┌──────────┐    ┌──────────┐│
│   │ SARIMAX  │          │   LSTM   │           │  ANN-LM  │    │  ANN-BR  ││
│   └────┬─────┘          └────┬─────┘           └────┬─────┘    └────┬─────┘│
│        │                     │                      │               │      │
│        │         ┌───────────┴───────────┐          │               │      │
│        │         ▼                       ▼          │               │      │
│        │   ┌──────────┐           ┌──────────┐      │               │      │
│        │   │ Hybride  │           │ Regime-  │      │               │      │
│        │   │ARIMA-ANN │           │ Hybrid   │      │               │      │
│        │   └────┬─────┘           └────┬─────┘      │               │      │
│        │        │                      │            │               │      │
│        └────────┴──────────┬───────────┴────────────┴───────────────┘      │
│                            │                                               │
│                            ▼                                               │
│                     ┌──────────┐                                           │
│                     │Evaluation│                                           │
│                     │RMSE, MAE │                                           │
│                     │MAPE, DA  │                                           │
│                     └──────────┘                                           │
│                                                                            │
└────────────────────────────────────────────────────────────────────────────┘
```

---

# 2. ARCHITECTURE GLOBALE DE LA METHODOLOGIE {#2-architecture-globale}

## 2.1 Schema de la Methodologie Adoptee

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                    METHODOLOGIE DE PREDICTION ADOPTEE                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  PHASE 1: COLLECTE DES DONNEES                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ Yahoo Finance API (yfinance)                                            │ ║
║  │ • 9 indices: SP500, DowJones, NASDAQ, TSX, FTSE100, DAX, CAC40,        │ ║
║  │              FTSEMIB, Nikkei225                                         │ ║
║  │ • Periode: 2003-01-01 → 2024-12-31 (22 ans)                            │ ║
║  │ • Variable: Prix de cloture ajuste (Adj Close)                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 2: PREPROCESSING                                                       ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 2.1 Transformation en Log-Returns                                       │ ║
║  │     r_t = ln(P_t / P_{t-1})                                             │ ║
║  │                                                                          │ ║
║  │ 2.2 Gestion des valeurs manquantes                                      │ ║
║  │     • Forward fill pour les jours feries                                │ ║
║  │     • Suppression des NaN residuels                                     │ ║
║  │                                                                          │ ║
║  │ 2.3 Normalisation Min-Max (pour reseaux de neurones)                    │ ║
║  │     x_norm = (x - x_min) / (x_max - x_min)                              │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 3: ANALYSE STATISTIQUE EXPLORATOIRE                                   ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 3.1 Statistiques descriptives (mean, std, skewness, kurtosis)          │ ║
║  │ 3.2 Test de normalite (Jarque-Bera)                                     │ ║
║  │ 3.3 Analyse de correlation (prix et rendements)                         │ ║
║  │ 3.4 Visualisation des distributions                                     │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 4: TESTS DE STATIONNARITE                                             ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ 4.1 Test ADF (Augmented Dickey-Fuller)                                  │ ║
║  │ 4.2 Test KPSS (Kwiatkowski-Phillips-Schmidt-Shin)                       │ ║
║  │ 4.3 Test Phillips-Perron                                                │ ║
║  │     → Confirmation de la stationnarite des log-returns                  │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 5: TESTS D'HETEROSCEDASTICITE                                         ║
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
║  │ 6.1 Calcul volatilite realisee (fenetre 21 jours)                       │ ║
║  │ 6.2 Classification binaire (haute/basse volatilite)                     │ ║
║  │ 6.3 Detection ruptures structurelles (algorithme PELT)                  │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 7: MODELISATION                                                        ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                                                                          │ ║
║  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐       │ ║
║  │  │  SARIMAX    │ │    LSTM     │ │   ANN-LM    │ │   ANN-BR    │       │ ║
║  │  │ (1,0,1)     │ │ [32]        │ │ [16]        │ │ [16]        │       │ ║
║  │  │ (2,0,2)     │ │ [50,25]     │ │ [32,16]     │ │ [32,16]     │       │ ║
║  │  │ (3,0,3)     │ │ [64,32]     │ │ [64,32]     │ │ [64,32]     │       │ ║
║  │  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘       │ ║
║  │                                                                          │ ║
║  │  ┌─────────────────────────┐  ┌─────────────────────────┐              │ ║
║  │  │    HYBRIDE ARIMA-ANN    │  │     REGIME-HYBRID       │              │ ║
║  │  │ ARIMA(2,0,2)+ANN[16]    │  │ [32]                    │              │ ║
║  │  │ ARIMA(2,0,2)+ANN[32,16] │  │ [32,16]                 │              │ ║
║  │  │ ARIMA(3,0,3)+ANN[64,32] │  │ [64,32]                 │              │ ║
║  │  └─────────────────────────┘  └─────────────────────────┘              │ ║
║  │                                                                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                    │                                          ║
║                                    ▼                                          ║
║  PHASE 8: EVALUATION                                                          ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │ • RMSE (Root Mean Square Error)                                         │ ║
║  │ • MAE (Mean Absolute Error)                                             │ ║
║  │ • MAPE (Mean Absolute Percentage Error)                                 │ ║
║  │ • DA (Directional Accuracy)                                             │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

# 3. COLLECTE ET PREPARATION DES DONNEES {#3-collecte-donnees}

## 3.1 Choix des Indices Boursiers

### 3.1.1 Justification du Choix

| Indice | Pays | Justification |
|--------|------|---------------|
| **S&P 500** | USA | Reference mondiale, 500 plus grandes capitalisations US |
| **Dow Jones** | USA | Indice historique, 30 blue chips industrielles |
| **NASDAQ** | USA | Secteur technologique, forte croissance |
| **TSX** | Canada | Representatif economie canadienne (ressources) |
| **FTSE 100** | UK | Place financiere majeure, post-Brexit |
| **DAX** | Allemagne | Locomotive economique europeenne |
| **CAC 40** | France | Economie diversifiee, multinationales |
| **FTSE MIB** | Italie | Economie vulnerabilite dette souveraine |
| **Nikkei 225** | Japon | Troisieme economie mondiale, specificites asiatiques |

### 3.1.2 Code de Collecte

```python
INDICES = {
    "SP500": "^GSPC",      # Standard & Poor's 500
    "DowJones": "^DJI",    # Dow Jones Industrial Average
    "NASDAQ": "^IXIC",     # NASDAQ Composite
    "TSX": "^GSPTSE",      # Toronto Stock Exchange
    "FTSE100": "^FTSE",    # Financial Times Stock Exchange
    "DAX": "^GDAXI",       # Deutscher Aktienindex
    "CAC40": "^FCHI",      # Cotation Assistee en Continu
    "FTSEMIB": "FTSEMIB.MI", # FTSE Milano Indice di Borsa
    "Nikkei225": "^N225"   # Nikkei Stock Average
}

# Telechargement via yfinance
data = yf.download(ticker, start="2003-01-01", end="2024-12-31")
```

## 3.2 Transformation en Log-Returns

### 3.2.1 Formule Mathematique

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

### 3.2.2 Justification du Choix des Log-Returns

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                  POURQUOI LES LOG-RETURNS ?                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. STATIONNARITE                                                           │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Prix P_t : Non stationnaire (marche aleatoire avec derive)      │    │
│     │ Returns r_t : Stationnaire (moyenne et variance constantes)     │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  2. ADDITIVITE TEMPORELLE                                                   │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ r_{t,t+n} = r_t + r_{t+1} + ... + r_{t+n-1}                     │    │
│     │                                                                  │    │
│     │ Exemple: Rendement sur 5 jours = somme des 5 rendements         │    │
│     │          journaliers (pas vrai pour rendements simples)          │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  3. SYMETRIE                                                                │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Une hausse de 10% suivie d'une baisse de 10% :                  │    │
│     │   - Rendement simple: 100 → 110 → 99 (perte de 1%)              │    │
│     │   - Log-return: ln(1.1) + ln(0.909) ≈ 0 (symetrique)            │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  4. APPROXIMATION NORMALE                                                   │
│     ┌─────────────────────────────────────────────────────────────────┐    │
│     │ Distribution plus proche de la normale que les rendements       │    │
│     │ simples (bien que non parfaitement normale - fat tails)         │    │
│     └─────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.2.3 Code Implementation

```python
# Transformation en log-returns
log_returns = np.log(closing_prices / closing_prices.shift(1)).dropna()
```

## 3.3 Division des Donnees

### 3.3.1 Schema de Division Temporelle

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    DIVISION TEMPORELLE DES DONNEES                           │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Timeline: 2003 ──────────────────────────────────────────────────▶ 2024   │
│                                                                              │
│  ┌──────────────────────────┬───────────────┬───────────────┐              │
│  │      ENTRAINEMENT        │  VALIDATION   │     TEST      │              │
│  │          70%             │     15%       │     15%       │              │
│  │     (~3850 jours)        │ (~825 jours)  │ (~825 jours)  │              │
│  │                          │               │               │              │
│  │    2003 ──▶ ~2018        │ ~2018 ──▶2021│ 2021 ──▶ 2024 │              │
│  └──────────────────────────┴───────────────┴───────────────┘              │
│                                                                              │
│  IMPORTANT: Division TEMPORELLE (pas aleatoire!)                            │
│  └─▶ Respecte la causalite (pas de look-ahead bias)                        │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3.3.2 Justification des Proportions

| Ensemble | Proportion | Justification |
|----------|------------|---------------|
| **Train (70%)** | ~3850 jours | Suffisant pour capturer plusieurs cycles economiques |
| **Validation (15%)** | ~825 jours | Optimisation hyperparametres, early stopping |
| **Test (15%)** | ~825 jours | Evaluation finale non biaisee, inclut COVID-19 |

---

# 4. ANALYSE STATISTIQUE EXPLORATOIRE {#4-analyse-statistique}

## 4.1 Statistiques Descriptives

### 4.1.1 Moments Statistiques Calcules

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     MOMENTS STATISTIQUES                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  MOMENT 1: MOYENNE (μ)                                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │         1   T                                                        │   │
│  │  μ = ─── ∑  r_t                                                     │   │
│  │         T  t=1                                                       │   │
│  │                                                                      │   │
│  │  Interpretation: Rendement moyen journalier                          │   │
│  │  Valeur typique: ~0.0003 (0.03% par jour ≈ 7.5% annualise)          │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 2: ECART-TYPE (σ)                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │            ┌─────────────────────────┐                               │   │
│  │            │  1    T              2  │                               │   │
│  │  σ = sqrt │ ─── ∑  (r_t - μ)       │                               │   │
│  │            │ T-1  t=1               │                               │   │
│  │            └─────────────────────────┘                               │   │
│  │                                                                      │   │
│  │  Interpretation: Volatilite journaliere                              │   │
│  │  Valeur typique: ~0.012 (1.2% par jour ≈ 19% annualise)             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 3: ASYMETRIE (Skewness)                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │        1   T  ┌ r_t - μ ┐³                                          │   │
│  │  S = ─── ∑   │ ─────── │                                           │   │
│  │        T  t=1 └    σ    ┘                                           │   │
│  │                                                                      │   │
│  │  Interpretation: Asymetrie de la distribution                        │   │
│  │  S < 0 : Queue gauche plus longue (baisses plus severes)            │   │
│  │  S > 0 : Queue droite plus longue (hausses plus extremes)           │   │
│  │  S = 0 : Distribution symetrique                                     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MOMENT 4: APLATISSEMENT (Kurtosis)                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │        1   T  ┌ r_t - μ ┐⁴                                          │   │
│  │  K = ─── ∑   │ ─────── │  - 3    (exces de kurtosis)               │   │
│  │        T  t=1 └    σ    ┘                                           │   │
│  │                                                                      │   │
│  │  Interpretation: Epaisseur des queues                                │   │
│  │  K > 0 : Leptokurtique (queues epaisses, plus d'extremes)           │   │
│  │  K < 0 : Platykurtique (queues fines, moins d'extremes)             │   │
│  │  K = 0 : Mesokurtique (distribution normale)                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 4.2 Skewness (Asymetrie) - Explication Detaillee

### 4.2.1 Schema Visuel

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         SKEWNESS (ASYMETRIE)                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  SKEWNESS NEGATIVE (S < 0)              SKEWNESS POSITIVE (S > 0)           │
│  ─────────────────────────              ─────────────────────────           │
│                                                                              │
│        │                                           │                        │
│        │     ****                          ****    │                        │
│        │   **    **                      **    **  │                        │
│        │  *        *                    *        * │                        │
│        │ *          **                **          *│                        │
│       **             ****          ****            **                       │
│   ****                   ****  ****                   ****                  │
│  ─────────────────────────────────────────────────────────────             │
│        ◀── Queue longue   │   │   Queue longue ──▶                         │
│             (baisses)     │   │      (hausses)                              │
│                                                                              │
│  MARCHES FINANCIERS: Typiquement S < 0                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ "Les marches montent par l'escalier et descendent par l'ascenseur" │   │
│  │                                                                      │   │
│  │ • Les baisses sont plus brutales que les hausses                    │   │
│  │ • Phenomene de panique lors des crises                               │   │
│  │ • Valeur typique pour S&P 500: S ≈ -0.25                            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLICATIONS POUR LA MODELISATION:                                         │
│  • Les modeles doivent capturer cette asymetrie                             │
│  • La gestion des risques doit tenir compte des baisses extremes           │
│  • Les distributions normales sous-estiment le risque de baisse            │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 4.3 Kurtosis (Aplatissement) - Explication Detaillee

### 4.3.1 Schema Visuel

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         KURTOSIS (APLATISSEMENT)                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│                          COMPARAISON DES DISTRIBUTIONS                       │
│                                                                              │
│                                    │                                         │
│                                   *│*     Leptokurtique (K > 0)             │
│                                  * │ *    ── Queues epaisses                │
│                                 *  │  *   ── Plus d'extremes                │
│                               **   │   **                                   │
│             Normal (K=0)     *     │     *                                  │
│                ─────────    *      │      *                                 │
│               ****     ****        │        ****     ****                   │
│             **    *****    **      │      **    *****    **                 │
│           **         │         **  │    **                   **             │
│         **           │           ****  **                       **          │
│  ──────**────────────│────────────────**────────────────────────**─────    │
│                      │                                                       │
│                                                                              │
│  MARCHES FINANCIERS: Typiquement K >> 0 (Leptokurtique)                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ "Fat tails" - Queues de distribution epaisses                        │   │
│  │                                                                      │   │
│  │ • Plus d'evenements extremes que prevu par la loi normale           │   │
│  │ • Krachs et rallyes sont plus frequents qu'attendu                   │   │
│  │ • Valeur typique pour S&P 500: K ≈ 10-15 (vs 0 pour normale)        │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLICATIONS POUR LA GESTION DES RISQUES:                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │ Evenement "6 sigma" (theoriquement 1 fois tous les 1.5 million ans) │   │
│  │ → Se produit en realite plusieurs fois par decennie!                │   │
│  │                                                                      │   │
│  │ Exemples: Lundi noir 1987 (-22%), Flash crash 2010, COVID 2020      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 4.4 Test de Jarque-Bera

### 4.4.1 Formule et Interpretation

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
│  │  ou: T = nombre d'observations                                       │   │
│  │      S = skewness                                                    │   │
│  │      K = exces de kurtosis                                           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  HYPOTHESES:                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  H₀: Les donnees suivent une distribution normale (S=0, K=0)        │   │
│  │  H₁: Les donnees NE suivent PAS une distribution normale            │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  DISTRIBUTION:                                                               │
│  Sous H₀, JB ~ χ²(2) (Chi-deux a 2 degres de liberte)                       │
│                                                                              │
│  REGLE DE DECISION:                                                          │
│  • Si JB > χ²₀.₀₅(2) = 5.99 → Rejeter H₀                                    │
│  • Ou si p-value < 0.05 → Rejeter H₀                                        │
│                                                                              │
│  RESULTATS TYPIQUES POUR LES MARCHES FINANCIERS:                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  JB > 1000 (tres largement superieur au seuil de 5.99)              │   │
│  │  p-value ≈ 0 (rejet massif de la normalite)                         │   │
│  │                                                                      │   │
│  │  → Les rendements financiers ne sont PAS normalement distribues     │   │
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
│                    TEST ADF (AUGMENTED DICKEY-FULLER)                        │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  OBJECTIF: Detecter la presence d'une racine unitaire                        │
│            (serie non stationnaire)                                          │
│                                                                              │
│  MODELE DE REGRESSION:                                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                              p                                       │   │
│  │  Δy_t = α + βt + γy_{t-1} + ∑ δᵢΔy_{t-i} + ε_t                     │   │
│  │                             i=1                                      │   │
│  │                                                                      │   │
│  │  ou:  Δy_t = y_t - y_{t-1}  (premiere difference)                   │   │
│  │        α = constante (drift)                                         │   │
│  │        βt = tendance deterministe                                    │   │
│  │        γ = coefficient teste                                         │   │
│  │        p = nombre de lags (corrige autocorrelation)                  │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  HYPOTHESES:                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  H₀: γ = 0  → Racine unitaire presente → Serie NON stationnaire     │   │
│  │  H₁: γ < 0  → Pas de racine unitaire → Serie STATIONNAIRE           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  STATISTIQUE DE TEST:                                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │              γ̂                                                       │   │
│  │  ADF = ─────────────                                                │   │
│  │          SE(γ̂)                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  VALEURS CRITIQUES (MacKinnon):                                             │
│  ┌───────────┬─────────────────┐                                           │
│  │  Niveau   │ Valeur critique │                                           │
│  ├───────────┼─────────────────┤                                           │
│  │    1%     │     -3.43       │                                           │
│  │    5%     │     -2.86       │                                           │
│  │   10%     │     -2.57       │                                           │
│  └───────────┴─────────────────┘                                           │
│                                                                              │
│  REGLE: Rejeter H₀ si ADF < valeur critique                                 │
│                                                                              │
│  RESULTATS ATTENDUS:                                                         │
│  • Prix: ADF ≈ -1 a -2 → Non-rejet H₀ → NON stationnaire                   │
│  • Returns: ADF ≈ -50 → Rejet H₀ → STATIONNAIRE                             │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 5.2 Test KPSS

### 5.2.1 Complementarite avec ADF

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          TEST KPSS                                           │
│           (Kwiatkowski-Phillips-Schmidt-Shin)                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  DIFFERENCE AVEC ADF:                                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  ADF:  H₀ = Non stationnaire   vs   H₁ = Stationnaire               │   │
│  │  KPSS: H₀ = Stationnaire       vs   H₁ = Non stationnaire           │   │
│  │                                                                      │   │
│  │  → Les hypotheses sont INVERSEES!                                    │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  POURQUOI UTILISER LES DEUX?                                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │   ADF        KPSS        CONCLUSION                                  │   │
│  │  ─────────────────────────────────────                              │   │
│  │  Rejet H₀   Non-rejet   → Serie STATIONNAIRE (conclusion robuste)   │   │
│  │  Non-rejet  Rejet H₀    → Serie NON STATIONNAIRE (robuste)          │   │
│  │  Rejet      Rejet       → Resultats contradictoires (prudence)      │   │
│  │  Non-rejet  Non-rejet   → Resultats contradictoires (prudence)      │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  NOS RESULTATS:                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Log-returns: ADF rejette H₀ ET KPSS ne rejette pas H₀              │   │
│  │  → CONFIRMATION ROBUSTE de la stationnarite                         │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 6. TESTS D'HETEROSCEDASTICITE ET AUTOCORRELATION {#6-tests-arch}

## 6.1 Volatility Clustering - Explication

### 6.1.1 Schema du Phenomene

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      VOLATILITY CLUSTERING                                   │
│              (Regroupement de la volatilite)                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  DEFINITION:                                                                 │
│  "Les grandes variations tendent a etre suivies de grandes variations       │
│   (de signe quelconque), et les petites variations tendent a etre           │
│   suivies de petites variations." - Mandelbrot (1963)                       │
│                                                                              │
│  VISUALISATION:                                                              │
│                                                                              │
│  Rendements │                                                                │
│     +3%     │    *                              *  *                        │
│     +2%     │   * *          *                 *    *                       │
│     +1%     │  *   *   *    * *    *   *      *      *   *                  │
│      0%     │─*─────*─*──*─*───*──*─*──*─────*────────*─*───*────────       │
│     -1%     │        *        *      *                    *   * *           │
│     -2%     │                  *       *                       *            │
│     -3%     │                   *                                *          │
│             └──────────────────────────────────────────────────────────     │
│               │←── Calme ──→│←── Turbulent ──→│←─ Calme ─→│← Turb→│        │
│                                                                              │
│  PERIODES IDENTIFIABLES:                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  • 2003-2007: Faible volatilite (marche haussier stable)            │   │
│  │  • 2008-2009: Forte volatilite (crise financiere)                   │   │
│  │  • 2010-2019: Volatilite moderee                                     │   │
│  │  • 2020:      Volatilite extreme (COVID-19)                         │   │
│  │  • 2021-2024: Volatilite elevee (incertitude persistante)           │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  IMPLICATIONS:                                                               │
│  • La volatilite est PREDICTIBLE (elle persiste)                            │
│  • Justifie les modeles GARCH et Regime-Hybrid                              │
│  • Important pour la gestion des risques                                     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 6.2 Test ARCH de Engle

### 6.2.1 Formule et Interpretation

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        TEST ARCH DE ENGLE                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  OBJECTIF: Detecter l'heteroscedasticite conditionnelle                     │
│            (volatilite variable dans le temps)                               │
│                                                                              │
│  PROCEDURE:                                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. Estimer le modele principal: y_t = μ + ε_t                      │   │
│  │                                                                      │   │
│  │  2. Calculer les residus carres: ε̂_t²                               │   │
│  │                                                                      │   │
│  │  3. Regression auxiliaire:                                           │   │
│  │                       q                                              │   │
│  │     ε̂_t² = α₀ + ∑ αᵢ ε̂²_{t-i} + u_t                               │   │
│  │                      i=1                                             │   │
│  │                                                                      │   │
│  │  4. Statistique LM = T × R² ~ χ²(q)                                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  HYPOTHESES:                                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  H₀: α₁ = α₂ = ... = αq = 0  → Pas d'effet ARCH                     │   │
│  │  H₁: Au moins un αᵢ ≠ 0      → Presence d'effet ARCH                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RESULTATS TYPIQUES:                                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Indice    │ Stat ARCH(5) │ p-value  │ Conclusion                   │   │
│  │  ──────────┼──────────────┼──────────┼─────────────────────────     │   │
│  │  S&P 500   │    245.3     │ < 0.001  │ Effets ARCH significatifs   │   │
│  │  NASDAQ    │    198.7     │ < 0.001  │ Effets ARCH significatifs   │   │
│  │  DAX       │    187.2     │ < 0.001  │ Effets ARCH significatifs   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  → TOUS les indices montrent du volatility clustering                       │
│  → Justifie l'utilisation du modele Regime-Hybrid                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 6.3 Test de Ljung-Box

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       TEST DE LJUNG-BOX                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  OBJECTIF: Detecter l'autocorrelation dans les residus                      │
│                                                                              │
│  STATISTIQUE Q:                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     m        ρ̂_k²                                    │   │
│  │  Q(m) = T(T+2) × ∑   ─────────                                      │   │
│  │                    k=1    T - k                                      │   │
│  │                                                                      │   │
│  │  ou: ρ̂_k = autocorrelation d'ordre k                                │   │
│  │      m = nombre de lags testes                                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  Sous H₀ (pas d'autocorrelation): Q(m) ~ χ²(m)                              │
│                                                                              │
│  APPLICATION AUX RENDEMENTS:                                                 │
│  • Test sur r_t: Faible autocorrelation (efficience du marche)             │
│  • Test sur r_t²: Forte autocorrelation (volatility clustering)            │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 7. DETECTION DES REGIMES {#7-detection-regimes}

## 7.1 Calcul de la Volatilite Realisee

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     VOLATILITE REALISEE                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  FORMULE (fenetre glissante de 21 jours):                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │            ┌─────────────────────────┐                               │   │
│  │            │  1   20                 │                               │   │
│  │  σ_t^21 = │ ─── ∑   r²_{t-i}        │                               │   │
│  │           √│  21  i=0               │                               │   │
│  │            └─────────────────────────┘                               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  POURQUOI 21 JOURS?                                                         │
│  • 21 jours de trading ≈ 1 mois calendaire                                  │
│  • Compromis entre reactivite et stabilite                                  │
│  • Standard de l'industrie financiere                                       │
│                                                                              │
│  CLASSIFICATION DES REGIMES:                                                 │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  Regime_t = │ 1  si σ_t^21 > median(σ^21)  → HAUTE VOLATILITE      │   │
│  │             │ 0  sinon                      → BASSE VOLATILITE      │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  DISTRIBUTION DES REGIMES (typique):                                        │
│  • Regime 0 (calme): ~65-70% du temps                                       │
│  • Regime 1 (turbulent): ~30-35% du temps                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 7.2 Detection des Ruptures Structurelles (PELT)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│               ALGORITHME PELT (Pruned Exact Linear Time)                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  OBJECTIF: Identifier les points de changement dans la serie                │
│                                                                              │
│  PRINCIPE:                                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Minimiser: ∑ [C(y_{τ_i+1:τ_{i+1}})] + β × (nombre de ruptures)    │   │
│  │                                                                      │   │
│  │  ou: C() = fonction de cout (variance du segment)                    │   │
│  │      β = penalite pour chaque rupture                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  RUPTURES DETECTEES (exemple):                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  2003────2007────2008────2009────2010────2019────2020────2024       │   │
│  │       │         │    │         │              │    │                │   │
│  │       ▼         ▼    ▼         ▼              ▼    ▼                │   │
│  │    Debut     Debut  Fin     Debut          Debut  Fin               │   │
│  │    calme     crise  crise   crise EU       COVID  COVID             │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  BIBLIOTHEQUE: ruptures (Python)                                            │
│  CODE:                                                                       │
│  algo = rpt.Pelt(model="rbf").fit(returns)                                  │
│  change_points = algo.predict(pen=10)                                       │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 8. MODELES DE PREDICTION - ARCHITECTURES DETAILLEES {#8-modeles}

## 8.1 SARIMAX

### 8.1.1 Architecture et Configurations

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MODELE SARIMAX                                     │
│            Seasonal AutoRegressive Integrated Moving Average                 │
│                       with eXogenous variables                               │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  EQUATION GENERALE:                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                   p                  q                               │   │
│  │  y_t = c + ∑ φᵢy_{t-i} + ε_t + ∑ θⱼε_{t-j}                         │   │
│  │                  i=1                j=1                              │   │
│  │                                                                      │   │
│  │  ou:  p = ordre AR (AutoRegressif)                                   │   │
│  │        q = ordre MA (Moving Average)                                 │   │
│  │        φᵢ = coefficients AR                                          │   │
│  │        θⱼ = coefficients MA                                          │   │
│  │        c = constante                                                 │   │
│  │        ε_t = bruit blanc                                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS TESTEES:                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  SARIMAX_1: (1,0,1)                                                  │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  y_t = c + φ₁y_{t-1} + ε_t + θ₁ε_{t-1}                      │    │   │
│  │  │                                                              │    │   │
│  │  │  • 1 lag AR: capture dependance immediate                    │    │   │
│  │  │  • 1 lag MA: corrige erreur precedente                       │    │   │
│  │  │  • Parametres: 3 (c, φ₁, θ₁)                                 │    │   │
│  │  │  • Avantage: Simplicite, rapidite                            │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  │  SARIMAX_2: (2,0,2)                                                  │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  y_t = c + φ₁y_{t-1} + φ₂y_{t-2} + ε_t + θ₁ε_{t-1}         │    │   │
│  │  │              + θ₂ε_{t-2}                                     │    │   │
│  │  │                                                              │    │   │
│  │  │  • 2 lags AR: capture dynamique plus riche                   │    │   │
│  │  │  • 2 lags MA: meilleure correction des erreurs               │    │   │
│  │  │  • Parametres: 5 (c, φ₁, φ₂, θ₁, θ₂)                        │    │   │
│  │  │  • Avantage: Equilibre complexite/performance                │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  │  SARIMAX_3: (3,0,3)                                                  │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  y_t = c + φ₁y_{t-1} + φ₂y_{t-2} + φ₃y_{t-3} + ε_t         │    │   │
│  │  │              + θ₁ε_{t-1} + θ₂ε_{t-2} + θ₃ε_{t-3}           │    │   │
│  │  │                                                              │    │   │
│  │  │  • 3 lags: capture patterns jusqu'a 3 jours                  │    │   │
│  │  │  • Parametres: 7 (c, φ₁, φ₂, φ₃, θ₁, θ₂, θ₃)               │    │   │
│  │  │  • Risque: Surapprentissage potentiel                        │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  SELECTION DU MODELE:                                                        │
│  • Critere AIC (Akaike Information Criterion)                               │
│  • AIC = 2k - 2ln(L) ou k = nb parametres, L = vraisemblance               │
│  • Modele optimal: celui minimisant l'AIC                                   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.2 LSTM (Long Short-Term Memory)

### 8.2.1 Architecture Detaillee

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           MODELE LSTM                                        │
│                    Long Short-Term Memory                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ARCHITECTURE D'UNE CELLULE LSTM:                                           │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │          ┌──────────────── C_{t-1} ────────────────┐                │   │
│  │          │                                          │                │   │
│  │          │    ┌───┐                    ┌───┐       │                │   │
│  │          ├───▶│ × │◀── f_t    i_t ───▶│ × │◀──┐   │                │   │
│  │          │    └─┬─┘                    └─┬─┘   │   │                │   │
│  │          │      │                        │     │   │                │   │
│  │          │      └─────────┬──────────────┘     │   │                │   │
│  │          │                │                    │   │                │   │
│  │          │                ▼                    │   │                │   │
│  │          │    ┌───────────────────────────┐   │   │                │   │
│  │          │    │           +               │   │   │                │   │
│  │          │    └───────────┬───────────────┘   │   │                │   │
│  │          │                │                    │   │                │   │
│  │          │                ▼                    │   │                │   │
│  │          │         C_t ───┼──────────────────▶│   │                │   │
│  │          │                │                    │   │                │   │
│  │          │          ┌─────┴─────┐              │   │                │   │
│  │          │          │   tanh    │              │   │                │   │
│  │          │          └─────┬─────┘              │   │                │   │
│  │          │                │                    │   │                │   │
│  │          │          ┌─────┴─────┐              │   │                │   │
│  │          │    o_t ─▶│     ×     │───────────▶ h_t                  │   │
│  │          │          └───────────┘                                   │   │
│  │          │                                                          │   │
│  │  h_{t-1}─┴─────────────────────────────────────────────────────────│   │
│  │          │                                                          │   │
│  │          │  ┌─────────────────────────────────────────────────┐    │   │
│  │          └─▶│  σ   σ   tanh   σ  │ ◀─── x_t (input)           │    │   │
│  │             │ f_t i_t  C̃_t   o_t │                            │    │   │
│  │             └─────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  EQUATIONS DES PORTES:                                                       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  Forget Gate:  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)                  │   │
│  │  Input Gate:   i_t = σ(W_i · [h_{t-1}, x_t] + b_i)                  │   │
│  │  Candidate:    C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)              │   │
│  │  Cell State:   C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t                     │   │
│  │  Output Gate:  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)                  │   │
│  │  Hidden:       h_t = o_t ⊙ tanh(C_t)                                │   │
│  │                                                                      │   │
│  │  ou: σ = sigmoide, ⊙ = produit Hadamard                             │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS TESTEES:                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  LSTM_1: [32 neurones]                                               │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  Input (60,1) → LSTM(32) → Dropout(0.2) → Dense(1)          │    │   │
│  │  │                                                              │    │   │
│  │  │  Parametres: 4×(32×1 + 32×32 + 32) + 33 = 4,513             │    │   │
│  │  │  Avantage: Rapide, risque faible de surapprentissage        │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  │  LSTM_2: [50, 25 neurones]                                           │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  Input → LSTM(50,return_seq) → Dropout → LSTM(25) →         │    │   │
│  │  │          Dropout → Dense(1)                                  │    │   │
│  │  │                                                              │    │   │
│  │  │  Parametres: ~13,000                                         │    │   │
│  │  │  Avantage: Capture hierarchique des patterns                 │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  │  LSTM_3: [64, 32 neurones]                                           │   │
│  │  ┌─────────────────────────────────────────────────────────────┐    │   │
│  │  │  Input → LSTM(64,return_seq) → Dropout → LSTM(32) →         │    │   │
│  │  │          Dropout → Dense(1)                                  │    │   │
│  │  │                                                              │    │   │
│  │  │  Parametres: ~25,000                                         │    │   │
│  │  │  Avantage: Plus grande capacite de representation           │    │   │
│  │  └─────────────────────────────────────────────────────────────┘    │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  HYPERPARAMETRES COMMUNS:                                                   │
│  • Sequence length: 60 jours (~3 mois de trading)                           │
│  • Dropout: 0.2 (20%)                                                       │
│  • Epochs: 100 (avec early stopping)                                        │
│  • Batch size: 32                                                           │
│  • Optimizer: Adam                                                          │
│  • Loss: MSE (Mean Squared Error)                                           │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.3 ANN-LM (Levenberg-Marquardt)

### 8.3.1 Architecture et Algorithme

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          MODELE ANN-LM                                       │
│           Artificial Neural Network - Levenberg-Marquardt                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ARCHITECTURE MLP (Multi-Layer Perceptron):                                 │
│                                                                              │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │    INPUT          HIDDEN LAYER(S)              OUTPUT                │   │
│  │                                                                      │   │
│  │    x₁  ○─────────╲                                                   │   │
│  │                   ╲                                                  │   │
│  │    x₂  ○───────────○  h₁                                            │   │
│  │                   ╱╲                 ╲                               │   │
│  │    x₃  ○─────────╱  ╲                 ╲                              │   │
│  │                      ○  h₂ ────────────○  ŷ                         │   │
│  │    ...              ╱                 ╱                              │   │
│  │                    ╱                 ╱                               │   │
│  │    x₁₀ ○──────────○  h₃            ╱                                │   │
│  │                                                                      │   │
│  │  (10 lags)       (tanh)         (lineaire)                          │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ALGORITHME DE LEVENBERG-MARQUARDT:                                         │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  MISE A JOUR DES POIDS:                                              │   │
│  │                                                                      │   │
│  │  Δw = -(J^T J + μI)^{-1} J^T e                                      │   │
│  │                                                                      │   │
│  │  ou: J = Matrice Jacobienne (∂eᵢ/∂wⱼ)                               │   │
│  │      e = Vecteur d'erreurs                                           │   │
│  │      μ = Parametre d'amortissement                                   │   │
│  │      I = Matrice identite                                            │   │
│  │                                                                      │   │
│  │  COMPORTEMENT ADAPTATIF:                                             │   │
│  │  ┌───────────────────────────────────────────────────────────┐      │   │
│  │  │  Si erreur diminue: μ = μ/ν  → Gauss-Newton (rapide)     │      │   │
│  │  │  Si erreur augmente: μ = μ×ν → Gradient descent (stable) │      │   │
│  │  │                                                           │      │   │
│  │  │  Typiquement: ν = 10                                      │      │   │
│  │  └───────────────────────────────────────────────────────────┘      │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS TESTEES:                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  ANN_LM_1: [16]         10 → 16 → 1     Parametres: 177             │   │
│  │  ANN_LM_2: [32, 16]     10 → 32 → 16 → 1   Parametres: 881          │   │
│  │  ANN_LM_3: [64, 32]     10 → 64 → 32 → 1   Parametres: 2,817        │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  AVANTAGES DE LM:                                                           │
│  • Convergence 10-100x plus rapide que backpropagation                      │
│  • Pas de learning rate a tuner (adaptatif)                                 │
│  • Bonne performance sur reseaux de taille moderee                          │
│                                                                              │
│  INCONVENIENTS:                                                              │
│  • Necessite stockage de la Jacobienne (memoire O(N×M))                     │
│  • Limite aux reseaux < ~1000 poids                                         │
│  • Sensible a l'initialisation                                              │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.4 ANN-BR (Bayesian Regularization)

### 8.4.1 Architecture et Principe

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          MODELE ANN-BR                                       │
│           Artificial Neural Network - Bayesian Regularization                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PRINCIPE: Ajouter une penalite sur les poids pour eviter surapprentissage  │
│                                                                              │
│  FONCTION OBJECTIF:                                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  F(w) = β × E_D(w) + α × E_W(w)                                     │   │
│  │                                                                      │   │
│  │  ou:                                                                 │   │
│  │        1   N                                                         │   │
│  │  E_D = ─ × ∑ (yᵢ - ŷᵢ)²     (Erreur sur les donnees)               │   │
│  │        2  i=1                                                        │   │
│  │                                                                      │   │
│  │        1   M                                                         │   │
│  │  E_W = ─ × ∑ wⱼ²            (Regularisation L2 des poids)           │   │
│  │        2  j=1                                                        │   │
│  │                                                                      │   │
│  │  α = hyperparametre de regularisation                                │   │
│  │  β = hyperparametre de precision des donnees                         │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  INTERPRETATION BAYESIENNE:                                                  │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  • E_W correspond a un prior gaussien: p(w) ∝ exp(-α×E_W)           │   │
│  │  • E_D correspond a la vraisemblance: p(D|w) ∝ exp(-β×E_D)          │   │
│  │  • Minimiser F ⟺ Maximiser p(w|D) (MAP estimation)                  │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  MISE A JOUR DES HYPERPARAMETRES:                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  Nombre effectif de parametres:                                      │   │
│  │  γ = M - 2α × tr(H⁻¹)                                               │   │
│  │                                                                      │   │
│  │  Mise a jour:                                                        │   │
│  │  α_new = γ / (2 × E_W(w*))                                          │   │
│  │  β_new = (N - γ) / (2 × E_D(w*))                                    │   │
│  │                                                                      │   │
│  │  ou H = Matrice Hessienne approximee                                 │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS TESTEES:                                                     │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  ANN_BR_1: [16]       Dropout: 0.1    α_init: 1.0                   │   │
│  │  ANN_BR_2: [32, 16]   Dropout: 0.1    α_init: 1.0                   │   │
│  │  ANN_BR_3: [64, 32]   Dropout: 0.15   α_init: 1.0                   │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  AVANTAGES:                                                                  │
│  • Regularisation automatique (pas de tuning manuel de lambda)              │
│  • Bonne generalisation                                                      │
│  • Estimation de l'incertitude possible                                     │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.5 Modele Hybride ARIMA-ANN

### 8.5.1 Architecture en Cascade

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      MODELE HYBRIDE ARIMA-ANN                                │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PRINCIPE: Decomposition lineaire/non-lineaire                              │
│                                                                              │
│  y_t = L_t + N_t + ε_t                                                      │
│                                                                              │
│  ou: L_t = composante lineaire (ARIMA)                                      │
│      N_t = composante non-lineaire (ANN)                                    │
│                                                                              │
│  PIPELINE:                                                                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  ETAPE 1: ARIMA                                                      │   │
│  │  ┌───────────────────────────────────────────────────────────────┐  │   │
│  │  │                                                               │  │   │
│  │  │  y_t ──────▶ ARIMA(p,0,q) ──────▶ L̂_t (prediction lineaire) │  │   │
│  │  │                   │                                           │  │   │
│  │  │                   ▼                                           │  │   │
│  │  │             Residus: e_t = y_t - L̂_t                         │  │   │
│  │  │                                                               │  │   │
│  │  └───────────────────────────────────────────────────────────────┘  │   │
│  │                            │                                         │   │
│  │                            ▼                                         │   │
│  │  ETAPE 2: ANN sur residus                                           │   │
│  │  ┌───────────────────────────────────────────────────────────────┐  │   │
│  │  │                                                               │  │   │
│  │  │  Features:                                                    │  │   │
│  │  │  • e_{t-1}, e_{t-2}, ..., e_{t-5}  (residus retardes)        │  │   │
│  │  │  • r_{t-1}, r_{t-2}, ..., r_{t-5}  (returns retardes)        │  │   │
│  │  │  • σ_t^5, σ_t^{21}                  (volatilites)            │  │   │
│  │  │                                                               │  │   │
│  │  │  ──────▶ ANN ──────▶ N̂_t (prediction non-lineaire)          │  │   │
│  │  │                                                               │  │   │
│  │  └───────────────────────────────────────────────────────────────┘  │   │
│  │                            │                                         │   │
│  │                            ▼                                         │   │
│  │  ETAPE 3: Combinaison                                               │   │
│  │  ┌───────────────────────────────────────────────────────────────┐  │   │
│  │  │                                                               │  │   │
│  │  │         ŷ_t = L̂_t + N̂_t                                     │  │   │
│  │  │                                                               │  │   │
│  │  └───────────────────────────────────────────────────────────────┘  │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Hybrid_1: ARIMA(2,0,2) + ANN[16]                                   │   │
│  │  Hybrid_2: ARIMA(2,0,2) + ANN[32,16]                                │   │
│  │  Hybrid_3: ARIMA(3,0,3) + ANN[64,32]                                │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 8.6 Modele Regime-Hybrid

### 8.6.1 Architecture Adaptative

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       MODELE REGIME-HYBRID                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  PRINCIPE: Integrer l'information de regime de volatilite comme feature     │
│                                                                              │
│  FEATURES UTILISEES (15 au total):                                          │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │  LAGS DES RENDEMENTS (10 features):                                  │   │
│  │  • r_{t-1}, r_{t-2}, ..., r_{t-10}                                  │   │
│  │                                                                      │   │
│  │  FEATURES DE VOLATILITE (5 features):                                │   │
│  │  • σ_t^{21}          : Volatilite realisee 21 jours                 │   │
│  │  • Δσ_t              : Changement de volatilite                      │   │
│  │  • Regime_t          : Indicateur haute/basse volatilite (0/1)      │   │
│  │  • σ_t^5 / σ_t^{63}  : Ratio volatilite court/long terme           │   │
│  │  • Trend_5d          : Somme des 5 derniers rendements              │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ARCHITECTURE:                                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                                                                      │   │
│  │                     15 Features                                      │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │              ┌─────────────────────┐                                 │   │
│  │              │   Normalisation     │                                 │   │
│  │              │    (MinMaxScaler)   │                                 │   │
│  │              └──────────┬──────────┘                                 │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │              ┌─────────────────────┐                                 │   │
│  │              │   Dense Layer 1     │                                 │   │
│  │              │   (32/64 neurons)   │                                 │   │
│  │              │   Activation: tanh  │                                 │   │
│  │              └──────────┬──────────┘                                 │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │              ┌─────────────────────┐                                 │   │
│  │              │     Dropout 0.2     │                                 │   │
│  │              └──────────┬──────────┘                                 │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │              ┌─────────────────────┐                                 │   │
│  │              │   Dense Layer 2     │  (optionnel selon config)      │   │
│  │              │   (16/32 neurons)   │                                 │   │
│  │              │   Activation: tanh  │                                 │   │
│  │              └──────────┬──────────┘                                 │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │              ┌─────────────────────┐                                 │   │
│  │              │   Output Layer      │                                 │   │
│  │              │   (1 neuron)        │                                 │   │
│  │              │   Activation: linear│                                 │   │
│  │              └──────────┬──────────┘                                 │   │
│  │                         │                                            │   │
│  │                         ▼                                            │   │
│  │                      ŷ_t                                             │   │
│  │                                                                      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  CONFIGURATIONS:                                                             │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Regime_1: [32]        15 → 32 → 1                                  │   │
│  │  Regime_2: [32, 16]    15 → 32 → 16 → 1                             │   │
│  │  Regime_3: [64, 32]    15 → 64 → 32 → 1                             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  POURQUOI CE MODELE EST LE MEILLEUR?                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  1. Information de regime explicite: le modele "sait" si le marche │   │
│  │     est en regime calme ou turbulent                                │   │
│  │                                                                      │   │
│  │  2. Features riches: combine lags + volatilite + tendance          │   │
│  │                                                                      │   │
│  │  3. Architecture simple mais suffisante: evite surapprentissage    │   │
│  │                                                                      │   │
│  │  4. Adaptabilite: les poids s'ajustent differemment selon regime   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 9. METRIQUES D'EVALUATION {#9-metriques}

## 9.1 Tableau Recapitulatif des Metriques

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      METRIQUES D'EVALUATION                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  RMSE (Root Mean Square Error)                                      │    │
│  │  ─────────────────────────────                                      │    │
│  │            ┌──────────────────────┐                                 │    │
│  │            │  1   N              │                                 │    │
│  │  RMSE =   │ ─ × ∑ (yᵢ - ŷᵢ)²   │                                 │    │
│  │          √│  N  i=1             │                                 │    │
│  │            └──────────────────────┘                                 │    │
│  │                                                                      │    │
│  │  • Unite: meme que la variable cible (log-returns)                  │    │
│  │  • Sensible aux grandes erreurs (terme quadratique)                 │    │
│  │  • Valeur typique: ~0.010 pour log-returns journaliers              │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  MAE (Mean Absolute Error)                                          │    │
│  │  ────────────────────────────                                       │    │
│  │          1   N                                                       │    │
│  │  MAE = ─── × ∑ |yᵢ - ŷᵢ|                                           │    │
│  │          N  i=1                                                      │    │
│  │                                                                      │    │
│  │  • Unite: meme que la variable cible                                │    │
│  │  • Plus robuste aux outliers que RMSE                               │    │
│  │  • Valeur typique: ~0.007 pour log-returns journaliers              │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  MAPE (Mean Absolute Percentage Error)                              │    │
│  │  ───────────────────────────────────────                            │    │
│  │           100%   N  │ yᵢ - ŷᵢ │                                     │    │
│  │  MAPE = ────── × ∑  │ ─────── │                                     │    │
│  │            N    i=1 │   yᵢ    │                                     │    │
│  │                                                                      │    │
│  │  • Unite: pourcentage                                                │    │
│  │  • Attention: problematique si yᵢ ≈ 0                               │    │
│  │  • Solution: MAPE modifie avec denominateur |yᵢ| + ε                │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  DA (Directional Accuracy)                                          │    │
│  │  ────────────────────────────                                       │    │
│  │          100%   N                                                    │    │
│  │  DA = ────── × ∑  𝟙[sign(yᵢ) = sign(ŷᵢ)]                          │    │
│  │           N    i=1                                                   │    │
│  │                                                                      │    │
│  │  • Unite: pourcentage                                                │    │
│  │  • Mesure capacite a predire la DIRECTION (hausse/baisse)           │    │
│  │  • DA > 50% = meilleur que le hasard                                │    │
│  │  • Critique pour strategies de trading                               │    │
│  │  • Valeur typique: 49-54% pour nos modeles                          │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 10. SCHEMA GLOBAL DE LA METHODOLOGIE {#10-schema-global}

```
╔══════════════════════════════════════════════════════════════════════════════╗
║                                                                               ║
║                    SCHEMA GLOBAL DE LA METHODOLOGIE                           ║
║                                                                               ║
║     Prediction des Indices Boursiers par Reseaux de Neurones Hybrides        ║
║                                                                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║                                                                               ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                         DONNEES BRUTES                                   │ ║
║  │  Yahoo Finance: SP500, DowJones, NASDAQ, TSX, FTSE100, DAX, CAC40,     │ ║
║  │                 FTSEMIB, Nikkei225 (2003-2024)                          │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                       PREPROCESSING                                      │ ║
║  │  • Log-returns: r_t = ln(P_t/P_{t-1})                                   │ ║
║  │  • Gestion NaN (forward fill)                                           │ ║
║  │  • Normalisation MinMax                                                  │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                   ANALYSE EXPLORATOIRE                                   │ ║
║  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │ ║
║  │  │ Moments     │  │ Normalite   │  │ Correlation │  │ Distribution│   │ ║
║  │  │ (μ,σ,S,K)   │  │ Jarque-Bera │  │ Prix/Returns│  │ vs Normal   │   │ ║
║  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘   │ ║
║  │                                                                          │ ║
║  │  Resultats: Skewness < 0, Kurtosis >> 0, Non-normalite                  │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                   TESTS DE STATIONNARITE                                 │ ║
║  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐                 │ ║
║  │  │ Test ADF    │  │ Test KPSS   │  │ Phillips-Perron │                 │ ║
║  │  │ H0: Non-stat│  │ H0: Stat    │  │ Robuste heteroc │                 │ ║
║  │  └─────────────┘  └─────────────┘  └─────────────────┘                 │ ║
║  │                                                                          │ ║
║  │  Resultats: Log-returns STATIONNAIRES (ADF << -2.86)                    │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │              TESTS ARCH ET DETECTION REGIMES                             │ ║
║  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐   │ ║
║  │  │ Test ARCH   │  │ Ljung-Box   │  │ GARCH(1,1)  │  │ Detection   │   │ ║
║  │  │ Engle       │  │ Autocorr    │  │ Volatilite  │  │ Ruptures    │   │ ║
║  │  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘   │ ║
║  │                                                                          │ ║
║  │  Resultats: Volatility clustering confirme, 2 regimes identifies        │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                    DIVISION DES DONNEES                                  │ ║
║  │                                                                          │ ║
║  │  ┌──────────────────────┬─────────────┬─────────────┐                  │ ║
║  │  │   ENTRAINEMENT 70%   │ VALID. 15%  │   TEST 15%  │                  │ ║
║  │  │     ~3850 jours      │  ~825 jours │  ~825 jours │                  │ ║
║  │  │    (2003-2018)       │ (2018-2021) │ (2021-2024) │                  │ ║
║  │  └──────────────────────┴─────────────┴─────────────┘                  │ ║
║  │                                                                          │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                        MODELISATION                                      │ ║
║  │                                                                          │ ║
║  │   ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐          │ ║
║  │   │  SARIMAX  │  │   LSTM    │  │  ANN-LM   │  │  ANN-BR   │          │ ║
║  │   │ (1,0,1)   │  │   [32]    │  │   [16]    │  │   [16]    │          │ ║
║  │   │ (2,0,2)   │  │  [50,25]  │  │  [32,16]  │  │  [32,16]  │          │ ║
║  │   │ (3,0,3)   │  │  [64,32]  │  │  [64,32]  │  │  [64,32]  │          │ ║
║  │   └───────────┘  └───────────┘  └───────────┘  └───────────┘          │ ║
║  │                                                                          │ ║
║  │   ┌─────────────────────────┐  ┌─────────────────────────┐            │ ║
║  │   │    HYBRIDE ARIMA-ANN   │  │     REGIME-HYBRID       │            │ ║
║  │   │ ARIMA(2,0,2)+ANN[16]   │  │   [32] avec features    │            │ ║
║  │   │ ARIMA(2,0,2)+ANN[32,16]│  │   [32,16] volatilite   │            │ ║
║  │   │ ARIMA(3,0,3)+ANN[64,32]│  │   [64,32] + regime     │            │ ║
║  │   └─────────────────────────┘  └─────────────────────────┘            │ ║
║  │                                                                          │ ║
║  │                      TOTAL: 18 SCENARIOS                                │ ║
║  │                                                                          │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                        EVALUATION                                        │ ║
║  │                                                                          │ ║
║  │   ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐          │ ║
║  │   │   RMSE    │  │   MAE     │  │   MAPE    │  │    DA     │          │ ║
║  │   │ Precision │  │ Robuste   │  │   %       │  │ Direction │          │ ║
║  │   └───────────┘  └───────────┘  └───────────┘  └───────────┘          │ ║
║  │                                                                          │ ║
║  └───────────────────────────────┬─────────────────────────────────────────┘ ║
║                                  │                                            ║
║                                  ▼                                            ║
║  ┌─────────────────────────────────────────────────────────────────────────┐ ║
║  │                    RESULTATS PRINCIPAUX                                  │ ║
║  │                                                                          │ ║
║  │   CLASSEMENT PAR RMSE:                                                   │ ║
║  │   1. Regime-Hybrid (32-16)  : RMSE = 0.010042, DA = 53.72%  ← MEILLEUR │ ║
║  │   2. LSTM (32)              : RMSE = 0.010060, DA = 51.07%             │ ║
║  │   3. LSTM (50-50)           : RMSE = 0.010067, DA = 53.43%             │ ║
║  │   4. ARIMA (1,0,1)          : RMSE = 0.010132, DA = 49.11%             │ ║
║  │   5. Hybrid ARIMA-ANN       : RMSE = 0.010134, DA = 49.11%             │ ║
║  │   ...                                                                    │ ║
║  │   14. ANN-LM (16)           : RMSE = 0.066928, DA = 50.17%             │ ║
║  │                                                                          │ ║
║  └─────────────────────────────────────────────────────────────────────────┘ ║
║                                                                               ║
║  ═══════════════════════════════════════════════════════════════════════════ ║
║                                                                               ║
║                         CONCLUSIONS PRINCIPALES                               ║
║                                                                               ║
║  1. Le modele REGIME-HYBRID est le plus performant (RMSE + DA)               ║
║  2. L'integration de l'information de volatilite est cruciale                ║
║  3. Les architectures simples (2 couches) surpassent les complexes           ║
║  4. Les modeles hybrides sequentiels n'apportent pas d'amelioration          ║
║  5. La Directional Accuracy est une metrique critique pour le trading        ║
║                                                                               ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

---

# ANNEXES

## A. Code des Fonctions Principales

### A.1 Calcul des Metriques

```python
def calculate_metrics(y_true, y_pred, model_name):
    """Calculate performance metrics."""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    # Remove NaN
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true, y_pred = y_true[mask], y_pred[mask]

    # RMSE
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    # MAE
    mae = mean_absolute_error(y_true, y_pred)

    # MAPE (modified to handle zeros)
    mape = np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1e-8))) * 100

    # Directional Accuracy
    da = np.mean(np.sign(y_true) == np.sign(y_pred)) * 100

    return {
        'Model': model_name,
        'RMSE': round(rmse, 6),
        'MAE': round(mae, 6),
        'MAPE': round(mape, 2),
        'Dir_Accuracy': round(da, 2)
    }
```

### A.2 Creation des Features pour Regime-Hybrid

```python
def create_regime_features(returns):
    """Create features including regime indicators."""
    features = pd.DataFrame(index=returns.index)

    # Lagged returns (10 lags)
    for i in range(1, 11):
        features[f'lag_{i}'] = returns.shift(i)

    # Volatility features
    rolling_vol = returns.rolling(21).std()
    features['volatility'] = rolling_vol
    features['vol_change'] = rolling_vol.pct_change()

    # Regime indicator (binary)
    vol_median = rolling_vol.median()
    features['high_vol_regime'] = (rolling_vol > vol_median).astype(int)

    # Additional features
    short_vol = returns.rolling(5).std()
    long_vol = returns.rolling(63).std()
    features['vol_ratio'] = short_vol / (long_vol + 1e-8)
    features['trend_5d'] = returns.rolling(5).sum()

    return features
```

---

## B. Tableaux Recapitulatifs

### B.1 Comparaison des Configurations

| Modele | Config | Architecture | Parametres | RMSE | DA |
|--------|--------|--------------|------------|------|-----|
| SARIMAX | 1 | (1,0,1) | 3 | 0.010132 | 49.11% |
| SARIMAX | 2 | (2,0,2) | 5 | 0.010135 | 49.00% |
| SARIMAX | 3 | (3,0,3) | 7 | 0.010140 | 49.67% |
| LSTM | 1 | [32] | ~4,500 | 0.010060 | 51.07% |
| LSTM | 2 | [50,25] | ~13,000 | 0.010067 | 53.43% |
| LSTM | 3 | [64,32] | ~25,000 | 0.010069 | 53.09% |
| ANN-LM | 1 | [16] | 177 | 0.066928 | 50.17% |
| ANN-LM | 2 | [32,16] | 881 | 0.061540 | 51.28% |
| ANN-LM | 3 | [64,32] | 2,817 | 0.011342 | 48.94% |
| ANN-BR | 1 | [16] | 177 | - | - |
| ANN-BR | 2 | [32,16] | 881 | - | - |
| ANN-BR | 3 | [64,32] | 2,817 | - | - |
| Hybrid | 1 | ARIMA+[16] | ~200 | 0.010142 | 48.11% |
| Hybrid | 2 | ARIMA+[32,16] | ~900 | 0.010134 | 49.11% |
| Hybrid | 3 | ARIMA+[64,32] | ~2,900 | - | - |
| Regime | 1 | [32] | ~550 | 0.010042 | **53.72%** |
| Regime | 2 | [32,16] | ~1,100 | 0.010080 | 53.15% |
| Regime | 3 | [64,32] | ~3,200 | 0.010072 | 52.82% |

---

*Rapport genere pour le memoire de Master - Prediction des Indices Boursiers par Reseaux de Neurones Hybrides*
