# JUSTIFICATION DES CHOIX METHODOLOGIQUES
## Prediction des Prix de Cloture par Reseaux de Neurones Hybrides

---

# TABLE DES MATIERES

1. [Introduction et Objectifs](#1-introduction)
2. [Pourquoi Predire le Closing Price](#2-closing-price)
3. [Choix des Donnees](#3-choix-donnees)
4. [Transformation et Normalisation](#4-normalisation)
5. [Tests de Stationnarite](#5-stationnarite)
6. [Analyse de la Distribution](#6-distribution)
7. [Tests ARCH et Modele GARCH](#7-arch-tests)
8. [Selection de Variables - Methode de Gately](#8-gately)
9. [Detection des Regimes - Markov Switching et Bai-Perron](#9-regimes)
10. [Choix des Modeles de Prediction](#10-modeles)
11. [Choix des Architectures (1, 2, 3 couches)](#11-architectures)
12. [Choix des Taux de Dropout](#12-dropout)
13. [Metriques d'Evaluation](#13-metriques)
14. [Visualisation avec Periodes de Crise](#14-visualisation)

---

# 1. INTRODUCTION ET OBJECTIFS {#1-introduction}

## 1.1 Problematique

La prediction des prix boursiers est un defi majeur en finance quantitative car :
- Les marches sont supposes "efficients" (hypothese EMH de Fama, 1970)
- Les series temporelles financieres presentent des caracteristiques particulieres (non-normalite, heteroscedasticite, regimes)
- Les relations entre variables peuvent etre non-lineaires et variantes dans le temps
- Les periodes de crise introduisent des changements structurels

## 1.2 Questions de Recherche

1. **Les modeles non-lineaires surpassent-ils les modeles lineaires ?**
   - Hypothese : Les reseaux de neurones capturent des patterns que ARIMA ne peut pas
   - Mesure : Comparaison RMSE et DA entre SARIMAX et ANN/LSTM

2. **L'information de regime de volatilite ameliore-t-elle les predictions ?**
   - Hypothese : Connaitre l'etat du marche (calme/turbulent) aide a predire
   - Mesure : Comparaison Regime-Hybrid vs autres modeles

3. **Quelle profondeur de reseau est optimale (1, 2 ou 3 couches) ?**
   - Hypothese : Plus de couches = plus de capacite mais risque de surapprentissage
   - Mesure : Systematique sur toutes les architectures

4. **Quel taux de dropout equilibre performance et generalisation ?**
   - Hypothese : Dropout optimal depend de la complexite du modele
   - Mesure : Test de 0.1, 0.2, 0.3 sur chaque architecture

5. **Les modeles sont-ils robustes en periodes de crise ?**
   - Hypothese : Les modeles adaptatifs (Regime-Hybrid) resistent mieux
   - Mesure : RMSE decompose par periode (normal vs crise)

## 1.3 Approche : Scenarios Systematiques

Notre approche teste **18+ scenarios** (6 familles x 3 architectures) pour repondre a ces questions de maniere systematique et reproductible.

---

# 2. POURQUOI PREDIRE LE CLOSING PRICE {#2-closing-price}

## 2.1 Le Choix Fondamental : Prix vs Rendements

**Question centrale :** Faut-il predire le prix de cloture (P_t) ou les rendements (r_t) ?

### Arguments pour les Log-Returns (approche traditionnelle)

| Argument | Explication |
|----------|-------------|
| Stationnarite | Les log-returns sont stationnaires, les prix ne le sont pas |
| Comparabilite | Les rendements sont comparables entre actifs |
| Theorie financiere | Les modeles theoriques (CAPM, APT) utilisent les rendements |

### Arguments pour le Closing Price (notre choix)

| Argument | Explication | Importance |
|----------|-------------|------------|
| **Interpretabilite** | "Le prix prevu est $4,500" vs "Le rendement prevu est 0.0003" | Critique pour les investisseurs |
| **Actionnable** | Les ordres de marche sont en prix, pas en rendements | Utilite pratique |
| **Metriques claires** | RMSE en $ est intuitive ($50 d'erreur moyenne) | Communication |
| **NAV des fonds** | Les valeurs liquidatives sont calculees sur les prix de cloture | Standard industriel |
| **Ordres MOC** | Market-On-Close orders sont tres utilises | Trading reel |

## 2.2 Resolution du Probleme de Non-Stationnarite

**Probleme :** Les prix sont non-stationnaires (tendance, variance non constante)

**Solution adoptee :**

```python
# 1. Normalisation Min-Max sur l'ensemble d'ENTRAINEMENT uniquement
scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_prices)  # Fit sur train SEULEMENT

# 2. Transformation de toutes les donnees
prices_normalized = scaler.transform(all_prices)

# 3. Prediction en valeurs normalisees (entre 0 et 1)
# 4. Inverse transform pour obtenir les prix en USD
predictions_usd = scaler.inverse_transform(predictions_normalized)
```

**Pourquoi ca fonctionne :**
- La normalisation "stationne" les donnees pour l'entrainement
- L'inverse transform preserve la semantique des prix
- Pas de data leakage car scaler ajuste uniquement sur train

## 2.3 Comparaison des Metriques

| Metrique | Pour Log-Returns | Pour Closing Price |
|----------|------------------|-------------------|
| RMSE | 0.0101 (sans unite claire) | **$45.23** (interpretable) |
| MAE | 0.0071 (abstract) | **$31.15** (actionnable) |
| Interpretation | "Erreur de 1% de rendement" | **"Erreur de $45 en moyenne"** |

## 2.4 Calcul de la Direction a partir des Prix

La Direction Accuracy (DA) est calculee ainsi :

```python
def calculate_directional_accuracy(y_true, y_pred):
    """
    Calcule la precision directionnelle a partir des prix.

    La direction predite est comparee a la direction reelle :
    - Direction reelle : signe de (P_t - P_{t-1})
    - Direction predite : signe de (P_pred_t - P_{t-1})

    Note: On compare P_pred_t avec le prix REEL precedent P_{t-1},
    pas avec la prediction precedente.
    """
    actual_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(y_pred[1:] - y_true[:-1])
    return np.mean(actual_direction == pred_direction) * 100
```

---

# 3. CHOIX DES DONNEES {#3-choix-donnees}

## 3.1 Pourquoi 9 Indices Boursiers ?

| Indice | Pays | Justification du Choix | Specificite |
|--------|------|------------------------|-------------|
| **S&P 500** | USA | Reference mondiale, proxy du marche global | Large-cap diversifie |
| **Dow Jones** | USA | Indice historique, 30 blue chips industrielles | Price-weighted |
| **NASDAQ** | USA | Secteur technologique, forte volatilite | Growth stocks |
| **TSX** | Canada | Exposition aux matieres premieres | Ressources naturelles |
| **FTSE 100** | UK | Place financiere majeure, Brexit | Services financiers |
| **DAX** | Allemagne | Locomotive economique europeenne | Industrie export |
| **CAC 40** | France | Economie diversifiee, multinationales | Luxe, energie |
| **FTSE MIB** | Italie | Economie peripherique europeenne, dette elevee | Sensible aux crises |
| **Nikkei 225** | Japon | Marche asiatique, decorrelation potentielle | Fuseau horaire different |

**Raison principale :** Ces indices representent les principales economies mondiales (G7 + USA) et permettent de capturer :
- Les effets de contagion financiere
- Les correlations cross-market
- L'information avancee (ex: Nikkei ouvre avant les marches occidentaux)

## 3.2 Pourquoi la Periode 2003-2025 ?

| Sous-periode | Dates | Caracteristique | Observations |
|--------------|-------|-----------------|--------------|
| Post-bulle internet | 2003-2007 | Croissance stable | ~1,250 |
| **Crise financiere** | 2007-2009 | Effondrement systemique | ~500 |
| **Crise dette europeenne** | 2010-2012 | Instabilite zone euro | ~750 |
| Marche haussier | 2013-2019 | Expansion prolongee | ~1,750 |
| **Pandemie COVID-19** | 2020 | Choc exogene sans precedent | ~250 |
| Post-COVID | 2021-2025 | Inflation + guerre Ukraine | ~1,250 |

**Justification :** Cette periode de **22+ ans** couvre :
- **4 periodes de crise majeures** identifiees formellement
- **Plusieurs cycles economiques complets**
- **Suffisamment de donnees** (~5,750 observations par indice) pour l'entrainement des reseaux profonds

## 3.3 Taille des Donnees et Implications

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                      TAILLE DES DONNEES                                      │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Observations totales par indice : ~5,750 jours de trading                  │
│                                                                              │
│  Division temporelle :                                                       │
│  ┌────────────────────────────────────────────────────────────────────────┐│
│  │  TRAIN (70%)        │  VALIDATION (15%)  │  TEST (15%)                 ││
│  │  ~4,025 obs         │  ~862 obs          │  ~862 obs                   ││
│  │  2003 → 2018        │  2018 → 2021       │  2021 → 2025                ││
│  └────────────────────────────────────────────────────────────────────────┘│
│                                                                              │
│  Implications :                                                              │
│  • Train inclut : Crise 2008, Crise Euro 2010-12                           │
│  • Test inclut : COVID-19, Incertitude 2022                                │
│  • Le modele est teste sur des crises DIFFERENTES de celles du train       │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# 4. TRANSFORMATION ET NORMALISATION {#4-normalisation}

## 4.1 Normalisation Min-Max pour les Prix

### Pourquoi Min-Max et pas StandardScaler ?

| Methode | Formule | Avantages | Inconvenients |
|---------|---------|-----------|---------------|
| **Min-Max** | $(x - x_{min}) / (x_{max} - x_{min})$ | Borne [0,1], preserve la forme | Sensible aux outliers |
| StandardScaler | $(x - \mu) / \sigma$ | Robuste aux outliers | Pas de bornes fixes |

**Choix : Min-Max** car :
1. Les activations tanh/sigmoid fonctionnent mieux avec [0,1]
2. Les prix ont des bornes naturelles (pas de prix negatif)
3. L'inverse transform est simple et exact

### Implementation Critique

```python
from sklearn.preprocessing import MinMaxScaler

# CRITIQUE : Ajustement sur TRAIN uniquement
train_prices = target_prices[:split_idx]
test_prices = target_prices[split_idx:]

scaler = MinMaxScaler(feature_range=(0, 1))
scaler.fit(train_prices.values.reshape(-1, 1))  # FIT sur TRAIN seulement

# Transformation
train_normalized = scaler.transform(train_prices.values.reshape(-1, 1))
test_normalized = scaler.transform(test_prices.values.reshape(-1, 1))

# ATTENTION : Les prix de test peuvent sortir de [0,1] si ils depassent
# le range du train (c'est normal et attendu pour des prix croissants)
```

### Gestion des Prix Hors Range

```python
def inverse_transform_safe(normalized, price_min, price_max):
    """
    Inverse transform qui gere les valeurs hors [0,1].

    Si le modele predit une valeur > 1, cela signifie un prix
    superieur au max du train (normal pour une tendance haussiere).
    """
    return normalized * (price_max - price_min) + price_min
```

## 4.2 Log-Returns pour l'Analyse (pas pour la prediction)

Les log-returns sont utilises **uniquement** pour :
- Tests de stationnarite (ADF, KPSS, PP)
- Tests ARCH et modelisation GARCH
- Analyse de la distribution (skewness, kurtosis)
- Detection des regimes de volatilite

**Ils ne sont PAS utilises comme cible de prediction.**

```python
# Log-returns pour l'analyse statistique
log_returns = np.log(closing_prices / closing_prices.shift(1)).dropna()

# Verification de stationnarite sur les returns
assert is_stationary(log_returns), "Returns should be stationary"

# Mais la cible de prediction reste le prix !
target = closing_prices  # PAS log_returns
```

---

# 5. TESTS DE STATIONNARITE {#5-stationnarite}

## 5.1 Pourquoi Tester la Stationnarite ?

**Prerequis fondamental :** La plupart des modeles de series temporelles supposent que les donnees sont stationnaires ou peuvent etre rendues stationnaires.

Une serie stationnaire a :
- **Moyenne constante** : $E[y_t] = \mu$ pour tout $t$
- **Variance constante** : $Var(y_t) = \sigma^2$ pour tout $t$
- **Autocovariance dependant seulement du lag** : $Cov(y_t, y_{t-k})$ depend de $k$, pas de $t$

## 5.2 Pourquoi Trois Tests (ADF, KPSS, PP) ?

### Test ADF (Augmented Dickey-Fuller)
- **Hypotheses** : $H_0$ : Non stationnaire, $H_1$ : Stationnaire
- **Limite** : Faible puissance contre alternatives proches de la racine unitaire
- **Quand utiliser** : Premier test de screening

### Test KPSS
- **Hypotheses** : $H_0$ : Stationnaire, $H_1$ : Non stationnaire
- **Avantage** : Hypotheses inversees par rapport a ADF (complementarite)
- **Quand utiliser** : Confirmation du resultat ADF

### Test Phillips-Perron
- **Avantage** : Robuste a l'heteroscedasticite et l'autocorrelation des residus
- **Methode** : Correction non-parametrique
- **Quand utiliser** : Quand les residus sont heteroscedastiques (ce qui est le cas en finance)

### Tableau de Decision Robuste

| ADF | KPSS | PP | Conclusion | Action |
|-----|------|-----|------------|--------|
| Rejette $H_0$ | Ne rejette pas | Rejette $H_0$ | **STATIONNAIRE** | Utiliser directement |
| Ne rejette pas | Rejette $H_0$ | Ne rejette pas | **NON STATIONNAIRE** | Differencier ou normaliser |
| Mixte | Mixte | Mixte | **Incertain** | Analyse supplementaire |

**Nos resultats :**
- **Prix** : Les trois tests indiquent non-stationnarite → Normalisation Min-Max
- **Log-returns** : Les trois tests confirment la stationnarite → OK pour analyse

---

# 6. ANALYSE DE LA DISTRIBUTION {#6-distribution}

## 6.1 Pourquoi Analyser Skewness et Kurtosis ?

### Skewness (Asymetrie)

**Formule :**
$$S = E\left[\left(\frac{X - \mu}{\sigma}\right)^3\right]$$

**Interpretation pour les marches financiers :**
- $S < 0$ (skewness negatif) : Les baisses sont plus severes que les hausses
- C'est le phenomene du "**escalier vers le haut, ascenseur vers le bas**"

**Valeurs typiques observees :**

| Indice | Skewness | Interpretation |
|--------|----------|----------------|
| S&P 500 | -0.25 | Moderement asymetrique |
| NASDAQ | -0.18 | Moins asymetrique (tech) |
| Nikkei 225 | -0.35 | Plus asymetrique (crises 90s) |
| FTSE MIB | -0.42 | Tres asymetrique (dette) |

### Kurtosis (Aplatissement)

**Formule (exces de kurtosis) :**
$$K = E\left[\left(\frac{X - \mu}{\sigma}\right)^4\right] - 3$$

**Interpretation :**
- $K > 0$ (leptokurtique) : Queues de distribution epaisses ("fat tails")
- Plus d'evenements extremes que prevu par la loi normale
- **Implication** : La VaR basee sur la normale **sous-estime le risque**

**Valeurs typiques :**

| Indice | Kurtosis (exces) | Rapport vs Normale |
|--------|------------------|-------------------|
| S&P 500 | 12.5 | 4x plus de fat tails |
| NASDAQ | 10.2 | 3.4x plus de fat tails |
| DAX | 8.7 | 2.9x plus de fat tails |

## 6.2 Pourquoi le Test de Jarque-Bera ?

**Formule :**
$$JB = \frac{T}{6}\left(S^2 + \frac{K^2}{4}\right)$$

**Objectif :** Tester formellement si les donnees suivent une distribution normale

**Resultat typique pour les marches :** $JB >> 5.99$ (seuil a 5%)

**Implication majeure :** La **non-normalite** justifie :
1. L'utilisation de modeles non-lineaires (reseaux de neurones)
2. L'utilisation du modele GARCH pour la volatilite
3. La prudence avec les metriques supposant la normalite

---

# 7. TESTS ARCH ET MODELE GARCH {#7-arch-tests}

## 7.1 Qu'est-ce que le Volatility Clustering ?

**Definition :** "Les grandes variations tendent a etre suivies de grandes variations, et les petites variations tendent a etre suivies de petites variations." (Mandelbrot, 1963)

**Consequence :** La variance des rendements n'est pas constante dans le temps → **heteroscedasticite conditionnelle**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                     VOLATILITY CLUSTERING                                    │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Rendements journaliers S&P 500 (illustration)                              │
│                                                                              │
│  Periode calme                    Periode turbulente                         │
│  (2017-2019)                      (2008-2009)                                │
│                                                                              │
│     +1%│    . .   .              +10%│      .                               │
│        │ .     . .                   │    .   .                             │
│      0 │─────────────              0 │───────────                           │
│        │  .  .                       │  .     .  .                          │
│     -1%│      .                  -10%│.   .      .                          │
│                                                                              │
│  Volatilite ~10% ann.             Volatilite ~80% ann.                      │
│                                                                              │
│  OBSERVATION: La volatilite est PERSISTANTE (autocorrelee)                  │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 7.2 Pourquoi le Test ARCH ?

**Objectif :** Detecter si la volatilite passee predit la volatilite future

**Modele ARCH(q) :**
$$\sigma_t^2 = \alpha_0 + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2$$

**Test LM (Lagrange Multiplier) :**
1. Estimer les residus $\hat{\varepsilon}_t$
2. Regresser $\hat{\varepsilon}_t^2$ sur ses lags
3. $LM = T \times R^2 \sim \chi^2(q)$

**Resultat typique :** LM-stat > 100 avec p-value < 0.001 → **Effets ARCH significatifs**

## 7.3 Pourquoi le Modele GARCH(1,1) ?

**Equation de variance conditionnelle :**
$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

**Interpretation des parametres :**

| Parametre | Interpretation | Valeur typique S&P 500 |
|-----------|----------------|----------------------|
| $\omega$ | Variance de base | 2.1e-6 |
| $\alpha$ | Reaction aux chocs (ARCH) | 0.089 |
| $\beta$ | Persistance (GARCH) | 0.901 |
| $\alpha + \beta$ | Persistance totale | 0.990 |

**Pourquoi GARCH(1,1) suffit :**
- Empiriquement, GARCH(1,1) capture la majorite de la dynamique de volatilite
- Les ordres superieurs n'apportent souvent pas d'amelioration significative
- Parcimonie : moins de parametres = moins de surapprentissage

**Demi-vie de la volatilite :**
$$HL = \frac{\ln(0.5)}{\ln(\alpha + \beta)} \approx 69 \text{ jours}$$

Un choc met ~3 mois a se dissiper de moitie.

## 7.4 Implication pour la Modelisation

Le volatility clustering justifie :
1. **Le modele Regime-Hybrid** : integre explicitement l'information de volatilite
2. **La feature de regime** : indicateur binaire haute/basse volatilite
3. **L'analyse par periode** : periodes normales vs crises ont des dynamiques differentes

---

# 8. SELECTION DE VARIABLES - METHODE DE GATELY {#8-gately}

## 8.1 Pourquoi la Selection de Variables ?

**Probleme :** Avec 9 indices et 10 lags potentiels :
- 90 features de prix retardes
- + features de volatilite
- + features cross-market
- = **100+ features potentielles**

**Risques sans selection :**
- **Curse of dimensionality** : Trop de features par rapport aux observations
- **Surapprentissage** : Le modele apprend le bruit
- **Multicolinearite** : Features redondantes degradent les estimations

## 8.2 Pourquoi la Methode de Gately ?

La methode de Gately (1996) est specifiquement concue pour les **reseaux de neurones financiers**.

### Principe de la Sensibilite Neuronale

**Idee :** Mesurer l'impact de chaque variable d'entree sur la sortie du reseau

**Formule de sensibilite :**
$$S_j = \frac{\partial \hat{y}}{\partial x_j}$$

**Approximation pratique :**
$$S_j \approx \frac{1}{N} \sum_{i=1}^{N} \left| \frac{\hat{y}(x_j + \delta) - \hat{y}(x_j - \delta)}{2\delta} \right|$$

### Comparaison avec autres methodes

| Methode | Avantages | Inconvenients | Adaptee aux ANN |
|---------|-----------|---------------|-----------------|
| Correlation | Simple, rapide | Ne capture pas non-linearites | Non |
| Regression stepwise | Automatique | Suppose linearite | Non |
| Random Forest (MDI) | Robuste, non-parametrique | Pas specifique aux ANN | Partiellement |
| **Gately** | Specifique ANN, capture non-linearites | Necessite entrainement preliminary | **Oui** |

## 8.3 Features Selectionnees pour le Modele Regime-Hybrid

Apres analyse de sensibilite, les **12 features** retenues sont :

| Rang | Feature | Sensibilite | Justification |
|------|---------|-------------|---------------|
| 1 | $P_{norm,t-1}$ | Tres haute | Autocorrelation immediate |
| 2 | $\sigma_t^{21}$ | Tres haute | Regime de volatilite |
| 3 | $P_{norm,t-2}$ | Haute | Momentum court terme |
| 4 | Indicateur regime | Haute | Information structurelle |
| 5-10 | $P_{norm,t-3}$ a $P_{norm,t-10}$ | Moderee | Memoire courte |
| 11-12 | Features cross-market | Faible-Moderee | Information exogene |

---

# 9. DETECTION DES REGIMES - MARKOV SWITCHING ET BAI-PERRON {#9-regimes}

## 9.1 Qu'est-ce qu'un Regime de Marche ?

**Definition :** Un regime est une periode pendant laquelle les parametres du processus generateur des donnees sont relativement stables.

**Regimes typiques en finance :**

| Regime | Caracteristiques | Frequence | Duree Moyenne |
|--------|------------------|-----------|---------------|
| **Bull / Low Vol** | Rendements positifs, volatilite faible | ~70% du temps | ~50-60 jours |
| **Bear / High Vol** | Rendements negatifs ou nuls, volatilite elevee | ~30% du temps | ~20-25 jours |

## 9.2 Pourquoi le Modele Markov Switching ?

### Avantages

1. **Detection automatique** : Pas besoin de specifier les dates de crises a priori
2. **Probabilites continues** : Pas juste 0/1, mais P(regime) entre 0 et 1
3. **Fondement theorique solide** : Hamilton (1989), tres cite
4. **Interpretation economique** : Regimes correspondent aux cycles economiques

### Specification utilisee

```python
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

ms_model = MarkovRegression(
    target_returns_clean,
    k_regimes=2,              # 2 regimes : Bull et Bear
    switching_variance=True    # Variance differente par regime
)
ms_fitted = ms_model.fit()

# Probabilites filtrees de chaque regime
prob_regime_1 = ms_fitted.smoothed_marginal_probabilities[0]
prob_regime_2 = ms_fitted.smoothed_marginal_probabilities[1]
```

### Formules cles

**Equation du modele :**
$$r_t = \mu_{S_t} + \sigma_{S_t} \cdot \varepsilon_t$$

**Matrice de transition :**
$$P = \begin{pmatrix} p_{11} & 1-p_{11} \\ 1-p_{22} & p_{22} \end{pmatrix}$$

**Duree moyenne du regime $i$ :**
$$D_i = \frac{1}{1 - p_{ii}}$$

## 9.3 Pourquoi l'Algorithme PELT (Bai-Perron) en Complement ?

### Difference avec Markov Switching

| Aspect | Markov Switching | Bai-Perron/PELT |
|--------|------------------|-----------------|
| Nature | Probabiliste | Deterministe |
| Sortie | Probabilites de regime | Dates de rupture |
| Transitions | Graduelles possibles | Abruptes |
| Utilisation | Feature continue | Visualisation |

### Implementation

```python
import ruptures as rpt

def detect_breaks(signal, max_breaks=3):
    """Detecte les ruptures structurelles."""
    # Algorithme PELT avec kernel RBF
    algo = rpt.Pelt(model="rbf", min_size=60).fit(signal)

    # Penalite BIC
    penalty = np.log(len(signal)) * 2
    breakpoints = algo.predict(pen=penalty)

    # Limiter au max
    if len(breakpoints) > max_breaks + 1:
        algo_dynp = rpt.Dynp(model="rbf", min_size=120).fit(signal)
        breakpoints = algo_dynp.predict(n_bkps=max_breaks)

    return breakpoints
```

## 9.4 Pourquoi Maximum 2-3 Regimes ?

**Raison theorique :**
- En finance, on distingue principalement Bull vs Bear
- Plus de regimes = interpretation difficile

**Raison pratique :**
- Trop de regimes = surapprentissage
- Pas assez de donnees par regime pour estimation fiable

---

# 10. CHOIX DES MODELES DE PREDICTION {#10-modeles}

## 10.1 Pourquoi SARIMAX ?

**Role :** Baseline lineaire, modele de reference

**Justification :**
- Modele classique tres etudie en econometrie
- Interpretabilite : coefficients ont un sens economique
- Benchmark : Si battu, les non-linearites sont importantes

**Ordres testes :**

| Scenario | Ordre | Justification |
|----------|-------|---------------|
| SARIMAX_1 | (1,1,1) | Baseline minimale |
| SARIMAX_2 | (2,1,1) | AR etendu pour tendances |
| SARIMAX_3 | (1,1,2) | MA etendu pour chocs retardes |

## 10.2 Pourquoi LSTM ?

**Role :** Capture des dependances temporelles longues

**Avantages :**
- Memoire a long terme (contrairement aux RNN simples)
- Pas de probleme de gradient vanishing
- Capture des patterns non-lineaires complexes

**Pourquoi sequence_length = 60 ?**
- 60 jours ≈ 3 mois de trading
- Capture les patterns trimestriels (earnings, etc.)
- Empiriquement optimal dans la litterature

## 10.3 Pourquoi ANN-LM (Levenberg-Marquardt) ?

**Role :** Reseau feedforward avec optimisation rapide

**Avantages de LM :**
- Convergence 10-100x plus rapide que backpropagation standard
- Pas de learning rate a tuner (adaptatif)
- Robuste aux minima locaux

**Limitation :** Adapte aux reseaux de petite/moyenne taille (< 2000 poids)

## 10.4 Pourquoi ANN-BR (Bayesian Regularization) ?

**Role :** Prevention automatique du surapprentissage

**Avantages :**
- Regularisation optimale **apprise** automatiquement
- Pas d'hyperparametre de regularisation a tuner
- Estimation possible de l'incertitude

**Fonction objectif :**
$$F(w) = \beta E_D + \alpha E_W$$

ou $\alpha$ et $\beta$ sont mis a jour iterativement selon la theorie bayesienne.

## 10.5 Pourquoi le Modele Hybride ARIMA-ANN ?

**Hypothese theorique :**
$$P_t = L_t + N_t$$

- $L_t$ : composante lineaire (ARIMA)
- $N_t$ : composante non-lineaire (ANN)

**Procedure :**
1. ARIMA capture la partie lineaire
2. ANN modelise les residus (non-linearites)
3. Prediction finale = somme des deux

## 10.6 Pourquoi le Modele Regime-Hybrid ?

**Innovation principale :** Integration explicite de l'information de regime

**Difference avec les autres modeles :**
- Les autres modeles ne "savent" pas si le marche est calme ou turbulent
- Regime-Hybrid recoit une **feature explicite** indiquant le regime

**12 features utilisees :**
1. 10 lags de prix normalises
2. Volatilite realisee 21 jours
3. **Indicateur binaire de regime**

---

# 11. CHOIX DES ARCHITECTURES (1, 2, 3 COUCHES) {#11-architectures}

## 11.1 Pourquoi Tester 1, 2 et 3 Couches ?

**Question fondamentale :** Quelle profondeur optimise la performance ?

### Arguments theoriques

| Profondeur | Avantages | Inconvenients | Nb Parametres |
|------------|-----------|---------------|---------------|
| **1 couche** | Simple, rapide, peu de surapprentissage | Capacite limitee | ~500-1,000 |
| **2 couches** | Bon equilibre, capture hierarchie | Plus de parametres | ~2,000-5,000 |
| **3 couches** | Haute capacite, patterns complexes | Risque surapprentissage | ~5,000-20,000 |

### Theoreme d'approximation universelle

Un reseau a **1 couche cachee suffisamment large** peut approximer n'importe quelle fonction continue. **Mais** :
- "Suffisamment large" peut etre **tres** large
- Plusieurs couches permettent des representations **hierarchiques**
- En pratique, 2-3 couches sont souvent optimales

### Nombres de neurones choisis

| Architecture | Neurones | Justification |
|--------------|----------|---------------|
| 1 couche | 32, 64, 128 | Standards en ML |
| 2 couches | (64,32), (100,50), (128,64) | Decroissant (bottleneck) |
| 3 couches | (64,32,16), (128,64,32) | Pyramide decroissante |

**Raison de la decroissance :** Compression progressive de l'information vers la sortie

---

# 12. CHOIX DES TAUX DE DROPOUT {#12-dropout}

## 12.1 Qu'est-ce que le Dropout ?

**Principe :** Pendant l'entrainement, chaque neurone a une probabilite $p$ d'etre desactive a chaque iteration.

**Effet :** Force le reseau a etre robuste, empeche la co-adaptation des neurones.

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           DROPOUT                                            │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Sans Dropout                    Avec Dropout (p=0.2)                        │
│                                                                              │
│    [x1]─────●─────[y]              [x1]─────●─────[y]                        │
│            /│\                            / \                                 │
│    [x2]───● ● ●                   [x2]───●   ●    (20% desactives)          │
│            \│/                            \ /                                 │
│    [x3]─────●─────                 [x3]─────●─────                           │
│                                                                              │
│  Tous les neurones                Sous-reseau aleatoire                      │
│  actifs                           a chaque iteration                         │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

## 12.2 Pourquoi 0.1, 0.2 et 0.3 ?

| Dropout | Effet | Quand l'utiliser |
|---------|-------|------------------|
| **0.1 (10%)** | Regularisation legere | Donnees abondantes, modele simple |
| **0.2 (20%)** | Regularisation moderee | Cas standard, bon equilibre |
| **0.3 (30%)** | Regularisation forte | Donnees limitees, modele profond |

### Relation avec la profondeur

| Architecture | Dropout recommande | Raison |
|--------------|-------------------|--------|
| 1 couche | 0.1 - 0.2 | Peu de risque de surapprentissage |
| 2 couches | 0.1 - 0.2 | Equilibre |
| 3 couches | 0.2 - 0.3 | Plus de risque, regularisation plus forte |

**Observation empirique :** Pour les donnees financieres, dropout 0.1-0.2 semble optimal. Dropout 0.3 peut etre trop agressif.

---

# 13. METRIQUES D'EVALUATION {#13-metriques}

## 13.1 Pourquoi Plusieurs Metriques ?

Chaque metrique capture un aspect different :

| Metrique | Ce qu'elle mesure | Pour qui ? | Unite |
|----------|-------------------|------------|-------|
| **RMSE** | Precision globale, penalise outliers | Chercheurs | **USD** |
| **MAE** | Erreur moyenne absolue | Interpretable | **USD** |
| **MAPE** | Erreur relative en % | Comparaison cross-actifs | **%** |
| **DA** | Precision directionnelle | **Traders** | **%** |

## 13.2 Pourquoi la Directional Accuracy est Cruciale ?

**En trading, la direction compte plus que l'amplitude !**

**Exemple :**
- Prediction : $4,500, Realite : $4,600 → Direction correcte (hausse), profit potentiel
- Prediction : $4,600, Realite : $4,400 → Direction incorrecte, perte potentielle

**Interpretation :**
- DA = 50% : Modele equivalent au hasard
- DA > 50% : **Capacite predictive reelle**
- DA = 55% : Excellent (exploitable en trading apres couts)
- DA = 58% : Tres bon pour un marche efficient

## 13.3 Formules Detaillees

### RMSE (Root Mean Square Error)

$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(P_i - \hat{P}_i)^2}$$

**Exemple :** Si RMSE = $45.23, l'erreur moyenne est de ~$45 en valeur absolue, avec plus de poids sur les grandes erreurs.

### MAE (Mean Absolute Error)

$$MAE = \frac{1}{N}\sum_{i=1}^{N}|P_i - \hat{P}_i|$$

**Exemple :** Si MAE = $31.15, l'erreur moyenne simple est de $31.15.

### Directional Accuracy

$$DA = \frac{100\%}{N-1}\sum_{i=2}^{N}\mathbf{1}_{sign(\Delta P_i) = sign(\Delta \hat{P}_i)}$$

ou $\Delta P_i = P_i - P_{i-1}$ (direction reelle) et $\Delta \hat{P}_i = \hat{P}_i - P_{i-1}$ (direction predite par rapport au dernier prix reel).

---

# 14. VISUALISATION AVEC PERIODES DE CRISE {#14-visualisation}

## 14.1 Pourquoi Colorer les Periodes de Crise ?

**Objectifs :**
1. **Identification visuelle** du comportement des modeles en periode de stress
2. **Communication** claire pour les presentations
3. **Comparaison** de la robustesse entre modeles

## 14.2 Codes Couleurs Choisis

| Crise | Periode | Couleur | Code Hex | Justification |
|-------|---------|---------|----------|---------------|
| Crise Financiere Globale | 2007-12 / 2009-06 | Rouge | #FF6B6B | Danger, gravite maximale |
| Crise Dette Europeenne | 2010-04 / 2012-07 | Jaune | #FFE66D | Attention, crise moderee |
| COVID-19 | 2020-02 / 2020-06 | Turquoise | #4ECDC4 | Unique, choc sanitaire |
| Post-COVID | 2022-01 / 2022-12 | Vert clair | #95E1D3 | Incertitude, pas effondrement |

## 14.3 Implementation

```python
import matplotlib.pyplot as plt
import pandas as pd

def add_crisis_shading(ax, date_index):
    """Ajoute les zones de crise colorees."""
    crisis_colors = {
        'Global Financial Crisis': ('#FF6B6B', '2007-12-01', '2009-06-30'),
        'European Debt Crisis': ('#FFE66D', '2010-04-01', '2012-07-31'),
        'COVID-19 Pandemic': ('#4ECDC4', '2020-02-01', '2020-06-30'),
        'Post-COVID Uncertainty': ('#95E1D3', '2022-01-01', '2022-12-31')
    }

    for crisis_name, (color, start, end) in crisis_colors.items():
        start_date = pd.to_datetime(start)
        end_date = pd.to_datetime(end)

        if start_date <= date_index.max() and end_date >= date_index.min():
            ax.axvspan(start_date, end_date, alpha=0.25,
                      color=color, label=crisis_name)
```

---

# 15. RESUME DES CHOIX METHODOLOGIQUES

```
+-----------------------------------------------------------------------------+
|                    RESUME DES CHOIX METHODOLOGIQUES                          |
+-----------------------------------------------------------------------------+
|                                                                              |
|  1. CIBLE DE PREDICTION                                                      |
|     - Closing Price (USD) et NON les log-returns                            |
|     - Metriques directement interpretables en dollars                        |
|     - Direction calculee a partir des prix                                   |
|                                                                              |
|  2. DONNEES                                                                  |
|     - 9 indices (USA + G7) pour information cross-market                    |
|     - Periode 2003-2025 couvrant 4 crises majeures                          |
|     - ~5,750 observations par indice                                        |
|                                                                              |
|  3. NORMALISATION                                                            |
|     - Min-Max sur TRAIN uniquement (evite data leakage)                     |
|     - Inverse transform pour predictions en USD                              |
|                                                                              |
|  4. TESTS STATISTIQUES                                                       |
|     - ADF + KPSS + PP : Confirmation robuste stationnarite (sur returns)    |
|     - Jarque-Bera : Justifier modeles non-lineaires                         |
|     - ARCH + GARCH : Detecter et modeliser volatility clustering            |
|                                                                              |
|  5. SELECTION VARIABLES (GATELY)                                            |
|     - Reduire les features a 12 pertinentes                                 |
|     - Specifique aux reseaux de neurones                                    |
|                                                                              |
|  6. DETECTION REGIMES                                                        |
|     - Markov Switching : Probabilites continues                              |
|     - Bai-Perron/PELT : Dates de rupture                                    |
|     - 2 regimes : Bull/Low Vol vs Bear/High Vol                             |
|                                                                              |
|  7. MODELES (18+ SCENARIOS)                                                  |
|     - SARIMAX : Baseline lineaire (3 ordres)                                |
|     - LSTM : Memoire longue (3 architectures)                               |
|     - ANN-LM : Convergence rapide (3 architectures)                         |
|     - ANN-BR : Regularisation automatique (3 architectures)                 |
|     - Hybride : ARIMA + ANN (3 combinaisons)                                |
|     - Regime-Hybrid : Information regime explicite (3 architectures)        |
|                                                                              |
|  8. ARCHITECTURES                                                            |
|     - 1 couche : Simplicite                                                  |
|     - 2 couches : Equilibre                                                  |
|     - 3 couches : Capacite                                                   |
|     - Dropout : 0.1, 0.2, 0.3                                               |
|                                                                              |
|  9. METRIQUES                                                                |
|     - RMSE ($), MAE ($) : Precision en dollars                              |
|     - MAPE (%) : Erreur relative                                            |
|     - DA (%) : Direction (critique pour trading)                            |
|                                                                              |
|  10. VISUALISATION                                                           |
|      - Zones colorees pour 4 periodes de crise                              |
|      - Comparaison visuelle de la robustesse                                |
|                                                                              |
+-----------------------------------------------------------------------------+
```

---

# REFERENCES

1. Hamilton, J. D. (1989). A new approach to the economic analysis of nonstationary time series and the business cycle. *Econometrica*, 57(2), 357-384.

2. Gately, E. (1996). *Neural Networks for Financial Forecasting*. John Wiley & Sons.

3. Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987-1007.

4. Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.

5. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.

6. Bai, J., & Perron, P. (1998). Estimating and testing linear models with multiple structural changes. *Econometrica*, 66(1), 47-78.

7. Zhang, G. P. (2003). Time series forecasting using a hybrid ARIMA and neural network model. *Neurocomputing*, 50, 159-175.

8. Srivastava, N., et al. (2014). Dropout: A simple way to prevent neural networks from overfitting. *JMLR*, 15(1), 1929-1958.

9. Fama, E. F. (1970). Efficient capital markets: A review of theory and empirical work. *The Journal of Finance*, 25(2), 383-417.

---

*Document genere pour le memoire de Master - Prediction des Prix de Cloture par Reseaux de Neurones Hybrides*
