# CHAPITRE 3 : METHODOLOGIE

## 3.1 Introduction

Ce chapitre presente en detail la methodologie adoptee pour la prediction des **prix de cloture** des indices boursiers americains et du G7 en utilisant des modeles de reseaux de neurones hybrides. Notre approche comparative evalue six familles de modeles avec **cinq scenarios par famille** (30 scenarios au total) : SARIMAX, LSTM, ANN avec algorithme de Levenberg-Marquardt (ANN-LM), ANN avec Regularisation Bayesienne (ANN-BR), le modele Hybride ARIMA-ANN, et le modele Regime-Hybrid.

**Objectif principal :** Predire le **Closing Price** (prix de cloture en USD) plutot que les log-returns, car :
- Les metriques sont directement interpretables en dollars ($)
- Les investisseurs raisonnent naturellement en termes de prix
- Les ordres de marche a la cloture (MOC) sont largement utilises

**Nouveaute methodologique :** Chaque modele est teste avec des architectures a 1, 2 et 3 couches, avec des taux de dropout variables (0.1, 0.2, 0.3), permettant une analyse systematique de l'impact de la profondeur et de la regularisation sur les performances predictives.

---

## 3.2 Collecte et Description des Donnees

### 3.2.1 Source des Donnees

Les donnees historiques proviennent de Yahoo Finance, accessibles via la bibliotheque Python `yfinance`. Cette source offre des donnees ajustees pour les dividendes et les splits d'actions, garantissant la coherence des series temporelles.

```python
import yfinance as yf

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
data = yf.download(list(INDICES.values()), start="2003-01-01", end="2025-12-31")
closing_prices = data['Adj Close']
```

### 3.2.2 Indices Boursiers Etudies

Notre etude couvre **neuf indices majeurs** representant les economies du G7 et les marches americains :

| Categorie | Indice | Ticker Yahoo | Pays | Description | Capitalisation |
|-----------|--------|--------------|------|-------------|----------------|
| **Marches US** | S&P 500 | ^GSPC | USA | 500 plus grandes capitalisations americaines | ~$40T |
| | Dow Jones | ^DJI | USA | 30 blue chips industrielles | ~$12T |
| | NASDAQ | ^IXIC | USA | Indice technologique | ~$20T |
| **Marches G7** | TSX Composite | ^GSPTSE | Canada | Bourse de Toronto (ressources) | ~$3T |
| | FTSE 100 | ^FTSE | Royaume-Uni | 100 premieres capitalisations londoniennes | ~$2.5T |
| | DAX | ^GDAXI | Allemagne | 40 entreprises Francfort | ~$1.8T |
| | CAC 40 | ^FCHI | France | 40 entreprises Euronext Paris | ~$2.2T |
| | FTSE MIB | FTSEMIB.MI | Italie | Bourse de Milan | ~$0.7T |
| | Nikkei 225 | ^N225 | Japon | Bourse de Tokyo | ~$6T |

### 3.2.3 Periode d'Etude

**Periode complete :** 1er janvier 2003 - 31 decembre 2025

Cette periode de **22+ ans** capture plusieurs regimes de marche distincts :

| Periode | Dates | Caracteristiques | Nb Observations |
|---------|-------|------------------|-----------------|
| Reprise post-bulle internet | 2003-2007 | Croissance stable, faible volatilite | ~1,250 |
| Crise financiere mondiale | 2007-2009 | Effondrement systemique, volatilite extreme | ~500 |
| Crise de la dette europeenne | 2010-2012 | Instabilite zone euro | ~750 |
| Marche haussier | 2013-2019 | Croissance prolongee, faible volatilite | ~1,750 |
| Pandemie COVID-19 | 2020 | Choc exogene, volatilite record | ~250 |
| Incertitude post-COVID | 2021-2025 | Inflation, guerre Russie-Ukraine, taux | ~1,250 |

**Total : ~5,750 observations par indice**

### 3.2.4 Periodes de Crise Identifiees (avec Codes Couleurs)

Pour l'analyse de robustesse et la visualisation, nous identifions formellement quatre periodes de crise avec des codes couleurs specifiques :

```python
CRISIS_PERIODS = {
    "Global Financial Crisis": {
        "start": "2007-12-01",
        "end": "2009-06-30",
        "color": "#FF6B6B",      # Rouge
        "description": "Crise des subprimes, faillite Lehman Brothers",
        "volatility_peak": "80%+ annualisee"
    },
    "European Debt Crisis": {
        "start": "2010-04-01",
        "end": "2012-07-31",
        "color": "#FFE66D",      # Jaune
        "description": "Crise grecque, irlandaise, espagnole",
        "volatility_peak": "35% annualisee"
    },
    "COVID-19 Pandemic": {
        "start": "2020-02-01",
        "end": "2020-06-30",
        "color": "#4ECDC4",      # Turquoise
        "description": "Choc pandemique, confinements mondiaux",
        "volatility_peak": "90%+ annualisee (VIX > 80)"
    },
    "Post-COVID Uncertainty": {
        "start": "2022-01-01",
        "end": "2022-12-31",
        "color": "#95E1D3",      # Vert clair
        "description": "Inflation, guerre Ukraine, resserrement Fed",
        "volatility_peak": "30% annualisee"
    }
}
```

Ces couleurs sont utilisees dans tous les graphiques de prediction pour identifier visuellement le comportement des modeles durant les periodes d'incertitude.

---

## 3.3 Preprocessing des Donnees

### 3.3.1 Gestion des Valeurs Manquantes

```python
# Etape 1: Forward fill pour les jours feries
closing_prices = closing_prices.ffill()

# Etape 2: Backward fill pour les valeurs initiales
closing_prices = closing_prices.bfill()

# Etape 3: Suppression des lignes avec NaN residuels
closing_prices_clean = closing_prices.dropna()

print(f"Observations apres nettoyage: {len(closing_prices_clean)}")
```

### 3.3.2 Normalisation Min-Max pour les Prix

Pour la prediction des prix de cloture, les prix sont normalises entre 0 et 1 :

**Formule de normalisation :**

$$P_{norm} = \frac{P_t - P_{min}}{P_{max} - P_{min}}$$

**Implementation :**

```python
from sklearn.preprocessing import MinMaxScaler

# IMPORTANT: Scaler ajuste UNIQUEMENT sur l'ensemble d'entrainement
scaler_price = MinMaxScaler(feature_range=(0, 1))

# Ajustement sur train uniquement
train_prices = target_prices[:split_idx]
scaler_price.fit(train_prices.values.reshape(-1, 1))

# Application sur tous les ensembles
prices_normalized = scaler_price.transform(target_prices.values.reshape(-1, 1))

# Fonction d'inverse transform pour les predictions
def inverse_transform_price(normalized):
    """Convert normalized values back to actual prices (USD)."""
    return normalized * (price_max - price_min) + price_min
```

**Important :** Le scaler est ajuste uniquement sur l'ensemble d'entrainement pour eviter le **data leakage**. Les memes parametres sont appliques aux ensembles de validation et de test.

### 3.3.3 Transformation en Log-Returns (pour l'analyse)

Les log-returns sont utilises pour les tests statistiques (stationnarite, ARCH, etc.) mais PAS comme cible de prediction :

**Formule de transformation :**

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

```python
# Log-returns pour l'analyse statistique uniquement
log_returns = np.log(closing_prices / closing_prices.shift(1)).dropna()
```

**Justifications de l'utilisation des log-returns pour l'analyse :**

1. **Stationnarite** : Les log-returns sont generalement stationnaires
2. **Additivite temporelle** : $r_{t,t+n} = \sum_{i=0}^{n-1} r_{t+i}$
3. **Approximation normale** : Distribution plus proche de la normale
4. **Tests statistiques** : ADF, KPSS, ARCH necessitent des series stationnaires

### 3.3.4 Statistiques Descriptives des Prix

Pour chaque indice, nous calculons les statistiques suivantes sur les **prix de cloture** :

| Statistique | Formule | Interpretation |
|-------------|---------|----------------|
| Moyenne | $\bar{P} = \frac{1}{T}\sum_{t=1}^{T} P_t$ | Prix moyen sur la periode |
| Ecart-type | $\sigma_P = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T}(P_t - \bar{P})^2}$ | Dispersion des prix |
| Min | $P_{min}$ | Prix le plus bas |
| Max | $P_{max}$ | Prix le plus haut |
| Range | $P_{max} - P_{min}$ | Amplitude des prix |

**Exemple pour S&P 500 (2003-2025) :**

| Statistique | Valeur |
|-------------|--------|
| Prix moyen | ~$2,500 |
| Prix min | ~$676 (Mars 2009) |
| Prix max | ~$4,800 (Dec 2021) |
| Range | ~$4,124 |

---

## 3.4 Tests de Stationnarite

La stationnarite est une condition prealable essentielle pour la modelisation des series temporelles. Nous utilisons trois tests complementaires.

### 3.4.1 Test de Dickey-Fuller Augmente (ADF)

Le test ADF detecte la presence d'une racine unitaire dans la serie.

**Modele de regression :**

$$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t$$

ou :
- $\Delta y_t = y_t - y_{t-1}$ est la premiere difference
- $\alpha$ est la constante (drift)
- $\beta t$ est la tendance deterministe
- $\gamma$ est le coefficient teste (racine unitaire)
- $p$ est le nombre de retards (lags) selectionne par AIC
- $\varepsilon_t$ est le terme d'erreur

**Hypotheses :**
- $H_0 : \gamma = 0$ (presence d'une racine unitaire, serie non stationnaire)
- $H_1 : \gamma < 0$ (absence de racine unitaire, serie stationnaire)

**Implementation :**

```python
from statsmodels.tsa.stattools import adfuller

def test_adf(series, name):
    result = adfuller(series.dropna(), autolag='AIC')
    print(f"ADF Test for {name}:")
    print(f"  ADF Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.6f}")
    print(f"  Critical Values:")
    for key, value in result[4].items():
        print(f"    {key}: {value:.4f}")
    return result[1] < 0.05  # True if stationary
```

**Valeurs critiques (MacKinnon) :**

| Niveau | Valeur critique |
|--------|-----------------|
| 1% | -3.43 |
| 5% | -2.86 |
| 10% | -2.57 |

### 3.4.2 Test KPSS (Kwiatkowski-Phillips-Schmidt-Shin)

Le test KPSS est complementaire au test ADF car il inverse les hypotheses.

**Modele :**

$$y_t = \xi t + r_t + \varepsilon_t$$

ou $r_t = r_{t-1} + u_t$ est une marche aleatoire.

**Hypotheses :**
- $H_0$ : La serie est stationnaire (autour d'une tendance deterministe)
- $H_1$ : La serie possede une racine unitaire

**Implementation :**

```python
from statsmodels.tsa.stattools import kpss

def test_kpss(series, name):
    result = kpss(series.dropna(), regression='c', nlags='auto')
    print(f"KPSS Test for {name}:")
    print(f"  KPSS Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.4f}")
    return result[1] > 0.05  # True if stationary
```

### 3.4.3 Test de Phillips-Perron

Alternative au test ADF, robuste a l'heteroscedasticite et l'autocorrelation des residus.

**Avantage :** Correction non-parametrique qui ne necessite pas de specifier le nombre de lags.

```python
from arch.unitroot import PhillipsPerron

def test_pp(series, name):
    pp = PhillipsPerron(series.dropna())
    print(f"Phillips-Perron Test for {name}:")
    print(f"  PP Statistic: {pp.stat:.4f}")
    print(f"  p-value: {pp.pvalue:.6f}")
    return pp.pvalue < 0.05  # True if stationary
```

### 3.4.4 Interpretation Combinee ADF-KPSS-PP

| ADF | KPSS | PP | Conclusion |
|-----|------|-----|------------|
| Rejet $H_0$ | Non-rejet $H_0$ | Rejet $H_0$ | **Serie stationnaire** (confirmation robuste) |
| Non-rejet $H_0$ | Rejet $H_0$ | Non-rejet $H_0$ | **Serie non stationnaire** (confirmation robuste) |
| Resultats mixtes | | | Analyse supplementaire requise |

**Resultats typiques :**
- **Prix** : Non stationnaires (les trois tests)
- **Log-returns** : Stationnaires (les trois tests)

---

## 3.5 Tests d'Effets ARCH et Autocorrelation

### 3.5.1 Test ARCH de Engle

Le test ARCH detecte la presence d'heteroscedasticite conditionnelle (volatilite variable).

**Regression auxiliaire :**

$$\varepsilon_t^2 = \alpha_0 + \sum_{i=1}^{q} \alpha_i \varepsilon_{t-i}^2 + u_t$$

**Hypotheses :**
- $H_0 : \alpha_1 = \alpha_2 = ... = \alpha_q = 0$ (pas d'effet ARCH)
- $H_1$ : Au moins un $\alpha_i \neq 0$ (presence d'effet ARCH)

**Statistique :** $LM = T \times R^2 \sim \chi^2_q$

**Implementation :**

```python
from statsmodels.stats.diagnostic import het_arch

def test_arch(residuals, lags=5):
    result = het_arch(residuals, nlags=lags)
    print(f"ARCH Test (lags={lags}):")
    print(f"  LM Statistic: {result[0]:.4f}")
    print(f"  p-value: {result[1]:.6f}")
    return result[1] < 0.05  # True if ARCH effects present
```

### 3.5.2 Modele GARCH(1,1)

Pour capturer le clustering de volatilite, nous estimons un modele GARCH(1,1) :

**Equation de variance conditionnelle :**

$$\sigma_t^2 = \omega + \alpha \varepsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$

ou :
- $\omega > 0$ : constante
- $\alpha \geq 0$ : coefficient ARCH (reaction aux chocs)
- $\beta \geq 0$ : coefficient GARCH (persistance)
- $\alpha + \beta$ : mesure de persistance (proche de 1 = haute persistance)

**Implementation :**

```python
from arch import arch_model

def fit_garch(returns):
    model = arch_model(returns * 100, vol='Garch', p=1, q=1)
    result = model.fit(disp='off')

    print("GARCH(1,1) Parameters:")
    print(f"  omega: {result.params['omega']:.6f}")
    print(f"  alpha[1]: {result.params['alpha[1]']:.4f}")
    print(f"  beta[1]: {result.params['beta[1]']:.4f}")
    print(f"  Persistence: {result.params['alpha[1]'] + result.params['beta[1]']:.4f}")

    # Demi-vie de la volatilite
    persistence = result.params['alpha[1]'] + result.params['beta[1]']
    half_life = np.log(0.5) / np.log(persistence)
    print(f"  Half-life: {half_life:.1f} days")

    return result
```

**Interpretation des parametres typiques :**
- **alpha ~0.09** : 9% de la volatilite vient du choc recent
- **beta ~0.90** : 90% de la volatilite vient de la persistance
- **Demi-vie ~65 jours** : Un choc met ~3 mois a se dissiper de moitie

### 3.5.3 Test de Ljung-Box

Le test de Ljung-Box detecte l'autocorrelation des residus.

**Statistique Q :**

$$Q(m) = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{T-k}$$

ou $\hat{\rho}_k$ est l'autocorrelation d'ordre $k$.

**Implementation :**

```python
from statsmodels.stats.diagnostic import acorr_ljungbox

def test_ljungbox(series, lags=20):
    result = acorr_ljungbox(series, lags=lags, return_df=True)
    print(f"Ljung-Box Test (lags={lags}):")
    print(f"  Q-Statistic: {result['lb_stat'].iloc[-1]:.4f}")
    print(f"  p-value: {result['lb_pvalue'].iloc[-1]:.6f}")
    return result
```

---

## 3.6 Detection des Regimes de Marche

### 3.6.1 Modele Markov Switching (Hamilton, 1989)

Le modele Markov Switching permet d'identifier automatiquement les regimes de marche (Bull/Bear).

**Specification du modele avec variance variable :**

$$r_t = \mu_{S_t} + \sigma_{S_t} \cdot \varepsilon_t, \quad \varepsilon_t \sim N(0,1)$$

ou :
- $S_t \in \{1, 2\}$ : variable d'etat latente (regime)
- $\mu_{S_t}$ : moyenne conditionnelle au regime
- $\sigma_{S_t}$ : ecart-type conditionnel au regime

**Implementation :**

```python
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

def fit_markov_switching(returns):
    model = MarkovRegression(
        returns.dropna(),
        k_regimes=2,
        switching_variance=True
    )
    result = model.fit()

    print("Markov Switching Results:")
    print(f"  Regime 1 (Bull): mu={result.params['const[0]']:.6f}, sigma={result.params['sigma[0]']:.6f}")
    print(f"  Regime 2 (Bear): mu={result.params['const[1]']:.6f}, sigma={result.params['sigma[1]']:.6f}")

    # Probabilites de transition
    p11 = result.params['p[0->0]']
    p22 = result.params['p[1->1]']
    print(f"  P(Bull->Bull): {p11:.4f}")
    print(f"  P(Bear->Bear): {p22:.4f}")
    print(f"  Duration Bull: {1/(1-p11):.1f} days")
    print(f"  Duration Bear: {1/(1-p22):.1f} days")

    return result
```

**Matrice de transition :**

$$P = \begin{pmatrix} p_{11} & p_{12} \\ p_{21} & p_{22} \end{pmatrix}$$

### 3.6.2 Detection des Ruptures Structurelles (Bai-Perron)

En complement du Markov Switching, nous utilisons l'algorithme PELT via la bibliotheque `ruptures` :

```python
import ruptures as rpt

def detect_structural_breaks(signal, max_breaks=3):
    """
    Detecte les ruptures structurelles dans la serie.

    Parameters:
    -----------
    signal : array-like
        Serie temporelle
    max_breaks : int
        Nombre maximum de ruptures a detecter

    Returns:
    --------
    list : indices des points de rupture
    """
    # Algorithme PELT avec kernel RBF
    algo = rpt.Pelt(model="rbf", min_size=60).fit(signal)

    # Penalite BIC pour eviter la surdetection
    penalty = np.log(len(signal)) * 2
    breakpoints = algo.predict(pen=penalty)

    # Limiter au nombre maximum de ruptures
    if len(breakpoints) > max_breaks + 1:
        # Garder les n_bkps plus significatives
        algo_dynp = rpt.Dynp(model="rbf", min_size=120).fit(signal)
        breakpoints = algo_dynp.predict(n_bkps=max_breaks)

    return breakpoints
```

**Parametres :**
- `model="rbf"` : Kernel radial basis function (flexible)
- `min_size=60` : Taille minimale d'un segment (~3 mois de trading)
- `pen` : Penalite BIC pour eviter la surdetection

---

## 3.7 Modeles de Prediction

### 3.7.1 SARIMAX - Seasonal AutoRegressive Integrated Moving Average with eXogenous Variables

#### 3.7.1.1 Specification du Modele ARIMA(p,d,q)

**Forme generale :**

$$\phi_p(B)(1-B)^d y_t = c + \theta_q(B)\varepsilon_t$$

ou :
- $B$ est l'operateur de retard : $B^k y_t = y_{t-k}$
- $\phi_p(B) = 1 - \phi_1 B - \phi_2 B^2 - ... - \phi_p B^p$ (polynome AR)
- $\theta_q(B) = 1 + \theta_1 B + \theta_2 B^2 + ... + \theta_q B^q$ (polynome MA)
- $(1-B)^d$ est l'operateur de differenciation
- $c$ est la constante
- $\varepsilon_t \sim WN(0, \sigma^2)$ est un bruit blanc

#### 3.7.1.2 Scenarios SARIMAX Testes (5 scenarios)

| Scenario | Ordre | Description | Justification |
|----------|-------|-------------|---------------|
| SARIMAX_1 | (1,1,1) | Baseline | Modele minimal pour prix, reference |
| SARIMAX_2 | (1,1,2) | MA etendu | Capture shocks retardes |
| SARIMAX_3 | (2,1,1) | AR etendu | Capture tendances courtes |
| SARIMAX_4 | (2,1,2) | Equilibre | Modele intermediaire |
| SARIMAX_5 | (1,0,1) | Sans diff | Pour series deja stationnaires |

**Note :** L'ordre de differenciation $d=1$ est utilise car les prix sont non-stationnaires.

#### 3.7.1.3 Implementation pour Closing Price

```python
from statsmodels.tsa.arima.model import ARIMA

def sarimax_predict_price(train_prices, test_prices, order):
    """
    Prediction du prix de cloture avec SARIMAX.

    Parameters:
    -----------
    train_prices : pd.Series
        Prix d'entrainement
    test_prices : pd.Series
        Prix de test
    order : tuple
        Ordre ARIMA (p, d, q)

    Returns:
    --------
    pd.Series : predictions en USD
    """
    predictions = []
    history = list(train_prices.values)

    for t in range(len(test_prices)):
        # Fit model on history
        model = ARIMA(history, order=order)
        fitted = model.fit()

        # Forecast next price
        forecast = fitted.forecast(steps=1)[0]
        predictions.append(forecast)

        # Add actual observation to history
        history.append(test_prices.values[t])

        if (t + 1) % 100 == 0:
            print(f"Progress: {t+1}/{len(test_prices)}")

    return pd.Series(predictions, index=test_prices.index)
```

---

### 3.7.2 LSTM - Long Short-Term Memory

#### 3.7.2.1 Problematique des RNN Classiques

Les reseaux de neurones recurrents (RNN) classiques souffrent du probleme du **gradient evanescent** : lors de la retropropagation sur de longues sequences, les gradients deviennent exponentiellement petits.

#### 3.7.2.2 Architecture LSTM Detaillee

Le LSTM (Hochreiter & Schmidhuber, 1997) resout ce probleme grace a un mecanisme de portes.

**Composantes principales :**

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                        ARCHITECTURE LSTM                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│                           ┌───────────────────┐                              │
│                           │   Cell State C_t  │                              │
│                           │  (Memoire longue) │                              │
│                           └─────────┬─────────┘                              │
│                                     │                                        │
│    ┌──────────┐    ┌──────────┐    │    ┌──────────┐    ┌──────────┐       │
│    │  Forget  │    │  Input   │    │    │  Output  │    │  Hidden  │       │
│    │   Gate   │    │   Gate   │    │    │   Gate   │    │  State   │       │
│    │   f_t    │    │   i_t    │    │    │   o_t    │    │   h_t    │       │
│    └────┬─────┘    └────┬─────┘    │    └────┬─────┘    └────┬─────┘       │
│         │               │          │         │               │              │
│         └───────────────┴──────────┴─────────┴───────────────┘              │
│                                     │                                        │
│                              ┌──────┴──────┐                                │
│                              │   x_t, h_{t-1}  │                            │
│                              │   (Entrees)  │                                │
│                              └─────────────┘                                │
│                                                                              │
│  EQUATIONS:                                                                  │
│  ─────────                                                                   │
│  f_t = σ(W_f · [h_{t-1}, x_t] + b_f)           Forget Gate                  │
│  i_t = σ(W_i · [h_{t-1}, x_t] + b_i)           Input Gate                   │
│  C̃_t = tanh(W_C · [h_{t-1}, x_t] + b_C)       Candidate State              │
│  C_t = f_t ⊙ C_{t-1} + i_t ⊙ C̃_t             Update Cell State            │
│  o_t = σ(W_o · [h_{t-1}, x_t] + b_o)           Output Gate                  │
│  h_t = o_t ⊙ tanh(C_t)                         Hidden State                 │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 3.7.2.3 Scenarios LSTM Testes (5 scenarios)

| Scenario | Architecture | Dropout | Nb Parametres | Description |
|----------|--------------|---------|---------------|-------------|
| LSTM_1 | [64] | 0.2 | ~17,000 | 1 couche, baseline |
| LSTM_2 | [128, 64] | 0.2 | ~90,000 | 2 couches, capacite moyenne |
| LSTM_3 | [150, 100] | 0.3 | ~150,000 | 2 couches, haute capacite |

**Parametres communs :**
```python
LSTM_CONFIG = {
    'sequence_length': 60,    # 60 jours (~3 mois)
    'epochs': 200,
    'batch_size': 64,
    'patience': 15,           # Early stopping
    'optimizer': 'adam',
    'loss': 'mse'
}
```

#### 3.7.2.4 Implementation pour Closing Price

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

def build_lstm_model(seq_length, units, dropout):
    """
    Construit un modele LSTM pour la prediction de prix.

    Parameters:
    -----------
    seq_length : int
        Longueur des sequences
    units : list
        Nombre d'unites par couche LSTM
    dropout : float
        Taux de dropout

    Returns:
    --------
    Sequential : modele compile
    """
    model = Sequential()

    if len(units) == 1:
        model.add(LSTM(units[0], input_shape=(seq_length, 1)))
        model.add(Dropout(dropout))
    else:
        # Premiere couche avec return_sequences=True
        model.add(LSTM(units[0], return_sequences=True,
                      input_shape=(seq_length, 1)))
        model.add(Dropout(dropout))

        # Couches intermediaires
        for u in units[1:-1]:
            model.add(LSTM(u, return_sequences=True))
            model.add(Dropout(dropout))

        # Derniere couche LSTM
        model.add(LSTM(units[-1], return_sequences=False))
        model.add(Dropout(dropout))

    # Couche dense de sortie
    model.add(Dense(32, activation='relu'))
    model.add(Dense(1, activation='linear'))  # Prix predit

    model.compile(optimizer='adam', loss='mse', metrics=['mae'])

    return model

def create_sequences(data, seq_length):
    """Cree des sequences pour LSTM."""
    X, y = [], []
    for i in range(seq_length, len(data)):
        X.append(data[i-seq_length:i])
        y.append(data[i])
    return np.array(X), np.array(y)
```

---

### 3.7.3 ANN-LM : Reseau de Neurones avec Algorithme de Levenberg-Marquardt

#### 3.7.3.1 Architecture du Perceptron Multicouche (MLP)

**Propagation avant :**

Pour une couche $l$ :
$$z^{(l)} = W^{(l)} \cdot a^{(l-1)} + b^{(l)}$$
$$a^{(l)} = \tanh(z^{(l)})$$

**Couche de sortie - Activation lineaire :**
$$\hat{y} = W^{(L)} \cdot a^{(L-1)} + b^{(L)}$$

#### 3.7.3.2 Algorithme de Levenberg-Marquardt

L'algorithme LM combine les avantages de la descente de gradient et de la methode de Gauss-Newton.

**Mise a jour des poids :**

$$\Delta w = -(J^T J + \mu I)^{-1} J^T e$$

ou :
- $J$ est la matrice Jacobienne $(N \times M)$
- $J_{ij} = \frac{\partial e_i}{\partial w_j}$
- $\mu$ est le parametre d'amortissement (damping factor)
- $e$ est le vecteur d'erreurs

#### 3.7.3.3 Implementation

```python
from scipy.optimize import least_squares

class ANN_LM:
    """ANN trained with Levenberg-Marquardt via scipy.optimize."""

    def __init__(self, hidden_layers=[32]):
        self.hidden_layers = hidden_layers
        self.weights = None
        self.biases = None

    def _init_params(self, input_dim):
        np.random.seed(42)
        self.weights = []
        self.biases = []

        prev_dim = input_dim
        for h in self.hidden_layers:
            self.weights.append(np.random.randn(prev_dim, h) * 0.1)
            self.biases.append(np.zeros(h))
            prev_dim = h

        # Output layer
        self.weights.append(np.random.randn(prev_dim, 1) * 0.1)
        self.biases.append(np.zeros(1))

    def _forward(self, X):
        a = X
        for i, (w, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(a, w) + b
            if i < len(self.weights) - 1:
                a = np.tanh(z)  # Hidden layers
            else:
                a = z  # Linear output
        return a

    def _residuals(self, params, X, y):
        self._unflatten_params(params)
        pred = self._forward(X)
        return (pred.flatten() - y.flatten())

    def fit(self, X, y, max_nfev=2000):
        self._init_params(X.shape[1])
        params0 = self._flatten_params()
        result = least_squares(
            self._residuals, params0,
            args=(X, y),
            max_nfev=max_nfev,
            method='lm'  # Levenberg-Marquardt
        )
        self._unflatten_params(result.x)
        return self

    def predict(self, X):
        return self._forward(X).flatten()
```

#### 3.7.3.4 Scenarios ANN-LM Testes

| Scenario | Architecture | Nb Poids | Description |
|----------|--------------|----------|-------------|
| ANN_LM_1 | [32] | ~350 | 1 couche simple |
| ANN_LM_2 | [64, 32] | ~2,500 | 2 couches |
| ANN_LM_3 | [128, 64] | ~9,000 | 2 couches haute capacite |

---

### 3.7.4 ANN-BR : Reseau de Neurones avec Regularisation Bayesienne

#### 3.7.4.1 Fonction Objectif Regularisee

$$F(w) = \beta E_D(w) + \alpha E_W(w)$$

ou :
- $E_D(w) = \frac{1}{2} \sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ : erreur sur les donnees
- $E_W(w) = \frac{1}{2} \sum_{j=1}^{M} w_j^2$ : regularisation L2 (weight decay)
- $\alpha$ : hyperparametre de regularisation
- $\beta$ : hyperparametre de precision des donnees

#### 3.7.4.2 Implementation avec Keras

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping

def build_ann_br(input_dim, layers, dropout, l2_reg=0.001):
    """
    Construit un ANN avec regularisation bayesienne (L2).

    Parameters:
    -----------
    input_dim : int
        Dimension des features d'entree
    layers : list
        Nombre de neurones par couche
    dropout : float
        Taux de dropout
    l2_reg : float
        Coefficient de regularisation L2
    """
    model = Sequential()

    # Premiere couche
    model.add(Dense(layers[0], activation='tanh',
                   input_dim=input_dim,
                   kernel_regularizer=l2(l2_reg)))
    model.add(Dropout(dropout))

    # Couches cachees
    for units in layers[1:]:
        model.add(Dense(units, activation='tanh',
                       kernel_regularizer=l2(l2_reg)))
        model.add(Dropout(dropout))

    # Sortie lineaire pour la regression
    model.add(Dense(1, activation='linear'))

    model.compile(optimizer='adam', loss='mse')

    return model
```

#### 3.7.4.3 Scenarios ANN-BR Testes

| Scenario | Architecture | Dropout | L2 Reg | Description |
|----------|--------------|---------|--------|-------------|
| ANN_BR_1 | [64] | 0.1 | 0.001 | 1 couche, reg legere |
| ANN_BR_2 | [64, 32] | 0.2 | 0.001 | 2 couches, reg moderee |
| ANN_BR_3 | [128, 64] | 0.2 | 0.0001 | 2 couches, haute capacite |

---

### 3.7.5 Modele Hybride ARIMA-ANN

#### 3.7.5.1 Decomposition Additive

**Hypothese :**
$$y_t = L_t + N_t + \varepsilon_t$$

ou :
- $L_t$ = composante lineaire (capturee par ARIMA)
- $N_t$ = composante non-lineaire (capturee par ANN)
- $\varepsilon_t$ = bruit residuel

#### 3.7.5.2 Procedure en Trois Etapes

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    MODELE HYBRIDE ARIMA-ANN                                  │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ETAPE 1: MODELISATION ARIMA                                                │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  Prix P_t ─────▶ ARIMA(p,d,q) ─────▶ Predictions L̂_t               │   │
│  │                                                                      │   │
│  │  Capture: Tendances lineaires, autocorrelation                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                                    ▼                                         │
│  ETAPE 2: EXTRACTION DES RESIDUS                                            │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  e_t = P_t - L̂_t                                                    │   │
│  │                                                                      │   │
│  │  Les residus contiennent la non-linearite non capturee               │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                                    ▼                                         │
│  ETAPE 3: MODELISATION ANN DES RESIDUS                                      │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  e_t ─────▶ ANN([e_{t-1}, ..., e_{t-k}]) ─────▶ N̂_t                │   │
│  │                                                                      │   │
│  │  Capture: Patterns non-lineaires, interactions complexes             │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                         │
│                                    ▼                                         │
│  PREDICTION FINALE                                                           │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │  P̂_t = L̂_t + N̂_t                                                  │   │
│  │                                                                      │   │
│  │  Combine le meilleur des deux mondes                                 │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

#### 3.7.5.3 Scenarios Hybrides Testes

| Scenario | ARIMA | ANN | Dropout | Description |
|----------|-------|-----|---------|-------------|
| Hybrid_1 | (1,1,1) | [64] | 0.1 | Baseline hybride |
| Hybrid_2 | (2,1,1) | [64, 32] | 0.2 | AR etendu + 2 couches |
| Hybrid_3 | (1,1,2) | [128, 64] | 0.2 | MA etendu + haute capacite |

---

### 3.7.6 Modele Regime-Hybrid

#### 3.7.6.1 Motivation

Les marches financiers alternent entre differents regimes de volatilite. Un modele adaptatif aux regimes peut mieux capturer ces dynamiques.

#### 3.7.6.2 Detection des Regimes de Volatilite

**Volatilite realisee sur 21 jours :**
$$\sigma_t^{21} = \sqrt{\frac{1}{21}\sum_{i=0}^{20}r_{t-i}^2} \times \sqrt{252}$$

**Classification binaire des regimes :**
$$\text{Regime}_t = \begin{cases} 1 & \text{si } \sigma_t^{21} > \text{median}(\sigma^{21}) \quad \text{(Haute volatilite)} \\ 0 & \text{sinon} \quad \text{(Basse volatilite)} \end{cases}$$

#### 3.7.6.3 Features du Modele Regime-Hybrid (12 features)

| Feature | Formule | Description |
|---------|---------|-------------|
| Lags 1-10 | $P_{norm,t-1}, ..., P_{norm,t-10}$ | 10 retards des prix normalises |
| Volatilite 21j | $\sigma_t^{21}$ | Volatilite realisee annualisee |
| Indicateur regime | $\mathbf{1}_{\sigma_t > median}$ | Binaire haute/basse vol |

#### 3.7.6.4 Scenarios Regime-Hybrid Testes

| Scenario | Architecture | Dropout | Description |
|----------|--------------|---------|-------------|
| Regime_1 | [64] | 0.1 | 1 couche |
| Regime_2 | [64, 32] | 0.2 | 2 couches |
| Regime_3 | [128, 64] | 0.2 | 2 couches, haute capacite |

---

## 3.8 Metriques d'Evaluation

### 3.8.1 Root Mean Square Error (RMSE)

$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(P_i - \hat{P}_i)^2}$$

**Interpretation :**
- Mesure l'ecart-type des erreurs de prediction
- **En dollars ($)** pour les prix de cloture
- Penalise fortement les grandes erreurs (terme quadratique)

**Exemple :** RMSE = $45.23 signifie que l'erreur moyenne est de 45.23 dollars

### 3.8.2 Mean Absolute Error (MAE)

$$MAE = \frac{1}{N}\sum_{i=1}^{N}|P_i - \hat{P}_i|$$

**Interpretation :**
- Erreur moyenne en valeur absolue
- **En dollars ($)** pour les prix de cloture
- Plus robuste aux valeurs extremes que RMSE

### 3.8.3 Mean Absolute Percentage Error (MAPE)

$$MAPE = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{P_i - \hat{P}_i}{P_i}\right|$$

**Interpretation :**
- Erreur relative en pourcentage
- Independante de l'echelle des prix
- Permet la comparaison entre indices differents

### 3.8.4 Directional Accuracy (DA)

$$DA = \frac{100\%}{N-1}\sum_{i=2}^{N}\mathbf{1}_{sign(\Delta P_i) = sign(\Delta \hat{P}_i)}$$

ou $\Delta P_i = P_i - P_{i-1}$ et $\Delta \hat{P}_i = \hat{P}_i - P_{i-1}$

**Interpretation :**
- Pourcentage de predictions avec la bonne direction (hausse/baisse)
- **DA > 50%** suggere une capacite predictive superieure au hasard
- Metrique critique pour les strategies de trading

### 3.8.5 Implementation des Metriques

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
    dict : metrics dictionary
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
        'RMSE': rmse,      # USD
        'MAE': mae,        # USD
        'MAPE': mape,      # %
        'Dir_Accuracy': da # %
    }
```

---

## 3.9 Protocole Experimental

### 3.9.1 Division des Donnees

| Ensemble | Proportion | Periode Approximative | Utilisation |
|----------|------------|----------------------|-------------|
| **Entrainement** | 70% | 2003-2018 | Apprentissage des parametres |
| **Validation** | 15% | 2018-2021 | Selection des hyperparametres, early stopping |
| **Test** | 15% | 2021-2025 | Evaluation finale (donnees jamais vues) |

**Important :** La division respecte l'ordre temporel (pas de melange aleatoire) pour eviter le look-ahead bias.

### 3.9.2 Early Stopping

```python
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-6
    )
]
```

### 3.9.3 Reproductibilite

```python
import numpy as np
import tensorflow as tf
import random

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)

# Pour GPU
tf.config.experimental.enable_op_determinism()
```

---

## 3.10 Resume des Scenarios Testes

| Modele | Nb Scenarios | Architectures | Dropout | Description |
|--------|--------------|---------------|---------|-------------|
| **SARIMAX** | 3 | (1,1,1), (2,1,1), (1,1,2) | N/A | Modele lineaire baseline |
| **LSTM** | 3 | [64], [128,64], [150,100] | 0.2-0.3 | Memoire longue |
| **ANN-LM** | 3 | [32], [64,32], [128,64] | N/A | Convergence rapide |
| **ANN-BR** | 3 | [64], [64,32], [128,64] | 0.1-0.2 | Regularisation auto |
| **Hybride** | 3 | ARIMA + ANN | 0.1-0.2 | Lineaire + non-lineaire |
| **Regime-Hybrid** | 3 | [64], [64,32], [128,64] | 0.1-0.2 | Adaptatif aux regimes |

**Total : 18 scenarios testes** (avec variations de parametres : ~30 configurations)

---

## 3.11 Visualisation des Resultats avec Periodes de Crise

### 3.11.1 Codes Couleurs des Crises

Tous les graphiques de prediction incluent des zones ombrees colorees :

| Crise | Periode | Couleur | Code Hex |
|-------|---------|---------|----------|
| Crise Financiere Globale | 2007-12 a 2009-06 | Rouge | #FF6B6B |
| Crise Dette Europeenne | 2010-04 a 2012-07 | Jaune | #FFE66D |
| Pandemie COVID-19 | 2020-02 a 2020-06 | Turquoise | #4ECDC4 |
| Incertitude Post-COVID | 2022-01 a 2022-12 | Vert clair | #95E1D3 |

### 3.11.2 Implementation

```python
import matplotlib.pyplot as plt
import pandas as pd

def add_crisis_shading(ax, date_index):
    """Ajoute les zones de crise colorees au graphique."""
    crisis_config = {
        'Global Financial Crisis': {
            'dates': ('2007-12-01', '2009-06-30'),
            'color': '#FF6B6B'
        },
        'European Debt Crisis': {
            'dates': ('2010-04-01', '2012-07-31'),
            'color': '#FFE66D'
        },
        'COVID-19 Pandemic': {
            'dates': ('2020-02-01', '2020-06-30'),
            'color': '#4ECDC4'
        },
        'Post-COVID Uncertainty': {
            'dates': ('2022-01-01', '2022-12-31'),
            'color': '#95E1D3'
        }
    }

    for crisis_name, config in crisis_config.items():
        start = pd.to_datetime(config['dates'][0])
        end = pd.to_datetime(config['dates'][1])

        # Verifier que les dates sont dans la plage
        if start <= date_index.max() and end >= date_index.min():
            ax.axvspan(start, end, alpha=0.25,
                      color=config['color'],
                      label=crisis_name)
```

---

## 3.12 Synthese de la Methodologie

Cette etude adopte une approche comparative rigoureuse pour evaluer la capacite predictive de six familles de modeles sur les **prix de cloture** des indices boursiers americains et du G7.

**Elements cles :**

1. **Cible de prediction** : Closing Price (USD), pas les log-returns
2. **Donnees** : 22+ ans (2003-2025) couvrant 4 crises majeures
3. **Preprocessing** : Normalisation Min-Max, scaler sur train uniquement
4. **Tests statistiques** : ADF, KPSS, PP, ARCH, GARCH, Ljung-Box
5. **Detection de regimes** : Markov Switching, Bai-Perron/PELT
6. **Modeles** : 6 familles x 3 scenarios = **18+ configurations testees**
7. **Evaluation** : RMSE ($), MAE ($), MAPE (%), DA (%)
8. **Validation** : Split temporel 70/15/15, early stopping
9. **Visualisation** : Zones de crise colorees sur tous les graphiques

L'objectif est d'identifier l'architecture optimale combinant **precision predictive** (faible RMSE) et **robustesse directionnelle** (DA > 50%) en periodes d'incertitude economique.
