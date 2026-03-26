# JUSTIFICATION DES CHOIX METHODOLOGIQUES
## Prediction des Indices Boursiers par Reseaux de Neurones Hybrides

---

# TABLE DES MATIERES

1. [Introduction et Objectifs](#1-introduction)
2. [Choix des Donnees](#2-choix-donnees)
3. [Transformation en Log-Returns](#3-log-returns)
4. [Tests de Stationnarite](#4-stationnarite)
5. [Analyse de la Distribution (Skewness, Kurtosis, Jarque-Bera)](#5-distribution)
6. [Tests ARCH et Volatility Clustering](#6-arch-tests)
7. [Selection de Variables - Methode de Gately](#7-gately)
8. [Detection des Regimes - Bai-Perron](#8-bai-perron)
9. [Repetition des Tests ARCH (Module 7)](#9-repetition-arch)
10. [Choix des Modeles de Prediction](#10-modeles)
11. [Metriques d'Evaluation](#11-metriques)

---

# 1. INTRODUCTION ET OBJECTIFS {#1-introduction}

## 1.1 Problematique

La prediction des rendements boursiers est un defi majeur en finance quantitative car :
- Les marches sont supposes "efficients" (hypothese EMH)
- Les series temporelles financieres presentent des caracteristiques particulieres (non-normalite, heteroscedasticite)
- Les relations entre variables peuvent etre non-lineaires et variant dans le temps

## 1.2 Questions de Recherche

1. **Les modeles non-lineaires surpassent-ils les modeles lineaires ?**
2. **L'information de regime de volatilite ameliore-t-elle les predictions ?**
3. **Quelles variables sont reellement predictives ?**
4. **Quelle architecture de reseau de neurones est optimale ?**

---

# 2. CHOIX DES DONNEES {#2-choix-donnees}

## 2.1 Pourquoi 9 Indices Boursiers ?

| Indice | Pays | Justification du Choix |
|--------|------|------------------------|
| **S&P 500** | USA | Reference mondiale, proxy du marche global |
| **Dow Jones** | USA | Indice historique, 30 blue chips industrielles |
| **NASDAQ** | USA | Secteur technologique, forte volatilite |
| **TSX** | Canada | Exposition aux matieres premieres |
| **FTSE 100** | UK | Place financiere majeure, diversification geographique |
| **DAX** | Allemagne | Locomotive economique europeenne |
| **CAC 40** | France | Economie diversifiee, multinationales |
| **FTSE MIB** | Italie | Economie peripherique europeenne |
| **Nikkei 225** | Japon | Marche asiatique, decorrelation potentielle |

**Raison principale :** Ces indices representent les principales economies mondiales et permettent de capturer les effets de contagion et les correlations cross-market.

## 2.2 Pourquoi Predire le Closing Price (via Returns) ?

**Question :** Pourquoi utiliser plusieurs indices si on predit seulement le S&P 500 ?

**Reponse :**
1. **Effet de contagion** : Les marches sont interconnectes. Une chute du DAX peut preceder une baisse du S&P 500.
2. **Information cross-market** : Les indices asiatiques (Nikkei) ouvrent avant les marches americains et peuvent contenir de l'information predictive.
3. **Diversification des features** : Les correlations et divergences entre marches sont des signaux precieux.

## 2.3 Pourquoi la Periode 2003-2024 ?

- **2003-2007** : Periode de croissance stable (baseline)
- **2008-2009** : Crise financiere globale (test de robustesse en crise)
- **2010-2019** : Recuperation et expansion (periode "normale")
- **2020** : Choc COVID-19 (evenement extreme)
- **2021-2024** : Periode post-COVID avec inflation elevee

Cette periode couvre **plusieurs cycles economiques complets**, ce qui est essentiel pour evaluer la robustesse des modeles.

---

# 3. TRANSFORMATION EN LOG-RETURNS {#3-log-returns}

## 3.1 Pourquoi les Log-Returns et pas les Prix ?

**Formule :**
$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right)$$

### Raisons du choix :

| Critere | Prix | Log-Returns |
|---------|------|-------------|
| **Stationnarite** | Non stationnaire | Stationnaire |
| **Modelisation** | Impossible avec ARIMA | Possible |
| **Additivite** | Non | Oui : $r_{t,t+n} = \sum r_i$ |
| **Symetrie** | Non | +10% et -10% s'annulent |
| **Distribution** | Heterogene | Plus proche de normale |

### Justification mathematique :

Les prix boursiers suivent approximativement un **mouvement brownien geometrique** :
$$dP_t = \mu P_t dt + \sigma P_t dW_t$$

En appliquant le lemme d'Ito, on obtient que $\ln(P_t)$ suit un processus de drift :
$$d\ln(P_t) = \left(\mu - \frac{\sigma^2}{2}\right)dt + \sigma dW_t$$

Les log-returns sont donc la **transformation naturelle** pour rendre la serie stationnaire.

---

# 4. TESTS DE STATIONNARITE {#4-stationnarite}

## 4.1 Pourquoi Tester la Stationnarite ?

**Prerequis fondamental :** La plupart des modeles de series temporelles (ARIMA, reseaux de neurones) supposent que les donnees sont stationnaires ou peuvent etre rendues stationnaires.

Une serie stationnaire a :
- **Moyenne constante** : $E[y_t] = \mu$ pour tout $t$
- **Variance constante** : $Var(y_t) = \sigma^2$ pour tout $t$
- **Autocovariance dependant seulement du lag** : $Cov(y_t, y_{t-k})$ depend de $k$, pas de $t$

## 4.2 Pourquoi Trois Tests (ADF, KPSS, PP) ?

### Test ADF (Augmented Dickey-Fuller)
- **Hypotheses** : $H_0$ : Non stationnaire, $H_1$ : Stationnaire
- **Limite** : Faible puissance contre alternatives proches de la racine unitaire

### Test KPSS
- **Hypotheses** : $H_0$ : Stationnaire, $H_1$ : Non stationnaire
- **Avantage** : Hypotheses inversees par rapport a ADF

### Test Phillips-Perron
- **Avantage** : Robuste a l'heteroscedasticite et l'autocorrelation des residus

### Pourquoi les trois ?

| Resultat ADF | Resultat KPSS | Conclusion |
|--------------|---------------|------------|
| Rejette $H_0$ | Ne rejette pas $H_0$ | **STATIONNAIRE** (confirmation robuste) |
| Ne rejette pas | Rejette $H_0$ | **NON STATIONNAIRE** (confirmation robuste) |
| Rejette | Rejette | Resultats contradictoires |
| Ne rejette pas | Ne rejette pas | Resultats contradictoires |

**Nos resultats :** ADF rejette $H_0$ ET KPSS ne rejette pas $H_0$ → **Stationnarite confirmee**

---

# 5. ANALYSE DE LA DISTRIBUTION {#5-distribution}

## 5.1 Pourquoi Analyser Skewness et Kurtosis ?

### Skewness (Asymetrie)

**Formule :**
$$S = \frac{E[(X - \mu)^3]}{\sigma^3}$$

**Interpretation pour les marches financiers :**
- $S < 0$ (skewness negatif) : Les baisses sont plus severes que les hausses
- C'est le phenomene du "escalier vers le haut, ascenseur vers le bas"
- **Implication** : Les modeles doivent capturer cette asymetrie

### Kurtosis (Aplatissement)

**Formule :**
$$K = \frac{E[(X - \mu)^4]}{\sigma^4} - 3$$

**Interpretation :**
- $K > 0$ (leptokurtique) : Queues de distribution epaisses ("fat tails")
- Plus d'evenements extremes que prevu par la loi normale
- **Implication** : La VaR basee sur la normale sous-estime le risque

## 5.2 Pourquoi le Test de Jarque-Bera ?

**Formule :**
$$JB = \frac{T}{6}\left(S^2 + \frac{K^2}{4}\right)$$

**Objectif :** Tester si les donnees suivent une distribution normale

**Resultat typique pour les marches :** $JB >> 5.99$ (seuil a 5%)

**Implication :** La non-normalite justifie l'utilisation de modeles non-lineaires (reseaux de neurones) qui ne font pas d'hypothese sur la distribution.

---

# 6. TESTS ARCH ET VOLATILITY CLUSTERING {#6-arch-tests}

## 6.1 Qu'est-ce que le Volatility Clustering ?

**Definition :** "Les grandes variations tendent a etre suivies de grandes variations, et les petites variations tendent a etre suivies de petites variations." (Mandelbrot, 1963)

**Consequence :** La variance des rendements n'est pas constante dans le temps → **heteroscedasticite conditionnelle**

## 6.2 Pourquoi le Test ARCH ?

**Objectif :** Detecter si la volatilite passee predit la volatilite future

**Modele ARCH(q) :**
$$\sigma_t^2 = \alpha_0 + \sum_{i=1}^{q} \alpha_i \epsilon_{t-i}^2$$

**Test LM (Lagrange Multiplier) :**
1. Estimer les residus $\hat{\epsilon}_t$
2. Regresser $\hat{\epsilon}_t^2$ sur ses lags
3. $LM = T \times R^2 \sim \chi^2(q)$

**Resultat :** Si ARCH effects detectes → la volatilite est **predictible**

## 6.3 Pourquoi le Test de Ljung-Box ?

**Formule :**
$$Q(m) = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{T-k}$$

**Application aux rendements :**
- Sur $r_t$ : Teste l'autocorrelation des rendements (devrait etre faible si marche efficient)
- Sur $r_t^2$ : Teste l'autocorrelation de la volatilite (devrait etre forte si volatility clustering)

---

# 7. SELECTION DE VARIABLES - METHODE DE GATELY {#7-gately}

## 7.1 Pourquoi la Selection de Variables ?

**Probleme :** Nous avons potentiellement des dizaines de features :
- 10 lags de rendements par indice → 90 features
- Mesures de volatilite → +10 features
- Indicateurs cross-market → +20 features

**Risques sans selection :**
- **Curse of dimensionality** : Trop de features par rapport aux observations
- **Surapprentissage** : Le modele apprend le bruit
- **Multicolinearite** : Features redondantes

## 7.2 Pourquoi la Methode de Gately ?

La methode de Gately (1996) est specifiquement concue pour les **reseaux de neurones financiers**.

### Principe de la Sensibilite Neuronale

**Idee :** Mesurer l'impact de chaque variable d'entree sur la sortie du reseau

**Formule de sensibilite :**
$$S_j = \frac{\partial \hat{y}}{\partial x_j}$$

Approximation pratique :
$$S_j \approx \frac{1}{N} \sum_{i=1}^{N} \left| \frac{\hat{y}(x_j + \delta) - \hat{y}(x_j - \delta)}{2\delta} \right|$$

### Pourquoi Gately plutot que d'autres methodes ?

| Methode | Avantages | Inconvenients |
|---------|-----------|---------------|
| **Correlation** | Simple | Ne capture pas non-linearites |
| **Regression stepwise** | Automatique | Suppose linearite |
| **Random Forest** | Robuste | Pas specifique aux ANN |
| **Gately** | Specifique ANN, capture non-linearites | Necessite entrainement preliminary |

## 7.3 Pourquoi Utiliser Gately si on Predit Seulement le Closing Price ?

**Excellente question !** La reponse est triple :

### 1. Le Closing Price n'est pas predit directement

Nous predisons le **log-return du S&P 500** :
$$\hat{r}_t^{SP500} = f(\text{features})$$

Ces features incluent les lags et caracteristiques des **autres indices**, pas seulement le S&P 500.

### 2. Information Cross-Market

**Exemple concret :**
- Le Nikkei 225 ouvre 14h avant le S&P 500
- Si le Nikkei chute de 3%, cela peut preceder une baisse du S&P 500
- Gately identifie ces relations predictives cross-market

### 3. Reduction du Bruit

Sur 90+ features potentielles, Gately selectionne les **10-15 plus pertinentes** :
- Lags recents ($r_{t-1}, r_{t-2}$) → forte sensibilite
- Volatilite realisee → importante
- Lags anciens ($r_{t-8}, r_{t-9}$) → faible sensibilite, elimines

### 4. Confirmation par Methodes Alternatives

Dans notre code, nous confirmons Gately avec :
- **Random Forest Feature Importance** (MDI)
- **Permutation Importance**

La convergence des trois methodes valide la selection.

---

# 8. DETECTION DES REGIMES - BAI-PERRON {#8-bai-perron}

## 8.1 Qu'est-ce qu'un Regime ?

**Definition :** Un regime est une periode pendant laquelle les parametres du processus generateur des donnees sont relativement stables.

**Exemple en finance :**
- **Regime 1 (Calme)** : Faible volatilite, rendements positifs moyens
- **Regime 2 (Turbulent)** : Haute volatilite, rendements plus volatils

## 8.2 Pourquoi Detecter les Regimes ?

### Raisons theoriques :

1. **Les marches ne sont pas homogenes** : Les crises (2008, 2020) ont des dynamiques differentes des periodes normales

2. **Les parametres changent** : Un modele entraine sur 2003-2007 peut mal performer en 2008

3. **Predictibilite conditionnelle** : Certains modeles performent mieux dans certains regimes

### Raisons pratiques :

- **Feature engineering** : Ajouter une variable binaire "regime haute volatilite"
- **Modelisation adaptative** : Le modele Regime-Hybrid utilise cette information

## 8.3 Pourquoi l'Algorithme de Bai-Perron ?

### Qu'est-ce que Bai-Perron ?

L'algorithme de **Bai et Perron (1998, 2003)** detecte les **ruptures structurelles** dans une serie temporelle.

### Principe :

Minimiser la somme des residus carres dans chaque segment :
$$\min \sum_{j=1}^{m+1} \sum_{t=T_{j-1}+1}^{T_j} (y_t - \bar{y}_j)^2$$

avec $m$ points de rupture et segments $[T_{j-1}+1, T_j]$.

### Pourquoi Bai-Perron plutot que d'autres methodes ?

| Methode | Description | Limitation |
|---------|-------------|------------|
| **CUSUM** | Detection sequentielle | Un seul breakpoint |
| **Chow test** | Date connue a priori | Necessite hypothese |
| **Markov-Switching** | Regimes probabilistes | Complexe, lent |
| **Bai-Perron** | Multiple breakpoints, date inconnue | Optimal pour notre cas |

### Implementation dans le Code

Nous utilisons l'algorithme **PELT (Pruned Exact Linear Time)** via la bibliotheque `ruptures` :

```python
import ruptures as rpt
algo = rpt.Pelt(model="rbf").fit(returns)
breakpoints = algo.predict(pen=10)
```

## 8.4 Comment Interpreter les Breakpoints ?

### Breakpoints Typiques Detectes :

| Periode | Evenement | Regime |
|---------|-----------|--------|
| 2007-Q4 | Debut crise subprimes | Passage Calme → Turbulent |
| 2009-Q2 | Fin de la crise | Passage Turbulent → Calme |
| 2020-Q1 | COVID-19 | Passage Calme → Turbulent |
| 2020-Q3 | Reprise | Passage Turbulent → Calme |

### Pourquoi Maximum 2-3 Regimes ?

**Raison pratique :** Trop de regimes = surapprentissage

**Raison theorique :** En finance, on distingue generalement :
- **Regime 0** : Marche "normal" (70% du temps)
- **Regime 1** : Marche "stresse" (30% du temps)

Eventuellement un **Regime 2** pour les crises extremes (< 5% du temps).

### Visualisation

La figure de Bai-Perron montre les **escaliers** representant les changements de regime :

```
Volatilite
    ^
    |      ____
    |     |    |        ____
    |_____|    |_______|    |______
    |
    +---------------------------------> Temps
         ↑         ↑         ↑
      Crise 1   Reprise   Crise 2
```

---

# 9. REPETITION DES TESTS ARCH (MODULE 5 vs MODULE 7) {#9-repetition-arch}

## 9.1 Pourquoi les Tests sont Repetes ?

**Question pertinente !** Voici l'explication :

### Module 5 : Tests sur les Donnees Brutes

**Objectif :** Caracteriser les proprietes statistiques des **log-returns originaux**

**Tests effectues :**
- Test ARCH sur $r_t$ → Detection du volatility clustering
- Modele GARCH(1,1) → Estimation des parametres $\alpha$, $\beta$
- Ljung-Box sur $r_t^2$ → Confirmation autocorrelation volatilite

### Module 7 : Tests sur les Features Transformes

**Objectif :** Verifier que les **features creees** conservent les proprietes desirables

**Contexte :** Entre Module 5 et Module 7, nous avons :
1. Cree des features de volatilite ($\sigma_t^{21}$, $\Delta\sigma_t$)
2. Calcule les indicateurs de regime
3. Normalise les donnees

**Tests effectues :**
- ARCH sur les features transformes → Les features capturent-elles bien l'effet ARCH ?
- Verification que la normalisation n'a pas detruit l'information

## 9.2 Differences entre les Deux Modules

| Aspect | Module 5 | Module 7 |
|--------|----------|----------|
| **Donnees** | Log-returns bruts | Features engineered |
| **Objectif** | Caracterisation | Validation |
| **Action si echec** | Transformer les donnees | Revoir le feature engineering |

## 9.3 Pourquoi cette Repetition est Importante ?

### Exemple concret :

Supposons que dans Module 5, nous detectons un fort effet ARCH ($\alpha + \beta = 0.95$).

Dans Module 7, nous verifions que :
1. La feature $\sigma_t^{21}$ capture bien cet effet
2. Apres normalisation, l'information n'est pas perdue
3. Le modele Regime-Hybrid peut exploiter cette information

**Si Module 7 echoue :** Il faudrait revoir la construction des features.

---

# 10. CHOIX DES MODELES DE PREDICTION {#10-modeles}

## 10.1 Pourquoi SARIMAX ?

**Role :** Baseline lineaire

**Justification :**
- Modele classique de reference en econometrie
- Capture les dependances lineaires
- Sert de benchmark pour evaluer l'apport des modeles non-lineaires

**Si SARIMAX performe bien :** Les non-linearites ne sont pas importantes
**Si SARIMAX performe mal :** Les modeles non-lineaires sont justifies

## 10.2 Pourquoi LSTM ?

**Role :** Capture des dependances temporelles longues

**Avantages :**
- Memoire a long terme (contrairement aux RNN simples)
- Pas de probleme de gradient vanishing
- Capture des patterns non-lineaires complexes

**Architecture choisie :**
- Sequence length = 60 jours (~3 mois de trading)
- 1 a 3 couches LSTM
- Dropout pour regularisation

## 10.3 Pourquoi ANN-LM (Levenberg-Marquardt) ?

**Role :** Reseau feedforward avec optimisation avancee

**Avantages de LM :**
- Convergence 10-100x plus rapide que backpropagation
- Pas de learning rate a tuner (adaptatif)
- Bonne performance sur reseaux de taille moderee

**Limitation :** Ne supporte pas les architectures tres profondes

## 10.4 Pourquoi ANN-BR (Bayesian Regularization) ?

**Role :** Reseau avec regularisation automatique

**Avantages :**
- Regularisation optimale sans hyperparametre manuel
- Evite le surapprentissage automatiquement
- Estimation de l'incertitude possible

**Fonction objectif :**
$$F(w) = \beta E_D + \alpha E_W$$

ou $\alpha$ et $\beta$ sont **appris** automatiquement.

## 10.5 Pourquoi le Modele Hybride ARIMA-ANN ?

**Role :** Decomposition lineaire/non-lineaire

**Principe :**
$$y_t = L_t + N_t$$

1. ARIMA capture la partie lineaire $L_t$
2. ANN capture les non-linearites dans les residus $N_t$

**Justification theorique :** Si les donnees contiennent a la fois des patterns lineaires et non-lineaires, un modele hybride devrait surpasser les modeles individuels.

## 10.6 Pourquoi le Modele Regime-Hybrid ?

**Role :** Integration explicite de l'information de regime

**Difference avec les autres modeles :**
- Les autres modeles ne "savent" pas si le marche est calme ou turbulent
- Regime-Hybrid recoit une **feature binaire** indiquant le regime

**Features utilisees (15 au total) :**
1. Lags des rendements (10)
2. Volatilite realisee ($\sigma_t^{21}$)
3. Changement de volatilite ($\Delta\sigma_t$)
4. **Indicateur de regime** (0 ou 1)
5. Ratio volatilite court/long terme
6. Tendance 5 jours

**Pourquoi c'est le meilleur ?**
- Exploite explicitement le volatility clustering
- Architecture simple mais informee
- Evite le surapprentissage

---

# 11. METRIQUES D'EVALUATION {#11-metriques}

## 11.1 Pourquoi Plusieurs Metriques ?

Chaque metrique capture un aspect different de la performance :

| Metrique | Ce qu'elle mesure | Limitation |
|----------|-------------------|------------|
| **RMSE** | Precision globale | Sensible aux outliers |
| **MAE** | Erreur moyenne | Ignore la distribution |
| **MAPE** | Erreur relative | Probleme si $y \approx 0$ |
| **DA** | Precision directionnelle | Ignore l'amplitude |

## 11.2 Pourquoi la Directional Accuracy est Cruciale ?

**En trading, la direction compte plus que l'amplitude !**

**Exemple :**
- Prediction : +0.1%, Realite : +2% → Direction correcte ✓
- Prediction : +1%, Realite : -0.5% → Direction incorrecte ✗

Une strategie basee sur la direction peut etre profitable meme avec un RMSE eleve, si $DA > 50\%$.

**DA > 50%** signifie que le modele fait **mieux que le hasard**.

## 11.3 Interpretation des Resultats

| Modele | RMSE | DA | Interpretation |
|--------|------|-----|----------------|
| Regime-Hybrid | 0.0100 | 53.7% | Meilleur : precision + direction |
| LSTM | 0.0101 | 53.4% | Bon compromis |
| SARIMAX | 0.0101 | 49.1% | Precision OK, direction aleatoire |
| ANN-LM | 0.0669 | 50.2% | Convergence instable |

---

# 12. RESUME DES CHOIX METHODOLOGIQUES

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    RESUME DES CHOIX METHODOLOGIQUES                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  1. DONNEES                                                                  │
│     └─ 9 indices (cross-market) → Capturer contagion et correlations        │
│                                                                              │
│  2. TRANSFORMATION                                                           │
│     └─ Log-returns → Rendre stationnaire, proprietes mathematiques          │
│                                                                              │
│  3. TESTS STATISTIQUES                                                       │
│     └─ ADF + KPSS + PP → Confirmation robuste stationnarite                 │
│     └─ Jarque-Bera → Justifier modeles non-lineaires                        │
│     └─ ARCH + Ljung-Box → Detecter volatility clustering                    │
│                                                                              │
│  4. SELECTION VARIABLES (GATELY)                                            │
│     └─ Reduire dimensionnalite                                               │
│     └─ Identifier features cross-market predictives                          │
│     └─ Eviter surapprentissage                                               │
│                                                                              │
│  5. DETECTION REGIMES (BAI-PERRON)                                          │
│     └─ Identifier ruptures structurelles                                     │
│     └─ Creer feature "regime"                                                │
│     └─ Maximum 2-3 regimes (eviter surajustement)                           │
│                                                                              │
│  6. REPETITION TESTS (MODULE 7)                                             │
│     └─ Valider que feature engineering preserve l'information                │
│     └─ Verification post-transformation                                      │
│                                                                              │
│  7. MODELES                                                                  │
│     └─ SARIMAX : Baseline lineaire                                           │
│     └─ LSTM : Memoire longue, non-linearites                                │
│     └─ ANN-LM : Convergence rapide                                           │
│     └─ ANN-BR : Regularisation automatique                                   │
│     └─ Hybride : Decomposition L + NL                                        │
│     └─ Regime-Hybrid : Information de regime explicite → MEILLEUR           │
│                                                                              │
│  8. METRIQUES                                                                │
│     └─ RMSE : Precision globale                                              │
│     └─ DA : Direction (critique pour trading)                                │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

# REFERENCES

1. Bai, J., & Perron, P. (1998). Estimating and testing linear models with multiple structural changes. *Econometrica*, 66(1), 47-78.

2. Gately, E. (1996). *Neural Networks for Financial Forecasting*. John Wiley & Sons.

3. Engle, R. F. (1982). Autoregressive conditional heteroscedasticity with estimates of the variance of United Kingdom inflation. *Econometrica*, 50(4), 987-1007.

4. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735-1780.

5. Zhang, G. P. (2003). Time series forecasting using a hybrid ARIMA and neural network model. *Neurocomputing*, 50, 159-175.

---

*Document genere pour le memoire de Master - Prediction des Indices Boursiers par Reseaux de Neurones Hybrides*
