# CHAPITRE 3 : METHODOLOGIE

## 3.1 Introduction

Ce chapitre presente en detail la methodologie adoptee pour la prediction des indices boursiers americains et du G7 en utilisant des modeles de reseaux de neurones hybrides. Notre approche comparative evalue six familles de modeles : SARIMAX, LSTM, ANN avec algorithme de Levenberg-Marquardt (ANN-LM), ANN avec Regularisation Bayesienne (ANN-BR), le modele Hybride ARIMA-ANN, et le modele Regime-Hybrid. L'objectif est d'identifier l'architecture optimale pour la prediction des rendements en periodes d'incertitude economique.

---

## 3.2 Collecte et Description des Donnees

### 3.2.1 Source des Donnees

Les donnees historiques proviennent de Yahoo Finance, accessibles via la bibliotheque Python `yfinance`. Cette source offre des donnees ajustees pour les dividendes et les splits d'actions, garantissant la coherence des series temporelles.

### 3.2.2 Indices Boursiers Etudies

Notre etude couvre neuf indices majeurs representant les economies du G7 et les marches americains :

| Categorie | Indice | Ticker | Pays | Description |
|-----------|--------|--------|------|-------------|
| **Marches US** | S&P 500 | ^GSPC | USA | 500 plus grandes capitalisations americaines |
| | Dow Jones | ^DJI | USA | 30 blue chips industrielles |
| | NASDAQ | ^IXIC | USA | Indice technologique |
| **Marches G7** | TSX Composite | ^GSPTSE | Canada | Bourse de Toronto |
| | FTSE 100 | ^FTSE | Royaume-Uni | 100 premieres capitalisations londoniennes |
| | DAX | ^GDAXI | Allemagne | 40 entreprises Francfort |
| | CAC 40 | ^FCHI | France | 40 entreprises Euronext Paris |
| | FTSE MIB | FTSEMIB.MI | Italie | Bourse de Milan |
| | Nikkei 225 | ^N225 | Japon | Bourse de Tokyo |

### 3.2.3 Periode d'Etude

**Periode complete :** 1er janvier 2003 - 31 decembre 2024

Cette periode de 22 ans capture plusieurs regimes de marche distincts :

| Periode | Dates | Caracteristiques |
|---------|-------|------------------|
| Reprise post-bulle internet | 2003-2007 | Croissance stable, faible volatilite |
| Crise financiere mondiale | 2007-2009 | Effondrement systemique, volatilite extreme |
| Crise de la dette europeenne | 2010-2012 | Instabilite zone euro |
| Marche haussier | 2013-2019 | Croissance prolongee, faible volatilite |
| Pandemie COVID-19 | 2020 | Choc exogene, volatilite record |
| Incertitude post-COVID | 2021-2024 | Inflation, guerre Russie-Ukraine |

### 3.2.4 Periodes de Crise Identifiees

Pour l'analyse de robustesse, nous identifions formellement quatre periodes de crise :

```
CRISIS_PERIODS = {
    "Crise Financiere Mondiale": ("2007-12-01", "2009-06-30"),
    "Crise Dette Europeenne": ("2010-04-01", "2012-07-31"),
    "Pandemie COVID-19": ("2020-02-01", "2020-06-30"),
    "Incertitude Post-COVID": ("2022-01-01", "2022-12-31")
}
```

---

## 3.3 Preprocessing des Donnees

### 3.3.1 Transformation en Log-Returns

Les prix de cloture ajustes $P_t$ sont transformes en log-returns (rendements logarithmiques) pour plusieurs raisons fondamentales :

**Formule de transformation :**

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

ou :
- $r_t$ represente le log-return au temps $t$
- $P_t$ est le prix de cloture ajuste au temps $t$
- $P_{t-1}$ est le prix de cloture ajuste au temps $t-1$

**Justifications theoriques :**

1. **Stationnarite** : Les log-returns sont generalement stationnaires (moyenne et variance constantes dans le temps), contrairement aux prix qui suivent une marche aleatoire.

2. **Additivite temporelle** : Les log-returns sont additifs sur plusieurs periodes :
$$r_{t,t+n} = \sum_{i=0}^{n-1} r_{t+i}$$

3. **Approximation normale** : Les log-returns suivent approximativement une distribution normale, facilitant l'inference statistique.

4. **Interpretation economique** : Pour de petites variations, $r_t \approx \frac{P_t - P_{t-1}}{P_{t-1}}$ (rendement simple).

### 3.3.2 Statistiques Descriptives des Rendements

Pour chaque indice, nous calculons les statistiques suivantes :

| Statistique | Formule | Interpretation |
|-------------|---------|----------------|
| Moyenne | $\bar{r} = \frac{1}{T}\sum_{t=1}^{T} r_t$ | Rendement moyen journalier |
| Ecart-type | $\sigma = \sqrt{\frac{1}{T-1}\sum_{t=1}^{T}(r_t - \bar{r})^2}$ | Volatilite journaliere |
| Asymetrie (Skewness) | $S = \frac{1}{T}\sum_{t=1}^{T}\left(\frac{r_t - \bar{r}}{\sigma}\right)^3$ | Asymetrie de la distribution |
| Kurtosis | $K = \frac{1}{T}\sum_{t=1}^{T}\left(\frac{r_t - \bar{r}}{\sigma}\right)^4 - 3$ | Epaisseur des queues (exces) |
| Rendement annualise | $R_{ann} = \bar{r} \times 252 \times 100\%$ | Performance annuelle |
| Volatilite annualisee | $\sigma_{ann} = \sigma \times \sqrt{252} \times 100\%$ | Risque annuel |

**Interpretation des moments :**
- **Asymetrie negative** ($S < 0$) : Les baisses sont plus importantes que les hausses (typique des marches actions)
- **Kurtosis positif** ($K > 0$) : Queues de distribution epaisses (leptokurtique), indiquant plus d'evenements extremes que prevu par une loi normale

### 3.3.3 Test de Normalite de Jarque-Bera

Le test de Jarque-Bera evalue si les rendements suivent une distribution normale :

**Statistique de test :**

$$JB = \frac{T}{6}\left(S^2 + \frac{K^2}{4}\right)$$

ou :
- $T$ = nombre d'observations
- $S$ = coefficient d'asymetrie
- $K$ = exces de kurtosis

**Hypotheses :**
- $H_0$ : Les donnees suivent une distribution normale
- $H_1$ : Les donnees ne suivent pas une distribution normale

**Regle de decision :** Rejet de $H_0$ si $JB > \chi^2_{2,1-\alpha}$ ou si p-value $< \alpha$ (generalement 0.05)

---

## 3.4 Tests de Stationnarite

La stationnarite est une condition prealable essentielle pour la modelisation des series temporelles. Nous utilisons deux tests complementaires.

### 3.4.1 Test de Dickey-Fuller Augmente (ADF)

Le test ADF detecte la presence d'une racine unitaire dans la serie.

**Modele de regression :**

$$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t$$

ou :
- $\Delta y_t = y_t - y_{t-1}$ est la premiere difference
- $\alpha$ est la constante (drift)
- $\beta t$ est la tendance deterministe
- $\gamma$ est le coefficient teste (racine unitaire)
- $p$ est le nombre de retards (lags) pour controler l'autocorrelation
- $\varepsilon_t$ est le terme d'erreur

**Hypotheses :**
- $H_0 : \gamma = 0$ (presence d'une racine unitaire, serie non stationnaire)
- $H_1 : \gamma < 0$ (absence de racine unitaire, serie stationnaire)

**Statistique de test :**

$$ADF = \frac{\hat{\gamma}}{SE(\hat{\gamma})}$$

**Valeurs critiques (MacKinnon) :**
| Niveau | Valeur critique |
|--------|-----------------|
| 1% | -3.43 |
| 5% | -2.86 |
| 10% | -2.57 |

**Regle de decision :** Rejet de $H_0$ si $ADF < $ valeur critique

### 3.4.2 Test KPSS (Kwiatkowski-Phillips-Schmidt-Shin)

Le test KPSS est complementaire au test ADF car il inverse les hypotheses.

**Modele :**

$$y_t = \xi t + r_t + \varepsilon_t$$

ou $r_t = r_{t-1} + u_t$ est une marche aleatoire.

**Hypotheses :**
- $H_0$ : La serie est stationnaire (autour d'une tendance deterministe)
- $H_1$ : La serie possede une racine unitaire

**Statistique de test :**

$$KPSS = \frac{1}{T^2} \sum_{t=1}^{T} \frac{S_t^2}{\hat{\sigma}^2}$$

ou $S_t = \sum_{i=1}^{t} \hat{\varepsilon}_i$ est la somme partielle des residus.

**Interpretation combinee ADF-KPSS :**

| ADF | KPSS | Conclusion |
|-----|------|------------|
| Rejet $H_0$ | Non-rejet $H_0$ | Serie stationnaire |
| Non-rejet $H_0$ | Rejet $H_0$ | Serie non stationnaire |
| Rejet $H_0$ | Rejet $H_0$ | Resultats contradictoires |
| Non-rejet $H_0$ | Non-rejet $H_0$ | Resultats contradictoires |

### 3.4.3 Test de Phillips-Perron

Alternative au test ADF, robuste a l'heteroscedasticite et l'autocorrelation.

**Statistique corrigee :**

$$Z_t = t_{\hat{\gamma}} - \frac{(\hat{\lambda}^2 - \hat{\gamma}_0^2)}{2\hat{\lambda}\hat{\sigma}} \cdot \frac{\sqrt{T}}{SE(\hat{\gamma})}$$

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

### 3.5.2 Test de Ljung-Box

Le test de Ljung-Box detecte l'autocorrelation des residus.

**Statistique Q :**

$$Q(m) = T(T+2) \sum_{k=1}^{m} \frac{\hat{\rho}_k^2}{T-k}$$

ou $\hat{\rho}_k$ est l'autocorrelation d'ordre $k$.

**Hypotheses :**
- $H_0$ : Pas d'autocorrelation jusqu'a l'ordre $m$
- $H_1$ : Presence d'autocorrelation

Sous $H_0$ : $Q(m) \sim \chi^2_m$

---

## 3.6 Modeles de Prediction

### 3.6.1 SARIMAX - Seasonal AutoRegressive Integrated Moving Average with eXogenous Variables

#### 3.6.1.1 Specification du Modele ARIMA(p,d,q)

Le modele ARIMA combine trois composantes :
- **AR(p)** : AutoRegressif d'ordre $p$
- **I(d)** : Integration (differenciation) d'ordre $d$
- **MA(q)** : Moyenne Mobile d'ordre $q$

**Forme generale :**

$$\phi_p(B)(1-B)^d y_t = c + \theta_q(B)\varepsilon_t$$

ou :
- $B$ est l'operateur de retard : $B^k y_t = y_{t-k}$
- $\phi_p(B) = 1 - \phi_1 B - \phi_2 B^2 - ... - \phi_p B^p$ (polynome AR)
- $\theta_q(B) = 1 + \theta_1 B + \theta_2 B^2 + ... + \theta_q B^q$ (polynome MA)
- $(1-B)^d$ est l'operateur de differenciation
- $c$ est la constante
- $\varepsilon_t \sim WN(0, \sigma^2)$ est un bruit blanc

**Forme developpee ARIMA(p,0,q) pour series stationnaires :**

$$y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \varepsilon_t + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j}$$

#### 3.6.1.2 Extension SARIMAX

Le modele SARIMAX ajoute une composante saisonniere et des variables exogenes :

**Notation :** SARIMAX$(p,d,q)(P,D,Q)_s$

**Equation complete :**

$$\Phi_P(B^s)\phi_p(B)(1-B)^d(1-B^s)^D y_t = c + \Theta_Q(B^s)\theta_q(B)\varepsilon_t + \beta' X_t$$

ou :
- $(P,D,Q)_s$ sont les ordres saisonniers avec periode $s$
- $\Phi_P(B^s)$ et $\Theta_Q(B^s)$ sont les polynomes saisonniers
- $X_t$ est le vecteur de variables exogenes
- $\beta$ est le vecteur de coefficients des variables exogenes

#### 3.6.1.3 Selection du Modele - Critere AIC

Le critere d'information d'Akaike (AIC) penalise la complexite du modele :

$$AIC = 2k - 2\ln(\hat{L})$$

ou :
- $k$ = nombre de parametres estimes
- $\hat{L}$ = vraisemblance maximisee

**Critere BIC (Bayesian Information Criterion) :**

$$BIC = k\ln(T) - 2\ln(\hat{L})$$

Le BIC penalise plus fortement les modeles complexes.

**Procedure de selection :**
1. Tester toutes les combinaisons $(p,q)$ pour $p,q \in \{0,1,2,3\}$
2. Exclure les combinaisons $(0,0)$
3. Selectionner le modele minimisant l'AIC

#### 3.6.1.4 Scenarios SARIMAX Testes

| Scenario | Ordre | Description |
|----------|-------|-------------|
| SARIMAX_1 | (1,0,1) | Modele simple, 1 lag AR et 1 lag MA |
| SARIMAX_2 | (2,0,2) | Modele modere, capture plus de dynamique |
| SARIMAX_3 | (3,0,3) | Modele complexe, risque de surapprentissage |

---

### 3.6.2 LSTM - Long Short-Term Memory

#### 3.6.2.1 Problematique des RNN Classiques

Les reseaux de neurones recurrents (RNN) classiques souffrent du probleme du **gradient evanescent** : lors de la retropropagation sur de longues sequences, les gradients deviennent exponentiellement petits, empechant l'apprentissage des dependances a long terme.

#### 3.6.2.2 Architecture LSTM

Le LSTM (Hochreiter & Schmidhuber, 1997) resout ce probleme grace a un mecanisme de portes (gates) controlant le flux d'information.

**Composantes principales :**
- **Etat cellulaire** $C_t$ : memoire a long terme
- **Etat cache** $h_t$ : sortie a court terme
- **Trois portes** : oubli, entree, sortie

**Porte d'oubli (Forget Gate) :**

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

Cette porte decide quelles informations de l'etat cellulaire precedent $C_{t-1}$ doivent etre oubliees. Une valeur proche de 0 signifie "oublier", proche de 1 signifie "conserver".

**Porte d'entree (Input Gate) :**

$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

- $i_t$ determine quelles nouvelles informations seront ajoutees
- $\tilde{C}_t$ est le vecteur candidat de nouvelles valeurs

**Mise a jour de l'etat cellulaire :**

$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

ou $\odot$ denote le produit element par element (Hadamard).

**Porte de sortie (Output Gate) :**

$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t \odot \tanh(C_t)$$

**Fonctions d'activation :**

- **Sigmoide** : $\sigma(x) = \frac{1}{1 + e^{-x}} \in (0,1)$
- **Tangente hyperbolique** : $\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} \in (-1,1)$

#### 3.6.2.3 Preparation des Donnees pour LSTM

**Creation de sequences glissantes :**

Les donnees sont formatees en fenetres temporelles de longueur $T$ :

$$X^{(i)} = [r_{i}, r_{i+1}, ..., r_{i+T-1}]^T \quad \rightarrow \quad y^{(i)} = r_{i+T}$$

**Parametres :**
- Longueur de sequence : $T = 60$ jours (environ 3 mois de trading)
- Format d'entree : $(N_{samples}, T, 1)$ pour donnees univariees

**Normalisation Min-Max :**

$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Appliquee sur l'ensemble d'entrainement, puis les memes parametres sont utilises pour transformer validation et test.

#### 3.6.2.4 Regularisation par Dropout

Le dropout previent le surapprentissage en desactivant aleatoirement une fraction des neurones pendant l'entrainement :

$$\tilde{h}_t = h_t \odot m_t \quad \text{ou} \quad m_t \sim Bernoulli(1-p)$$

- $p = 0.2$ (20% des neurones desactives)
- A l'inference, tous les neurones sont actifs mais les sorties sont multipliees par $(1-p)$

#### 3.6.2.5 Scenarios LSTM Testes

| Scenario | Architecture | Dropout | Description |
|----------|--------------|---------|-------------|
| LSTM_1 | [32] | 0.2 | 1 couche, 32 unites |
| LSTM_2 | [50, 25] | 0.2 | 2 couches decroissantes |
| LSTM_3 | [64, 32] | 0.2 | 2 couches, plus de capacite |

---

### 3.6.3 ANN-LM : Reseau de Neurones avec Algorithme de Levenberg-Marquardt

#### 3.6.3.1 Architecture du Perceptron Multicouche (MLP)

Le MLP est un reseau de neurones feedforward compose de :
- **Couche d'entree** : $n_{input}$ neurones (nombre de features)
- **Couches cachees** : $L$ couches de $n_l$ neurones chacune
- **Couche de sortie** : 1 neurone (regression)

**Propagation avant (Forward Pass) :**

Pour une couche $l$ :
$$z^{(l)} = W^{(l)} \cdot a^{(l-1)} + b^{(l)}$$
$$a^{(l)} = f(z^{(l)})$$

ou :
- $W^{(l)}$ est la matrice de poids de la couche $l$
- $b^{(l)}$ est le vecteur de biais
- $f$ est la fonction d'activation
- $a^{(0)} = x$ (entree)

**Fonction d'activation - Tangente hyperbolique :**

$$f(z) = \tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$$

**Derivee :** $f'(z) = 1 - \tanh^2(z)$

**Couche de sortie - Activation lineaire :**

$$\hat{y} = W^{(L)} \cdot a^{(L-1)} + b^{(L)}$$

#### 3.6.3.2 Algorithme de Levenberg-Marquardt

L'algorithme de Levenberg-Marquardt (LM) est une methode d'optimisation qui combine les avantages de la descente de gradient et de la methode de Gauss-Newton.

**Fonction objectif (somme des carres des erreurs) :**

$$E(w) = \frac{1}{2} \sum_{i=1}^{N} e_i^2 = \frac{1}{2} e^T e$$

ou $e_i = y_i - \hat{y}_i$ est l'erreur pour l'observation $i$.

**Mise a jour des poids :**

$$\Delta w = -(J^T J + \mu I)^{-1} J^T e$$

ou :
- $J$ est la matrice Jacobienne de taille $(N \times M)$
- $J_{ij} = \frac{\partial e_i}{\partial w_j}$ (derivee de l'erreur par rapport aux poids)
- $\mu$ est le parametre d'amortissement (damping factor)
- $I$ est la matrice identite
- $M$ est le nombre total de poids

**Comportement adaptatif :**

- Si $\mu \rightarrow 0$ : Methode de Gauss-Newton (convergence rapide pres du minimum)
$$\Delta w \approx -(J^T J)^{-1} J^T e$$

- Si $\mu \rightarrow \infty$ : Descente de gradient (convergence garantie loin du minimum)
$$\Delta w \approx -\frac{1}{\mu} J^T e$$

**Algorithme adaptatif :**

```
1. Initialiser mu = 0.01, nu = 10
2. Calculer E(w) et J
3. Calculer Delta_w = -(J'J + mu*I)^(-1) * J' * e
4. Calculer E(w + Delta_w)
5. Si E(w + Delta_w) < E(w):
      w = w + Delta_w
      mu = mu / nu    (plus proche de Gauss-Newton)
   Sinon:
      mu = mu * nu    (plus proche de gradient)
6. Repeter jusqu'a convergence
```

**Avantages de Levenberg-Marquardt :**
1. Convergence 10-100x plus rapide que la backpropagation standard
2. Pas de choix de learning rate (adaptation automatique)
3. Bonne performance pour les reseaux de taille moderee
4. Robuste aux minima locaux

**Limitations :**
- Necessite le stockage de la Jacobienne complete (memoire $O(N \times M)$)
- Adapte aux reseaux de petite/moyenne taille (< 1000 poids)

#### 3.6.3.3 Implementation avec scipy.optimize.least_squares

```python
from scipy.optimize import least_squares

result = least_squares(
    residuals_function,    # Fonction retournant le vecteur d'erreurs
    initial_weights,       # Poids initiaux
    method='lm',           # Levenberg-Marquardt
    max_nfev=500           # Nombre max d'evaluations
)
```

#### 3.6.3.4 Scenarios ANN-LM Testes

| Scenario | Architecture | Nombre de poids | Description |
|----------|--------------|-----------------|-------------|
| ANN_LM_1 | [16] | ~176 | 1 couche cachee |
| ANN_LM_2 | [32, 16] | ~880 | 2 couches |
| ANN_LM_3 | [64, 32] | ~2720 | 2 couches, plus de capacite |

*Calcul : Pour 10 lags en entree, ANN_LM_3 = 10×64 + 64 + 64×32 + 32 + 32×1 + 1 = 640 + 64 + 2048 + 32 + 32 + 1 ≈ 2817 poids*

---

### 3.6.4 ANN-BR : Reseau de Neurones avec Regularisation Bayesienne

#### 3.6.4.1 Motivation

La regularisation bayesienne (MacKay, 1992) offre une approche principielle pour :
1. Eviter le surapprentissage
2. Determiner automatiquement le niveau optimal de regularisation
3. Estimer l'incertitude des predictions

#### 3.6.4.2 Fonction Objectif Regularisee

Au lieu de minimiser uniquement l'erreur, on minimise une fonction objectif combinee :

$$F(w) = \beta E_D(w) + \alpha E_W(w)$$

ou :
- $E_D(w) = \frac{1}{2} \sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ est l'erreur quadratique sur les donnees
- $E_W(w) = \frac{1}{2} \sum_{j=1}^{M} w_j^2$ est la regularisation L2 (penalite sur les poids)
- $\alpha$ est l'hyperparametre de regularisation (penalise les grands poids)
- $\beta$ est l'hyperparametre de precision des donnees

**Interpretation bayesienne :**
- $E_W$ correspond a un prior gaussien sur les poids : $p(w) \propto \exp(-\alpha E_W)$
- $E_D$ correspond a la vraisemblance : $p(D|w) \propto \exp(-\beta E_D)$
- La minimisation de $F$ equivaut a maximiser la probabilite a posteriori $p(w|D)$

#### 3.6.4.3 Mise a Jour Bayesienne des Hyperparametres

Apres optimisation des poids $w^*$, les hyperparametres sont mis a jour :

**Nombre effectif de parametres :**

$$\gamma = M - 2\alpha \cdot \text{tr}(H^{-1})$$

ou $H = \beta J^T J + \alpha I$ est la matrice Hessienne approximee.

**Mise a jour de alpha :**

$$\alpha_{new} = \frac{\gamma}{2 E_W(w^*)}$$

**Mise a jour de beta :**

$$\beta_{new} = \frac{N - \gamma}{2 E_D(w^*)}$$

**Algorithme iteratif :**

```
1. Initialiser alpha = 1.0, beta = 1.0
2. Pour iteration = 1 a max_iterations:
   a. Entrainer le reseau en minimisant F(w) = beta*E_D + alpha*E_W
   b. Calculer gamma = M - 2*alpha*tr(H^(-1))
   c. alpha = gamma / (2*E_W)
   d. beta = (N - gamma) / (2*E_D)
3. Retourner le modele final
```

#### 3.6.4.4 Implementation avec Keras

```python
from tensorflow.keras.regularizers import l2

model = Sequential()
model.add(Dense(hidden_units, activation='tanh',
                input_dim=n_features,
                kernel_regularizer=l2(alpha)))  # Regularisation L2
model.add(Dropout(dropout_rate))
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse')
```

#### 3.6.4.5 Scenarios ANN-BR Testes

| Scenario | Architecture | Dropout | Alpha initial | Description |
|----------|--------------|---------|---------------|-------------|
| ANN_BR_1 | [16] | 0.1 | 1.0 | 1 couche, regularisation legere |
| ANN_BR_2 | [32, 16] | 0.1 | 1.0 | 2 couches |
| ANN_BR_3 | [64, 32] | 0.15 | 1.0 | 2 couches, dropout plus fort |

---

### 3.6.5 Modele Hybride ARIMA-ANN

#### 3.6.5.1 Justification Theorique

Les series temporelles financieres presentent souvent :
- Une **composante lineaire** (tendances, autocorrelations)
- Une **composante non-lineaire** (effets de volatilite, relations complexes)

Le modele hybride exploite les forces complementaires de l'ARIMA (linearite) et de l'ANN (non-linearite).

#### 3.6.5.2 Decomposition Additive

**Hypothese :**

$$y_t = L_t + N_t + \varepsilon_t$$

ou :
- $L_t$ = composante lineaire
- $N_t$ = composante non-lineaire
- $\varepsilon_t$ = bruit residuel

#### 3.6.5.3 Procedure en Trois Etapes

**Etape 1 : Modelisation ARIMA de la composante lineaire**

$$\hat{L}_t = \text{ARIMA}(p,d,q)$$

On ajuste un modele ARIMA sur la serie originale et on obtient les predictions $\hat{L}_t$.

**Etape 2 : Extraction des residus**

$$e_t = y_t - \hat{L}_t$$

Les residus contiennent l'information non-lineaire non capturee par ARIMA.

**Etape 3 : Modelisation ANN des residus**

$$\hat{N}_t = \text{ANN}(e_{t-1}, e_{t-2}, ..., e_{t-k}, X_t)$$

ou $X_t$ peut inclure des features additionnelles (volatilite, tendance, etc.)

**Prediction finale :**

$$\hat{y}_t = \hat{L}_t + \hat{N}_t$$

#### 3.6.5.4 Features pour le Composant ANN

| Feature | Formule | Description |
|---------|---------|-------------|
| Residus retardes | $e_{t-1}, ..., e_{t-5}$ | 5 lags des residus ARIMA |
| Returns retardes | $r_{t-1}, ..., r_{t-5}$ | 5 lags des rendements |
| Volatilite 5 jours | $\sigma_t^5 = \sqrt{\frac{1}{5}\sum_{i=0}^{4}r_{t-i}^2}$ | Volatilite court terme |
| Volatilite 21 jours | $\sigma_t^{21} = \sqrt{\frac{1}{21}\sum_{i=0}^{20}r_{t-i}^2}$ | Volatilite moyen terme |

#### 3.6.5.5 Scenarios Hybrides Testes

| Scenario | ARIMA | ANN | Description |
|----------|-------|-----|-------------|
| Hybrid_1 | (2,0,2) | [16] | Modele simple |
| Hybrid_2 | (2,0,2) | [32, 16] | 2 couches ANN |
| Hybrid_3 | (3,0,3) | [64, 32] | Plus de complexite |

---

### 3.6.6 Modele Regime-Hybrid

#### 3.6.6.1 Motivation

Les marches financiers alternent entre differents regimes de volatilite (calme vs turbulent). Un modele adaptatif aux regimes peut mieux capturer ces dynamiques.

#### 3.6.6.2 Detection des Regimes de Volatilite

**Volatilite realisee sur 21 jours :**

$$\sigma_t^{21} = \sqrt{\frac{1}{21}\sum_{i=0}^{20}r_{t-i}^2}$$

**Classification binaire des regimes :**

$$\text{Regime}_t = \begin{cases} 1 & \text{si } \sigma_t^{21} > \text{median}(\sigma^{21}) \quad \text{(Haute volatilite)} \\ 0 & \text{sinon} \quad \text{(Basse volatilite)} \end{cases}$$

#### 3.6.6.3 Features du Modele Regime-Hybrid

| Feature | Formule | Description |
|---------|---------|-------------|
| Lags | $r_{t-1}, ..., r_{t-10}$ | 10 retards des rendements |
| Volatilite | $\sigma_t^{21}$ | Volatilite 21 jours |
| Changement vol | $\Delta\sigma_t = \sigma_t - \sigma_{t-1}$ | Variation de volatilite |
| Regime | $\mathbf{1}_{\sigma_t > median}$ | Indicateur haute volatilite |
| Ratio vol | $\frac{\sigma_t^5}{\sigma_t^{63}}$ | Ratio court/long terme |
| Tendance | $\sum_{i=0}^{4}r_{t-i}$ | Somme des 5 derniers returns |

**Nombre total de features :** 10 (lags) + 5 (volatilite et derives) = 15 features

#### 3.6.6.4 Scenarios Regime-Hybrid Testes

| Scenario | Architecture | Dropout | Description |
|----------|--------------|---------|-------------|
| Regime_1 | [32] | 0.2 | 1 couche |
| Regime_2 | [32, 16] | 0.2 | 2 couches |
| Regime_3 | [64, 32] | 0.2 | Plus de capacite |

---

## 3.7 Metriques d'Evaluation

### 3.7.1 Root Mean Square Error (RMSE)

$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}$$

**Interpretation :**
- Mesure l'ecart-type des erreurs de prediction
- En unites de la variable cible (log-returns)
- Penalise fortement les grandes erreurs (terme quadratique)
- Plus sensible aux outliers que MAE

### 3.7.2 Mean Absolute Error (MAE)

$$MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$$

**Interpretation :**
- Erreur moyenne en valeur absolue
- Plus robuste aux valeurs extremes que RMSE
- Interpretation directe : erreur moyenne attendue

### 3.7.3 Mean Absolute Percentage Error (MAPE)

$$MAPE = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

**Interpretation :**
- Erreur en pourcentage de la valeur reelle
- Permet la comparaison entre series d'echelles differentes
- **Limitation** : Non defini si $y_i = 0$ (problematique pour les log-returns proches de zero)

**Solution implementee :**
$$MAPE_{modifie} = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{y_i - \hat{y}_i}{|y_i| + \epsilon}\right|$$
avec $\epsilon = 10^{-8}$

### 3.7.4 Directional Accuracy (DA)

$$DA = \frac{100\%}{N}\sum_{i=1}^{N}\mathbf{1}_{sign(y_i) = sign(\hat{y}_i)}$$

ou $\mathbf{1}_{condition}$ est la fonction indicatrice (1 si vrai, 0 sinon).

**Interpretation :**
- Pourcentage de predictions avec la bonne direction (hausse/baisse)
- Metrique critique pour les strategies de trading
- DA > 50% suggere une capacite predictive superieure au hasard
- **Benchmark** : Un modele aleatoire atteint ~50%

---

## 3.8 Protocole Experimental

### 3.8.1 Division des Donnees

| Ensemble | Proportion | Utilisation |
|----------|------------|-------------|
| **Entrainement** | 70% | Apprentissage des parametres |
| **Validation** | 15% | Selection des hyperparametres, early stopping |
| **Test** | 15% | Evaluation finale (donnees jamais vues) |

**Important :** La division respecte l'ordre temporel (pas de melange aleatoire) pour eviter le look-ahead bias.

### 3.8.2 Validation Temporelle (Walk-Forward)

Pour les series temporelles, la validation croisee standard (k-fold) n'est pas appropriee car elle viole la causalite temporelle.

**Backtesting glissant :**

```
Pour t = train_size to T-1:
    1. Entrainer sur donnees [1, t]
    2. Predire y_{t+1}
    3. Enregistrer prediction et erreur
    4. Ajouter observation t+1 a l'ensemble d'entrainement (optionnel: refit)
```

### 3.8.3 Early Stopping

Pour eviter le surapprentissage des modeles deep learning :

**Parametres :**
- **Patience** : 10-15 epoques sans amelioration
- **Moniteur** : Erreur de validation (`val_loss`)
- **Restauration** : Les meilleurs poids sont automatiquement restaures

```python
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True,
    verbose=1
)
```

### 3.8.4 Reduction du Learning Rate

Le learning rate est reduit automatiquement si la validation stagne :

```python
reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,      # Diviser par 2
    patience=5,      # Apres 5 epoques sans amelioration
    min_lr=1e-6
)
```

---

## 3.9 Implementation Technique

### 3.9.1 Environnement et Bibliotheques

| Bibliotheque | Version | Utilisation |
|--------------|---------|-------------|
| `Python` | >= 3.8 | Langage de programmation |
| `numpy` | >= 1.21 | Calcul numerique |
| `pandas` | >= 1.3 | Manipulation de donnees |
| `yfinance` | >= 0.2 | Telechargement donnees Yahoo Finance |
| `statsmodels` | >= 0.14 | ARIMA, tests statistiques |
| `scikit-learn` | >= 1.0 | Preprocessing, metriques |
| `tensorflow/keras` | >= 2.10 | LSTM, ANN avec Keras |
| `scipy` | >= 1.9 | Levenberg-Marquardt (least_squares) |
| `skforecast` | >= 0.19 | Backtesting SARIMAX |
| `arch` | >= 5.0 | Tests ARCH, Phillips-Perron |
| `ruptures` | >= 1.1 | Detection de changements structurels |

### 3.9.2 Configuration Materielle Recommandee

| Composant | Minimum | Recommande |
|-----------|---------|------------|
| RAM | 8 GB | 16 GB |
| CPU | 4 cores | 8 cores |
| GPU | Optionnel | NVIDIA CUDA-compatible |
| Stockage | 1 GB | 5 GB |

### 3.9.3 Reproductibilite

Pour assurer la reproductibilite des resultats :

```python
import numpy as np
import tensorflow as tf
import random

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)
random.seed(SEED)
```

---

## 3.10 Resume des Scenarios Testes

| Modele | Nb Scenarios | Architectures | Parametres Cles |
|--------|--------------|---------------|-----------------|
| **SARIMAX** | 3 | (1,0,1), (2,0,2), (3,0,3) | Selection par AIC |
| **LSTM** | 3 | [32], [50,25], [64,32] | Sequence=60, Dropout=0.2 |
| **ANN-LM** | 3 | [16], [32,16], [64,32] | Levenberg-Marquardt, 10 lags |
| **ANN-BR** | 3 | [16], [32,16], [64,32] | Regularisation bayesienne |
| **Hybride** | 3 | ARIMA + ANN | Decomposition lineaire/non-lineaire |
| **Regime-Hybrid** | 3 | [32], [32,16], [64,32] | Detection volatilite |

**Total : 18 scenarios**

---

## 3.11 Synthese de la Methodologie

Cette etude adopte une approche comparative rigoureuse pour evaluer la capacite predictive de six familles de modeles sur les indices boursiers americains et du G7. Les principaux elements methodologiques sont :

1. **Donnees** : 22 ans de donnees (2003-2024) couvrant multiples crises
2. **Preprocessing** : Transformation en log-returns, normalisation Min-Max
3. **Tests statistiques** : ADF, KPSS, Phillips-Perron, ARCH, Ljung-Box
4. **Modeles** : SARIMAX, LSTM, ANN-LM, ANN-BR, Hybride ARIMA-ANN, Regime-Hybrid
5. **Evaluation** : RMSE, MAE, MAPE, Directional Accuracy
6. **Validation** : Split temporel 70/15/15, early stopping, backtesting

L'objectif est d'identifier l'architecture optimale combinant precision predictive et robustesse en periodes d'incertitude economique.
