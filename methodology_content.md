---

# METHODOLOGIE DETAILLEE - Prete pour Integration au Memoire

---

## 3. Methodologie

### 3.1 Donnees et Preprocessing

#### 3.1.1 Source des Donnees

Les donnees utilisees proviennent de Yahoo Finance via la bibliotheque `yfinance`. Les indices boursiers analyses incluent:
- **S&P 500** (^GSPC) - Etats-Unis
- **FTSE 100** (^FTSE) - Royaume-Uni
- **DAX 30** (^GDAXI) - Allemagne
- **CAC 40** (^FCHI) - France
- **Nikkei 225** (^N225) - Japon

**Periode:** 2003-2024 (couvrant la crise financiere de 2008, la pandemie COVID-19, et le conflit Russie-Ukraine)

#### 3.1.2 Transformation en Log-Returns

Les prix de cloture ajustes sont transformes en log-returns pour assurer la stationnarite:

$$r_t = \ln\left(\frac{P_t}{P_{t-1}}\right) = \ln(P_t) - \ln(P_{t-1})$$

ou:
- $r_t$ = log-return au temps $t$
- $P_t$ = prix de cloture ajuste au temps $t$

**Avantages des log-returns:**
1. Stationnarite (moyenne et variance constantes)
2. Additivite temporelle: $r_{t,t+n} = \sum_{i=0}^{n-1} r_{t+i}$
3. Distribution approximativement normale

#### 3.1.3 Tests de Stationnarite

**Test de Dickey-Fuller Augmente (ADF):**

$$\Delta y_t = \alpha + \beta t + \gamma y_{t-1} + \sum_{i=1}^{p} \delta_i \Delta y_{t-i} + \varepsilon_t$$

- $H_0$: $\gamma = 0$ (serie non stationnaire, racine unitaire)
- $H_1$: $\gamma < 0$ (serie stationnaire)

Rejet de $H_0$ si la statistique ADF < valeur critique (typiquement -2.86 a 5%)

---

### 3.2 Modeles Econometriques

#### 3.2.1 SARIMAX - Seasonal AutoRegressive Integrated Moving Average with eXogenous Variables

**Forme generale ARIMA(p,d,q):**

$$y_t = c + \sum_{i=1}^{p} \phi_i y_{t-i} + \sum_{j=1}^{q} \theta_j \varepsilon_{t-j} + \varepsilon_t$$

ou:
- $p$ = ordre autoregressif (AR)
- $d$ = ordre de differenciation
- $q$ = ordre moyenne mobile (MA)
- $\phi_i$ = parametres AR
- $\theta_j$ = parametres MA
- $\varepsilon_t$ = bruit blanc

**Extension SARIMAX avec saisonnalite $(P,D,Q)_s$:**

$$\Phi_P(B^s)\phi_p(B)(1-B)^d(1-B^s)^D y_t = \Theta_Q(B^s)\theta_q(B)\varepsilon_t + \beta' X_t$$

ou $X_t$ represente les variables exogenes (volatilite, momentum, etc.)

**Selection du modele:** Critere d'information d'Akaike (AIC):
$$AIC = 2k - 2\ln(\hat{L})$$

---

### 3.3 Reseaux de Neurones

#### 3.3.1 Architecture Generale du Perceptron Multicouche (MLP)

Un reseau de neurones a $L$ couches calcule:

$$\hat{y} = f_L(W_L \cdot f_{L-1}(W_{L-1} \cdot ... \cdot f_1(W_1 \cdot x + b_1) ... + b_{L-1}) + b_L)$$

**Fonction d'activation (couches cachees) - Tangente hyperbolique:**
$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}}$$

**Sortie (couche finale) - Lineaire:**
$$f(x) = x$$

#### 3.3.2 ANN-LM : Algorithme de Levenberg-Marquardt

L'algorithme Levenberg-Marquardt combine les avantages de la descente de gradient et de la methode de Gauss-Newton pour l'optimisation:

**Mise a jour des poids:**
$$\Delta w = -(J^T J + \mu I)^{-1} J^T e$$

ou:
- $J$ = matrice Jacobienne des derivees partielles
- $e$ = vecteur d'erreur
- $\mu$ = parametre de regularisation (facteur d'amortissement)
- $I$ = matrice identite

**Algorithme adaptatif:**
- Si l'erreur diminue: $\mu \leftarrow \mu / \nu$ (comportement Gauss-Newton)
- Si l'erreur augmente: $\mu \leftarrow \mu \times \nu$ (comportement descente de gradient)

**Avantages:**
- Convergence rapide (typiquement 10-100x plus rapide que backpropagation)
- Robuste aux minima locaux
- Adapte aux reseaux de taille moderee

#### 3.3.3 ANN-BR : Regularisation Bayesienne

La regularisation bayesienne ajoute un terme de penalite aux poids pour eviter le surapprentissage:

**Fonction objectif regularisee:**
$$F(w) = \beta E_D(w) + \alpha E_W(w)$$

ou:
- $E_D(w) = \frac{1}{2}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$ (erreur quadratique)
- $E_W(w) = \frac{1}{2}\sum_{j=1}^{M}w_j^2$ (regularisation L2)
- $\alpha$ = hyperparametre de regularisation des poids
- $\beta$ = hyperparametre d'erreur

**Mise a jour bayesienne des hyperparametres:**
$$\alpha = \frac{\gamma}{2E_W(w^*)}$$
$$\beta = \frac{N - \gamma}{2E_D(w^*)}$$

ou $\gamma = M - 2\alpha \cdot tr(H^{-1})$ est le nombre effectif de parametres, et $H$ la matrice Hessienne.

---

### 3.4 LSTM - Long Short-Term Memory

#### 3.4.1 Architecture LSTM

Le LSTM resout le probleme du gradient evanescent des RNN classiques via des portes:

**Porte d'oubli (Forget Gate):**
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)$$

**Porte d'entree (Input Gate):**
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C)$$

**Mise a jour de l'etat cellulaire:**
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$$

**Porte de sortie (Output Gate):**
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)$$
$$h_t = o_t \odot \tanh(C_t)$$

ou:
- $\sigma$ = fonction sigmoide
- $\odot$ = produit element par element (Hadamard)
- $C_t$ = etat cellulaire (memoire longue)
- $h_t$ = sortie cachee (memoire courte)

#### 3.4.2 Sequences Temporelles

Les donnees sont formatees en sequences glissantes de longueur $T$:
$$X = \{(x_{t-T+1}, ..., x_t)\} \rightarrow y = x_{t+1}$$

**Parametres:**
- Longueur de sequence: $T = 60$ jours
- Dropout: 20% pour regularisation

---

### 3.5 Modele Hybride ARIMA-ANN

#### 3.5.1 Decomposition Additive

Le modele hybride decompose la serie en composantes lineaire et non-lineaire:

$$y_t = L_t + N_t + \varepsilon_t$$

ou:
- $L_t$ = composante lineaire (capturee par ARIMA)
- $N_t$ = composante non-lineaire (capturee par ANN)

**Etape 1: Modelisation ARIMA**
$$\hat{L}_t = ARIMA(p,d,q)$$

**Etape 2: Extraction des residus**
$$e_t = y_t - \hat{L}_t$$

**Etape 3: Modelisation ANN des residus**
$$\hat{N}_t = ANN(e_{t-1}, e_{t-2}, ..., e_{t-k})$$

**Prediction finale:**
$$\hat{y}_t = \hat{L}_t + \hat{N}_t$$

---

### 3.6 Modele Regime-Hybrid

#### 3.6.1 Detection des Regimes de Volatilite

Les regimes sont identifies par la volatilite realisee:

$$\sigma_t^{21} = \sqrt{\frac{1}{21}\sum_{i=0}^{20}r_{t-i}^2}$$

**Classification binaire:**
$$Regime_t = \begin{cases} 1 & \text{si } \sigma_t > median(\sigma) \text{ (haute volatilite)} \\ 0 & \text{sinon (basse volatilite)} \end{cases}$$

#### 3.6.2 Features Additionnelles

| Feature | Formule | Description |
|---------|---------|-------------|
| Lags | $r_{t-1}, ..., r_{t-10}$ | 10 retards des returns |
| Volatilite | $\sigma_t^{21}$ | Volatilite 21 jours |
| Vol Change | $\Delta\sigma_t = \sigma_t - \sigma_{t-1}$ | Variation de volatilite |
| Vol Ratio | $\frac{\sigma_t^5}{\sigma_t^{63}}$ | Ratio court/long terme |
| Trend | $\sum_{i=0}^{4}r_{t-i}$ | Tendance 5 jours |

---

### 3.7 Metriques d'Evaluation

#### 3.7.1 Root Mean Square Error (RMSE)

$$RMSE = \sqrt{\frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2}$$

**Interpretation:** Erreur moyenne en unites de la variable cible. Sensible aux grandes erreurs.

#### 3.7.2 Mean Absolute Error (MAE)

$$MAE = \frac{1}{N}\sum_{i=1}^{N}|y_i - \hat{y}_i|$$

**Interpretation:** Erreur moyenne absolue. Plus robuste aux outliers que RMSE.

#### 3.7.3 Mean Absolute Percentage Error (MAPE)

$$MAPE = \frac{100\%}{N}\sum_{i=1}^{N}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

**Interpretation:** Erreur en pourcentage. Utile pour comparer entre series d'echelles differentes.

#### 3.7.4 Directional Accuracy (DA)

$$DA = \frac{100\%}{N}\sum_{i=1}^{N}\mathbf{1}_{sign(y_i) = sign(\hat{y}_i)}$$

**Interpretation:** Pourcentage de predictions avec la bonne direction. Critique pour les strategies de trading.

---

### 3.8 Protocole Experimental

#### 3.8.1 Division des Donnees

| Ensemble | Proportion | Utilisation |
|----------|------------|-------------|
| Entrainement | 70% | Apprentissage des parametres |
| Validation | 15% | Selection des hyperparametres, early stopping |
| Test | 15% | Evaluation finale (jamais vu pendant l'entrainement) |

#### 3.8.2 Validation Croisee Temporelle

Pour les series temporelles, la validation croisee standard n'est pas appropriee. Nous utilisons le **backtesting glissant**:

1. Entrainer sur $[1, t]$
2. Predire $t+1$
3. Avancer: entrainer sur $[1, t+1]$
4. Repeter

#### 3.8.3 Scenarios Testes

| Modele | Scenarios | Architectures |
|--------|-----------|---------------|
| SARIMAX | 3 | (1,0,1), (2,0,2), (3,0,3) |
| LSTM | 3 | 1 couche (32), 2 couches (50-25), 2 couches (64-32) |
| ANN-LM | 3 | 1 couche (16), 2 couches (32-16), 2 couches (64-32) |
| ANN-BR | 3 | 1 couche (16), 2 couches (32-16), 2 couches (64-32) |
| Hybrid | 3 | ARIMA + ANN(16), ARIMA + ANN(32-16), ARIMA + ANN(64-32) |
| Regime-Hybrid | 3 | 1 couche (32), 2 couches (32-16), 2 couches (64-32) |

**Total:** 18 scenarios

---

### 3.9 Implementation Technique

#### 3.9.1 Bibliotheques Utilisees

| Bibliotheque | Version | Utilisation |
|--------------|---------|-------------|
| `statsmodels` | >= 0.14 | ARIMA/SARIMAX |
| `tensorflow/keras` | >= 2.10 | LSTM, ANN |
| `scikit-learn` | >= 1.0 | Preprocessing, metriques |
| `skforecast` | >= 0.19 | Backtesting SARIMAX |
| `scipy` | >= 1.9 | Levenberg-Marquardt |

#### 3.9.2 Normalisation

**MinMax Scaling:**
$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Appliquee separement sur les ensembles d'entrainement, validation et test (fit sur train uniquement).

#### 3.9.3 Early Stopping

Pour eviter le surapprentissage:
- **Patience:** 10-15 epoques sans amelioration
- **Moniteur:** Erreur de validation (val_loss)
- **Restauration:** Meilleurs poids automatiquement restaures

---

## Resume de la Methodologie

Cette etude compare six approches de prediction des indices boursiers:

1. **SARIMAX** - Modele econometrique classique capturant les dependances lineaires
2. **LSTM** - Reseau recurrent pour les dependances temporelles longues
3. **ANN-LM** - Perceptron avec optimisation Levenberg-Marquardt (convergence rapide)
4. **ANN-BR** - Perceptron avec regularisation bayesienne (anti-surapprentissage)
5. **Hybride ARIMA-ANN** - Combinaison lineaire/non-lineaire
6. **Regime-Hybrid** - Adaptation aux regimes de volatilite

Les modeles sont evalues sur des indices G7 couvrant multiples periodes de crise, avec 18 scenarios d'architecture differents.
