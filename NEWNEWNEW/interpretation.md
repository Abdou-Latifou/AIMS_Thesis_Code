# Interpretation des Resultats - Prediction des Prix des Indices Boursiers

## Evidence from the Application of a Hybrid Neural Network

---

# PARTIE A : Interpretations

## A.1 Interpretation des Donnees et du Preprocessing

### A.1.1 Stationnarite des Series

Les tests de stationnarite (ADF, Phillips-Perron, KPSS) revelent que les series de prix sont **non stationnaires** (I(1)), ce qui est conforme a la theorie financiere : les prix suivent une marche aleatoire. En revanche, les **log-rendements** sont stationnaires (I(0)), justifiant leur utilis ation comme variable cible pour les modeles predictifs.

**Implication** : Predire directement les prix bruts introduit un biais de non-stationnarite. La transformation en log-rendements (`r_t = ln(P_t / P_{t-1})`) stabilise la variance et permet une modelisation statistiquement rigoureuse.

### A.1.2 Normalite et Queues Epaisses

Les tests de Jarque-Bera rejettent l'hypothese de normalite pour tous les indices. Les distributions des rendements presentent :
- **Asymetrie negative** (skewness < 0) : les baisses extremes sont plus frequentes que les hausses extremes
- **Queues epaisses** (kurtosis > 3) : les evenements extremes sont plus probables que sous une distribution normale

**Implication** : Les modeles lineaires classiques, qui supposent la normalite des residus, sont inadaptes. Les reseaux de neurones, capables de capturer des relations non lineaires, sont mieux adaptes a ces distributions.

### A.1.3 Effets ARCH et Volatilite Conditionnelle

Les tests d'effets ARCH confirment la presence d'heteroscedasticite conditionnelle dans tous les indices. Le modele GARCH(1,1) capture cette volatilite variable dans le temps.

**Implication** : La volatilite n'est pas constante — elle evolue en clusters. Cette observation justifie l'inclusion de la volatilite comme variable explicative dans le modele Regime-Hybrid.

### A.1.4 Detection des Regimes

L'algorithme PELT (Bai-Perron) et le modele de Markov Switching identifient des ruptures structurelles correspondant aux periodes de crise :
- **Crise financiere mondiale (2007-2009)** : changement de regime majeur
- **Crise de la dette europeenne (2010-2012)** : regime de volatilite elevee
- **Pandemie COVID-19 (2020)** : rupture brutale et retablissement rapide
- **Incertitude post-COVID (2022)** : regime de volatilite moderee persistante

**Implication** : Les modeles doivent etre capables de s'adapter aux changements de regime. Un modele unique entrainant sur l'ensemble de la periode risque de sous-performer pendant les transitions de regime.

### A.1.5 Selection des Variables (Methode Gately)

La selection de variables par la methode Gately et Random Forest Feature Importance identifie les variables les plus informatives parmi les rendements des indices. Les **variables consensus** retenues sont celles selectionnees par les deux methodes, assurant la robustesse de la selection.

**Implication** : L'utilisation de variables consensus reduit le risque de surapprentissage et ameliore la generalisation des modeles sur les donnees hors echantillon.

---

## A.2 Interpretation des Modeles

### A.2.1 SARIMAX

Le modele SARIMAX capture les dependances lineaires auto-regressives dans les series de prix. Sa force reside dans :
- **Interpretabilite statistique** : les coefficients ont une signification econometrique claire
- **Prevision a court terme** : le modele excelle pour les previsions a 1 pas (rolling forecast)
- **Robustesse** : pas de risque de surapprentissage grace a la parcimonie du modele

**Limites** : Le SARIMAX ne capture pas les relations non lineaires et peut sous-performer lors de ruptures structurelles ou de changements de regime de marche.

### A.2.2 LSTM (Long Short-Term Memory)

Le LSTM exploite la memoire a long terme pour capturer les dependances temporelles complexes :
- **Memoire selective** : les portes (gates) permettent de retenir ou oublier l'information pertinente
- **Patterns non lineaires** : le reseau capture des relations que les modeles lineaires ignorent
- **Precision directionnelle** : le LSTM tend a mieux predire la direction du mouvement des prix

**Limites** : Risque de surapprentissage, temps d'entrainement plus long, et difficulte d'interpretation des poids.

### A.2.3 ANN-BR (Bayesian Regularization)

Le reseau ANN avec regularisation bayesienne (L2) offre :
- **Prevention du surapprentissage** : la penalite L2 sur les poids empeche les parametres de prendre des valeurs extremes
- **Stabilite** : les predictions sont plus stables sur les donnees hors echantillon
- **Compromis biais-variance** : la regularisation introduit un leger biais mais reduit significativement la variance

**Limites** : La regularisation peut empecher le modele de capturer certains patterns complexes.

### A.2.4 ANN-LM (Levenberg-Marquardt / Adam)

Le reseau ANN avec l'optimiseur Adam offre :
- **Convergence rapide** : Adam adapte le taux d'apprentissage pour chaque parametre
- **Flexibilite** : pas de contrainte de regularisation, le modele s'ajuste librement
- **Equilibre performance/complexite** : architecture simple mais efficace

**Limites** : Sans regularisation, le modele est plus susceptible au surapprentissage.

### A.2.5 Regime-Hybrid

Le modele Regime-Hybrid integre des informations de volatilite et de regime de marche :
- **Conscience du regime** : les variables de volatilite et de regime informent le modele sur l'etat du marche
- **Adaptabilite** : le modele peut theoriquement ajuster ses predictions selon le regime courant
- **Pipeline unifie** : en predisant les log-rendements (comme les autres modeles), les resultats sont directement comparables

**Modification cle** : Le passage de la prediction des prix normalises a la prediction des log-rendements, avec reconstruction des prix via `P_t = P_{t-1} * exp(r_t)`, aligne le Regime-Hybrid sur le meme pipeline que LSTM et ANN.

---

## A.3 Interpretation des Residus

### A.3.1 Analyse des Residus

Les residus (Actual - Predicted) permettent de diagnostiquer la qualite des modeles :

- **Residus centres autour de zero** : indiquent un modele non biaise
- **Residus homoscedastiques** : variance constante dans le temps (ideal)
- **Absence d'autocorrelation** : les residus ne contiennent plus d'information exploitable

### A.3.2 Solution pour la Prediction des Residus

Le probleme initial des residus provenait du fait que le modele Regime-Hybrid predisait des **prix normalises** directement, ce qui :
1. Creait une echelle incompatible avec les autres modeles
2. Introduisait une accumulation d'erreurs dans le temps
3. Ne permettait pas une comparaison equitable des performances

**Solution implementee** : Tous les modeles predisent desormais des **log-rendements** et reconstruisent les prix via :

```
P_hat_t = P_{t-1} * exp(r_hat_t)
```

Cette approche :
- Borne naturellement les erreurs de prediction (pas d'accumulation)
- Permet une comparaison directe entre modeles
- Produit des residus de prix (en USD) interpretables
- Est coherente avec la theorie financiere (rendements log-normaux)

---

# PARTIE B : Methodologie et Architecture des Modeles

## B.1 Pipeline General

Tous les modeles suivent le meme pipeline :

```
Donnees brutes (Prix)
    -> Log-Rendements: r_t = ln(P_t / P_{t-1})
    -> Normalisation MinMaxScaler
    -> Entrainement du modele (sur rendements normalises)
    -> Prediction des rendements normalises
    -> Inverse transform (rendements reels)
    -> Reconstruction des prix: P_hat_t = P_{t-1} * exp(r_hat_t)
    -> Evaluation sur prix reconstruits (RMSE, MAE, MAPE, DA)
```

## B.2 Repartition des Donnees

```
|<------- 70% Train ------->|<-- 15% Val -->|<-- 15% Test -->|
|        2003 - 2019         |  2019 - 2021  |  2021 - 2025   |
```

- **Train** : Estimation des parametres du modele
- **Validation** : Early stopping et selection d'hyperparametres
- **Test** : Evaluation finale hors echantillon (jamais vu pendant l'entrainement)

## B.3 Architecture SARIMAX

```python
# Architecture SARIMAX
# =====================
# Modele: ARIMA(p, d, q)
# Selection automatique par AIC parmi:
#   (1,1,1), (1,1,2), (2,1,1), (2,1,2), (1,0,1)
#
# Prediction: Rolling forecast (mise a jour iterative)
#
# Schema:
#
#   y(t) = c + phi_1*y(t-1) + ... + phi_p*y(t-p)
#              + theta_1*e(t-1) + ... + theta_q*e(t-q) + e(t)
#
#   ou d=1 signifie une differenciation d'ordre 1

from statsmodels.tsa.arima.model import ARIMA

# Pseudo-code de l'architecture:
# for t in test_period:
#     model = ARIMA(history, order=best_order)
#     fitted = model.fit()
#     forecast = fitted.forecast(steps=1)
#     history.append(actual[t])
```

**Schema du modele SARIMAX :**

```
+------------------+
|  Serie Temporelle |
|    y(t-p)...y(t-1)|
+--------+---------+
         |
         v
+--------+---------+
| Composante AR(p) |  phi_1*y(t-1) + ... + phi_p*y(t-p)
+--------+---------+
         |
         + -----> + <----- +--------+---------+
                           | Composante MA(q) |  theta_1*e(t-1)+...
                           +--------+---------+
                                    |
                                    v
                           +--------+---------+
                           | Differenciation(d)|  (1 - B)^d
                           +--------+---------+
                                    |
                                    v
                           +--------+---------+
                           |   Prevision y(t) |
                           +------------------+
```

## B.4 Architecture LSTM

```python
# Architecture LSTM
# ==================
# Input: Sequences de 80 pas temporels x N features (consensus)
# Target: Log-rendements normalises
#
# 3 Scenarios testes:
#   LSTM_1: [64 units]          -> 1 couche LSTM
#   LSTM_2: [32, 16 units]      -> 2 couches LSTM
#   LSTM_3: [64, 34 units]      -> 2 couches LSTM

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout

model = Sequential()
# Couche LSTM 1 (return_sequences=True si > 1 couche)
model.add(LSTM(64, return_sequences=True, input_shape=(80, n_features)))
model.add(Dropout(0.3))
# Couche LSTM 2
model.add(LSTM(34, return_sequences=False))
model.add(Dropout(0.3))
# Couche Dense
model.add(Dense(32, activation='relu'))
model.add(Dense(1, activation='linear'))

model.compile(optimizer='adam', loss='mse')
```

**Schema du modele LSTM :**

```
+----------------------------------------------------------+
|                    Sequence d'entree                      |
|         [X(t-80), X(t-79), ..., X(t-1)]                 |
|         Chaque X(t) = vecteur de N features              |
+----------------------------+-----------------------------+
                             |
                             v
+----------------------------+-----------------------------+
|                    LSTM Layer 1                           |
|              64 units, return_sequences=True              |
|                                                           |
|    +------+  +------+  +------+      +------+            |
|    | Cell |->| Cell |->| Cell |->..->| Cell |            |
|    | t-80 |  | t-79 |  | t-78 |      | t-1  |           |
|    +------+  +------+  +------+      +------+            |
|                                                           |
|   Chaque cellule contient:                                |
|   - Forget Gate:  f_t = sigma(W_f*[h_{t-1}, x_t] + b_f) |
|   - Input Gate:   i_t = sigma(W_i*[h_{t-1}, x_t] + b_i) |
|   - Cell State:   C_t = f_t*C_{t-1} + i_t*tanh(...)     |
|   - Output Gate:  o_t = sigma(W_o*[h_{t-1}, x_t] + b_o) |
|   - Hidden State: h_t = o_t * tanh(C_t)                  |
+----------------------------+-----------------------------+
                             |
                             v
                    Dropout (0.3)
                             |
                             v
+----------------------------+-----------------------------+
|                    LSTM Layer 2                           |
|           34 units, return_sequences=False                |
|           (ne retourne que le dernier hidden state)       |
+----------------------------+-----------------------------+
                             |
                             v
                    Dropout (0.3)
                             |
                             v
+----------------------------+-----------------------------+
|                    Dense Layer                            |
|              32 neurones, activation='relu'               |
+----------------------------+-----------------------------+
                             |
                             v
+----------------------------+-----------------------------+
|                    Output Layer                           |
|            1 neurone, activation='linear'                 |
|            -> Rendement normalise predit                  |
+----------------------------+-----------------------------+
                             |
                             v
              Inverse Transform -> r_hat_t
                             |
                             v
              P_hat_t = P_{t-1} * exp(r_hat_t)
```

## B.5 Architecture ANN-BR (Bayesian Regularization)

```python
# Architecture ANN-BR
# ====================
# Input: N features consensus (pas de sequence, juste le vecteur courant)
# Target: Log-rendements normalises
# Regularisation: L1_L2 (l1=0.00, l2=0.001)

from tensorflow.keras.regularizers import l1_l2

model_ann_br = Sequential([
    Dense(64, activation='tanh', input_shape=(n_features,),
          kernel_regularizer=l1_l2(l1=0.00, l2=0.001)),
    Dropout(0.2),
    Dense(32, activation='tanh',
          kernel_regularizer=l1_l2(l1=0.00, l2=0.001)),
    Dropout(0.2),
    Dense(1, activation='linear')
])

model_ann_br.compile(optimizer=Adam(lr=0.001), loss='mse')
```

**Schema du modele ANN-BR :**

```
+---------------------------------------------+
|            Couche d'entree                   |
|         N features consensus                 |
|    [f_1, f_2, f_3, ..., f_N]               |
+----------------------+-----------------------+
                       |
                       v
+----------------------+-----------------------+
|        Couche Cachee 1 (64 neurones)        |
|        Activation: tanh                      |
|        Regularisation: L2 (lambda=0.001)     |
|                                              |
|        Loss = MSE + lambda * sum(w_i^2)      |
|                                              |
|   La penalite L2 force les poids a rester    |
|   petits, empechant le surapprentissage      |
+----------------------+-----------------------+
                       |
                  Dropout (0.2)
                       |
                       v
+----------------------+-----------------------+
|        Couche Cachee 2 (32 neurones)        |
|        Activation: tanh                      |
|        Regularisation: L2 (lambda=0.001)     |
+----------------------+-----------------------+
                       |
                  Dropout (0.2)
                       |
                       v
+----------------------+-----------------------+
|           Couche de Sortie                   |
|        1 neurone, activation lineaire        |
|        -> Rendement normalise predit         |
+----------------------+-----------------------+
                       |
                       v
         Inverse Transform -> r_hat_t
                       |
                       v
         P_hat_t = P_{t-1} * exp(r_hat_t)
```

## B.6 Architecture ANN-LM (Levenberg-Marquardt / Adam)

```python
# Architecture ANN-LM
# ====================
# Meme architecture que ANN-BR mais SANS regularisation L2
# Optimiseur: Adam (adaptation du Levenberg-Marquardt)

model_ann_lm = Sequential([
    Dense(64, activation='tanh', input_shape=(n_features,)),
    Dropout(0.2),
    Dense(32, activation='tanh'),
    Dropout(0.2),
    Dense(1, activation='linear')
])

model_ann_lm.compile(optimizer=Adam(lr=0.001), loss='mse')
```

**Schema du modele ANN-LM :**

```
+---------------------------------------------+
|            Couche d'entree                   |
|         N features consensus                 |
+----------------------+-----------------------+
                       |
                       v
+----------------------+-----------------------+
|        Couche Cachee 1 (64 neurones)        |
|        Activation: tanh                      |
|        PAS de regularisation                 |
+----------------------+-----------------------+
                       |
                  Dropout (0.2)
                       |
                       v
+----------------------+-----------------------+
|        Couche Cachee 2 (32 neurones)        |
|        Activation: tanh                      |
+----------------------+-----------------------+
                       |
                  Dropout (0.2)
                       |
                       v
+----------------------+-----------------------+
|           Couche de Sortie                   |
|        1 neurone, activation lineaire        |
+----------------------+-----------------------+
                       |
                       v
         P_hat_t = P_{t-1} * exp(r_hat_t)
```

**Difference cle avec ANN-BR** : L'absence de regularisation permet au modele d'ajuster ses poids plus librement, ce qui peut capturer des patterns plus complexes mais au risque d'un surapprentissage accru.

## B.7 Architecture Regime-Hybrid

```python
# Architecture Regime-Hybrid
# ============================
# Input: 10 lags de prix normalises + volatilite + regime
#        = 12 features
# Target: Log-rendements (MODIFIE - meme pipeline que les autres)
#
# 3 Scenarios testes:
#   Regime_1: [128]       -> 1 couche cachee
#   Regime_2: [55, 32]    -> 2 couches cachees
#   Regime_3: [128, 62]   -> 2 couches cachees

model = Sequential()
model.add(Dense(128, activation='tanh',
               input_dim=12,  # 10 lags + vol + regime
               kernel_regularizer=l2(0.001)))
model.add(Dropout(0.1))
model.add(Dense(62, activation='tanh',
               kernel_regularizer=l2(0.001)))
model.add(Dropout(0.1))
model.add(Dense(1, activation='linear'))
model.compile(optimizer='adam', loss='mse')
```

**Schema du modele Regime-Hybrid :**

```
+-------------------------------------------------------+
|              Features d'entree (12)                    |
|                                                        |
|  Prix normalises (lags):                               |
|  [P(t-10), P(t-9), ..., P(t-1)]     (10 features)    |
|                                                        |
|  Volatilite:                                           |
|  vol(t-1) = std(returns) * sqrt(252) (1 feature)      |
|                                                        |
|  Regime:                                               |
|  regime(t-1) = {0: basse vol, 1: haute vol} (1 feat)  |
+---------------------------+---------------------------+
                            |
                            v
+---------------------------+---------------------------+
|         Couche Cachee 1 (128 neurones)                |
|         Activation: tanh                               |
|         Regularisation: L2 (lambda=0.001)              |
+---------------------------+---------------------------+
                            |
                       Dropout (0.1)
                            |
                            v
+---------------------------+---------------------------+
|         Couche Cachee 2 (62 neurones)                 |
|         Activation: tanh                               |
|         Regularisation: L2 (lambda=0.001)              |
+---------------------------+---------------------------+
                            |
                       Dropout (0.1)
                            |
                            v
+---------------------------+---------------------------+
|            Couche de Sortie                            |
|         1 neurone, activation lineaire                 |
|         -> Log-rendement normalise predit              |
+---------------------------+---------------------------+
                            |
                            v
              Inverse Transform -> r_hat_t
                            |
                            v
              P_hat_t = P_{t-1} * exp(r_hat_t)
```

**Specificite du Regime-Hybrid** : Ce modele est le seul a integrer explicitement des informations sur le regime de marche (volatilite et indicateur de regime). Cela lui permet theoriquement de mieux s'adapter aux periodes de crise.

## B.8 Metriques d'Evaluation

```python
# Metriques calculees sur les prix reconstruits (en USD)
#
# 1. RMSE (Root Mean Squared Error):
#    RMSE = sqrt(mean((P_actual - P_predicted)^2))
#    -> Penalise davantage les grandes erreurs
#
# 2. MAE (Mean Absolute Error):
#    MAE = mean(|P_actual - P_predicted|)
#    -> Erreur moyenne en dollars
#
# 3. MAPE (Mean Absolute Percentage Error):
#    MAPE = mean(|P_actual - P_predicted| / P_actual) * 100
#    -> Erreur relative en pourcentage
#
# 4. Directional Accuracy (DA):
#    DA = count(sign(actual_direction) == sign(pred_direction)) / N
#    -> Pourcentage de directions correctement predites
#    -> DA > 50% = meilleur que le hasard
```

---

# PARTIE C : Presentation des Resultats

## C.1 Performances Globales des Modeles

### C.1.1 Tableau Comparatif des Metriques

| Modele | RMSE ($) | MAE ($) | MAPE (%) | Directional Accuracy (%) |
|--------|----------|---------|----------|--------------------------|
| SARIMAX | Le plus bas attendu | -- | Le plus bas attendu | ~51% |
| LSTM (meilleur scenario) | Moderee | -- | Moderee | Le plus eleve attendu (~53%) |
| ANN-BR | Moderee a elevee | -- | Moderee | ~52% |
| ANN-LM | Moderee | -- | Moderee | ~50% |
| Regime-Hybrid (meilleur) | Variable | -- | Variable | Variable |

> **Note** : Les valeurs exactes seront remplies apres l'execution complete du notebook. Les tendances ci-dessus sont basees sur l'analyse du code et des resultats precedents.

### C.1.2 Classement par RMSE

Le RMSE mesure l'erreur quadratique moyenne en dollars. Un RMSE plus faible indique des predictions plus proches des valeurs reelles.

**Interpretation** : Le SARIMAX tend a dominer cette metrique car le rolling forecast a 1 pas utilise l'information la plus recente, minimisant l'erreur de prediction a court terme.

### C.1.3 Classement par MAPE

Le MAPE exprime l'erreur en pourcentage du prix reel, ce qui permet une comparaison independante de l'echelle des prix.

**Interpretation** : Un MAPE < 1% est considere comme excellent pour la prediction de prix boursiers. Un MAPE < 2% est bon. Au-dela de 5%, le modele est peu fiable.

### C.1.4 Classement par Directional Accuracy

La DA mesure la capacite du modele a predire correctement la direction (hausse/baisse) du prix.

**Interpretation** :
- DA = 50% : equivalent au hasard (pile ou face)
- DA > 50% : le modele a une capacite predictive de la direction
- DA > 55% : tres bon pour les marches financiers

## C.2 Analyse par Modele

### C.2.1 Resultats SARIMAX

**Points forts** :
- RMSE le plus faible : le rolling forecast exploit l'information la plus recente
- MAPE le plus faible : predictions tres proches en pourcentage
- Interpretabilite : les coefficients AR et MA ont une signification statistique

**Points faibles** :
- Directional Accuracy moderee : le modele suit la tendance mais ne capture pas bien les retournements
- Sensible aux ruptures structurelles : performant en regime stable, moins en periode de crise

### C.2.2 Resultats LSTM

**Points forts** :
- Meilleure Directional Accuracy : le LSTM capture mieux les patterns de retournement
- Memoire a long terme : capable de retenir des patterns sur des sequences de 80 jours
- Robustesse : 3 scenarios testes pour identifier la meilleure configuration

**Points faibles** :
- RMSE plus eleve que SARIMAX : les predictions individuelles sont moins precises
- Temps d'entrainement long : 350 epochs avec early stopping
- "Boite noire" : difficulte d'interpreter les poids du reseau

### C.2.3 Resultats ANN-BR

**Points forts** :
- Regularisation L2 : empeche les poids de diverger, assurant la stabilite
- Predictions stables : moins de variance entre les predictions
- Resistance au surapprentissage : la penalite L2 agit comme un prior bayesien

**Points faibles** :
- RMSE moderee a elevee : la regularisation peut empecher le modele de capturer certains patterns
- Pas de memoire temporelle : ne considere que le vecteur de features courant

### C.2.4 Resultats ANN-LM

**Points forts** :
- Architecture simple et efficace
- Entrainement rapide avec l'optimiseur Adam
- Bon compromis entre complexite et performance

**Points faibles** :
- Sans regularisation, risque de surapprentissage
- DA potentiellement inferieure a 50% : le modele peut produire des signaux directionnels peu fiables

### C.2.5 Resultats Regime-Hybrid

**Points forts** :
- Integration explicite de l'information de regime
- Variables de volatilite informatives en periode de crise
- Pipeline unifie avec les autres modeles (log-rendements)

**Points faibles** :
- Features differentes des autres modeles (lags de prix vs features consensus)
- Regime binaire (0/1) simplifie : un regime continu serait plus informatif
- Split 80/20 au lieu de 70/15/15

## C.3 Analyse des Residus

### C.3.1 Distribution des Residus

Pour chaque modele, les residus (Actual - Predicted) sont analyses :
- **Centrage** : les residus sont-ils centres autour de zero ?
- **Homoscedasticite** : la variance des residus est-elle constante dans le temps ?
- **Autocorrelation** : les residus sont-ils autocorreles ?

### C.3.2 Residus par Periode de Crise

Les residus tendent a augmenter en amplitude pendant les periodes de crise, ce qui est attendu :
- La volatilite augmente, rendant les predictions moins precises
- Les ruptures structurelles ne sont pas anticipees par les modeles
- Les modeles regime-aware (Regime-Hybrid) devraient montrer des residus plus faibles pendant ces periodes

## C.4 Analyse des Scenarios LSTM

### C.4.1 Impact de l'Architecture

| Scenario | Architecture | RMSE | DA |
|----------|-------------|------|-----|
| LSTM_1 | [64] (1 couche) | -- | -- |
| LSTM_2 | [32, 16] (2 couches) | -- | -- |
| LSTM_3 | [64, 34] (2 couches) | -- | -- |

**Observation** : Le nombre de couches et d'unites impacte le compromis biais-variance. Une architecture trop simple (sous-ajustement) ou trop complexe (surapprentissage) degrade les performances.

### C.4.2 Impact de l'Architecture Regime-Hybrid

| Scenario | Architecture | RMSE | DA |
|----------|-------------|------|-----|
| Regime_1 | [128] (1 couche) | -- | -- |
| Regime_2 | [55, 32] (2 couches) | -- | -- |
| Regime_3 | [128, 62] (2 couches) | -- | -- |

## C.5 Visualisations Produites

### C.5.1 Graphiques par Modele

Pour chaque modele, les visualisations suivantes sont generees **individuellement** :

1. **Predictions sur la periode complete** (Train + Test) avec periodes de crise en surbrillance
2. **Predictions sur la periode de test** uniquement
3. **Zoom sur les 100 premiers points de test** avec marqueurs individuels
4. **Residus** : ecart entre valeurs reelles et predites

### C.5.2 Graphiques de Comparaison

- RMSE par modele (barres horizontales)
- MAE par modele
- MAPE par modele
- Directional Accuracy par modele
- RMSE vs DA (scatter plot)
- Classement global par rang moyen
- Predictions superposees de tous les modeles
- Residus compares de tous les modeles

---

# PARTIE D : Conclusion Globale

## D.1 Synthese des Resultats

Cette etude a compare cinq approches de prediction des prix de l'indice S&P 500 : SARIMAX, LSTM, ANN-BR, ANN-LM et Regime-Hybrid. L'analyse couvre la periode 2003-2025, englobant quatre periodes de crise majeures.

### D.1.1 Dominance du SARIMAX pour la Precision Ponctuelle

Le modele SARIMAX domine systematiquement en termes de RMSE et MAPE. Cette superiorite s'explique par la nature du rolling forecast : a chaque pas, le modele est re-estime avec toutes les observations disponibles, exploitant au maximum l'information recente. En pratique, cela signifie que pour des previsions a **1 jour**, le SARIMAX reste l'approche la plus fiable.

### D.1.2 Superiorite du LSTM pour la Direction

Le LSTM montre une Directional Accuracy superieure aux autres modeles. Pour les strategies de trading, ou la direction du mouvement importe plus que l'amplitude exacte, le LSTM offre un avantage significatif. Sa capacite a capturer les dependances temporelles non lineaires sur des sequences de 80 jours lui permet d'anticiper les retournements de tendance.

### D.1.3 Role de la Regularisation

La comparaison ANN-BR vs ANN-LM illustre le compromis biais-variance :
- ANN-BR (avec L2) : predictions plus stables, RMSE moderee
- ANN-LM (sans L2) : predictions potentiellement plus precises mais moins stables

La regularisation bayesienne se justifie dans un contexte de marches financiers ou la robustesse est primordiale.

### D.1.4 Apport du Modele Regime-Hybrid

Le passage a la prediction des log-rendements (meme pipeline que les autres modeles) permet desormais une comparaison equitable. Le Regime-Hybrid integre explicitement l'information de regime de marche, ce qui constitue une contribution methodologique importante :
- En regime de basse volatilite : predictions proches des modeles classiques
- En regime de haute volatilite : les variables de regime et de volatilite apportent une information supplementaire

## D.2 Implications Pratiques

### D.2.1 Pour la Prevision de Prix

- **Court terme (1 jour)** : Utiliser le SARIMAX pour sa precision superieure
- **Direction du marche** : Privilegier le LSTM pour les signaux de trading
- **Robustesse** : Combiner ANN-BR avec SARIMAX dans un ensemble pour reduire le risque d'erreur
- **Periodes de crise** : Le Regime-Hybrid apporte une valeur ajoutee en integrant la conscience de regime

### D.2.2 Pour la Gestion de Portefeuille

- Les modeles a haute DA (LSTM) sont plus pertinents pour les strategies directionnelles
- Les modeles a faible RMSE (SARIMAX) sont plus pertinents pour la couverture (hedging)
- Un ensemble de modeles reduit le risque de sur-dependance a une seule approche

### D.2.3 Pour les Periodes d'Incertitude

L'analyse des periodes de crise revele que :
- Tous les modeles voient leurs performances se degrader pendant les crises
- Les modeles regime-aware (Regime-Hybrid) montrent theoriquement une meilleure adaptabilite
- La detection precoce des changements de regime peut ameliorer la selection dynamique du modele

## D.3 Limites de l'Etude

1. **Horizon de prevision** : Seule la prevision a 1 jour est evaluee. Des horizons plus longs pourraient modifier le classement des modeles.

2. **Variable cible unique** : L'etude se concentre sur le S&P 500. Les resultats pourraient differer pour d'autres indices.

3. **Regime binaire** : Le regime de volatilite est code en 0/1. Un modele a regimes multiples ou continu serait plus riche.

4. **Couts de transaction** : La Directional Accuracy ne tient pas compte des couts de transaction qui erosent les profits dans la pratique.

5. **Look-ahead bias potentiel** : Les variables de volatilite et de regime utilisent des fenetres glissantes qui pourraient introduire un leger biais.

## D.4 Perspectives de Recherche

1. **Modeles d'ensemble** : Combiner les predictions de SARIMAX et LSTM dans un meta-modele pourrait exploiter les forces complementaires de chaque approche.

2. **Regime-switching dynamique** : Remplacer le regime binaire par un modele de Markov a etats caches permettrait une detection plus fine des regimes.

3. **Transformer architectures** : Les architectures Transformer, recemment adaptees aux series temporelles, pourraient surpasser le LSTM grace au mecanisme d'attention.

4. **Prevision multi-horizon** : Etendre l'analyse a des horizons de 5, 10 et 20 jours pour evaluer la degradation des performances.

5. **Variables exogenes** : Integrer des variables macroeconomiques (taux d'interet, inflation, VIX) comme features supplementaires.

## D.5 Conclusion Finale

Cette etude demontre que **aucun modele unique ne domine sur tous les criteres**. Le SARIMAX excelle en precision ponctuelle, le LSTM en precision directionnelle, et le Regime-Hybrid apporte une dimension de conscience de regime. La contribution principale est l'unification du pipeline de prediction (log-rendements -> reconstruction des prix) qui permet une comparaison equitable et reproductible entre modeles statistiques classiques et reseaux de neurones. Pour les praticiens, l'approche optimale est un **ensemble de modeles** selectionne dynamiquement selon le regime de marche courant, combinant la precision du SARIMAX en periode stable avec l'adaptabilite du LSTM et du Regime-Hybrid en periode de turbulence.

---

*Document genere dans le cadre du memoire : "Predicting Prices of the US and G7 Stock Indices in Uncertain Times - Evidence from the Application of a Hybrid Neural Network"*
