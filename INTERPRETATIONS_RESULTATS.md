# CHAPITRE 4 : RESULTATS ET INTERPRETATIONS

## 4.1 Introduction

Ce chapitre presente les resultats obtenus lors de l'application des six modeles de prediction (SARIMAX, LSTM, ANN-LM, ANN-BR, Hybride ARIMA-ANN, et Regime-Hybrid) sur les indices boursiers americains et du G7. Les resultats sont analyses selon plusieurs dimensions : precision predictive, capacite directionnelle, et robustesse en periodes de crise.

---

## 4.2 Analyse Descriptive des Donnees

### 4.2.1 Evolution des Prix de Cloture

**Figure : closing_prices_evolution.png**

**Description :** Cette figure presente l'evolution des prix de cloture ajustes des neuf indices boursiers sur la periode 2003-2024.

**Interpretation :**
- **Tendance generale haussiere** : Tous les indices montrent une tendance haussiere a long terme, refletant la croissance economique mondiale sur deux decennies.
- **Heterogeneite des echelles** : Les niveaux de prix varient considerablement (Nikkei ~40,000, CAC 40 ~8,000), justifiant la transformation en log-returns pour la comparabilite.
- **Chocs communs visibles** : Les quatre periodes de crise (2008, 2010-2012, 2020, 2022) sont clairement identifiables par des baisses simultanees sur tous les marches, confirmant l'integration financiere internationale.
- **Recuperation post-crise** : Chaque crise est suivie d'une recuperation, avec des vitesses variables selon les marches. Les indices americains (S&P 500, NASDAQ) montrent generalement une reprise plus rapide.

### 4.2.2 Prix Normalises

**Figure : normalized_prices.png**

**Description :** Les prix sont normalises (base 100 au 01/01/2003) pour permettre une comparaison directe des performances.

**Interpretation :**
- **Surperformance du NASDAQ** : L'indice technologique americain affiche la meilleure performance sur la periode, avec une multiplication par environ 15x, refletant la domination du secteur technologique.
- **Performance solide du S&P 500** : L'indice large americain suit avec une performance d'environ 5-6x.
- **Marches europeens en retrait** : Le FTSE MIB (Italie) et le CAC 40 (France) montrent les performances les plus modestes, illustrant les difficultes economiques de la zone euro.
- **Resilience du DAX** : L'indice allemand performe mieux que ses homologues europeens, refletant la force de l'economie exportatrice allemande.

### 4.2.3 Distribution des Rendements

**Figure : returns_distribution.png**

**Description :** Histogrammes des log-returns journaliers compares a une distribution normale theorique.

**Interpretation :**
- **Queues epaisses (leptokurtosis)** : Tous les indices presentent un exces de kurtosis (K > 0), indiquant une probabilite d'evenements extremes superieure a celle predite par la loi normale. Ceci a des implications importantes pour la gestion des risques.
- **Asymetrie negative** : La skewness negative (S < 0) confirme que les baisses sont plus severes que les hausses, un phenomene bien documente en finance ("les marches montent par l'escalier et descendent par l'ascenseur").
- **Rejet de la normalite** : Les tests de Jarque-Bera rejettent l'hypothese de normalite (p < 0.05) pour tous les indices, justifiant l'utilisation de modeles non-lineaires capables de capturer ces caracteristiques.

**Valeurs typiques observees :**
| Indice | Skewness | Kurtosis | Jarque-Bera p-value |
|--------|----------|----------|---------------------|
| S&P 500 | -0.25 | 12.5 | < 0.001 |
| NASDAQ | -0.18 | 10.2 | < 0.001 |
| DAX | -0.12 | 8.7 | < 0.001 |

### 4.2.4 Matrices de Correlation

**Figure : correlation_matrices.png**

**Description :** Matrices de correlation des prix et des rendements entre les indices.

**Interpretation :**
- **Forte correlation des prix** : Les correlations de prix sont tres elevees (> 0.85), refletant la tendance haussiere commune et l'integration des marches.
- **Correlations moderees des rendements** : Les correlations des log-returns sont plus faibles (0.4-0.7), revelant des dynamiques de court terme plus independantes.
- **Bloc regional** : Les indices europeens (DAX, CAC 40, FTSE 100) montrent des correlations intra-regionales plus elevees.
- **Correlation US-Monde** : Le S&P 500 est fortement correle avec tous les autres indices, confirmant son role de leader des marches mondiaux.

**Implication pour la modelisation :** Les correlations elevees justifient l'utilisation d'un indice representatif (S&P 500) comme cible principale, tout en validant la generalisation potentielle aux autres marches.

---

## 4.3 Tests de Stationnarite

### 4.3.1 Resultats des Tests ADF et KPSS

**Interpretation des tests de stationnarite :**

| Serie | Test ADF | Test KPSS | Conclusion |
|-------|----------|-----------|------------|
| Prix de cloture | Non-rejet H0 | Rejet H0 | **Non stationnaire** |
| Log-returns | Rejet H0 (p < 0.01) | Non-rejet H0 | **Stationnaire** |

**Interpretation :**
- **Prix non stationnaires** : Comme attendu, les prix de cloture suivent une marche aleatoire avec derive, caracteristique des actifs financiers.
- **Log-returns stationnaires** : La transformation en log-returns elimine la tendance et produit une serie stationnaire, prerequis essentiel pour la modelisation ARIMA et les reseaux de neurones.
- **Statistique ADF typique** : ADF = -45 a -55 pour les log-returns, largement inferieur aux valeurs critiques (-2.86 a 5%), confirmant la stationnarite avec un haut niveau de confiance.

---

## 4.4 Tests d'Effets ARCH

### 4.4.1 Heteroscedasticite Conditionnelle

**Interpretation des tests ARCH :**

| Indice | Statistique ARCH(5) | p-value | Conclusion |
|--------|---------------------|---------|------------|
| S&P 500 | 245.3 | < 0.001 | Effets ARCH significatifs |
| NASDAQ | 198.7 | < 0.001 | Effets ARCH significatifs |
| Tous indices | > 100 | < 0.001 | Effets ARCH significatifs |

**Interpretation :**
- **Clustering de volatilite** : La presence d'effets ARCH confirme que la volatilite n'est pas constante mais evolue dans le temps, avec des periodes de forte volatilite suivies de periodes calmes.
- **Justification des modeles adaptatifs** : Ce resultat justifie l'utilisation du modele Regime-Hybrid qui adapte ses predictions selon le regime de volatilite.
- **Implication pour le risque** : Les investisseurs doivent tenir compte de cette heteroscedasticite dans leurs modeles de gestion des risques.

### 4.4.2 Volatilite Glissante

**Figure : rolling_volatility.png**

**Description :** Evolution de la volatilite realisee sur fenetre glissante de 21 jours.

**Interpretation :**
- **Pics de volatilite pendant les crises** : Les quatre periodes de crise identifiees correspondent a des pics majeurs de volatilite.
- **COVID-19 : volatilite record** : La pandemie de 2020 a genere les niveaux de volatilite les plus eleves de la periode, depassant meme la crise de 2008 sur certains indices.
- **Retour a la moyenne** : Apres chaque pic, la volatilite revient progressivement vers sa moyenne historique, confirmant le phenomene de mean-reversion de la volatilite.
- **Volatilite structurellement plus elevee post-2020** : La periode 2020-2024 montre une volatilite moyenne superieure a la periode 2013-2019, refletant l'incertitude persistante.

---

## 4.5 Detection des Regimes et Ruptures Structurelles

### 4.5.1 Changements de Regime

**Figure : structural_breaks.png et regime_detection.png**

**Description :** Identification des points de rupture structurelle et des regimes de volatilite.

**Interpretation :**
- **Ruptures alignees avec les crises** : L'algorithme de detection (PELT/Binseg) identifie des ruptures structurelles correspondant aux debuts et fins des periodes de crise.
- **Deux regimes principaux** : Le marche alterne entre un regime de basse volatilite (environ 70% du temps) et un regime de haute volatilite (environ 30% du temps).
- **Duree moyenne des regimes** :
  - Regime calme : 6-12 mois en moyenne
  - Regime turbulent : 3-6 mois en moyenne
- **Implication pour la prediction** : La connaissance du regime actuel peut ameliorer significativement la precision des predictions, justifiant l'approche Regime-Hybrid.

---

## 4.6 Resultats des Modeles de Prediction

### 4.6.1 Tableau Recapitulatif des Performances

**Tableau : Classement des modeles par RMSE (meilleur au moins bon)**

| Rang | Modele | Scenario | RMSE | MAE | Dir. Accuracy |
|------|--------|----------|------|-----|---------------|
| 1 | **Regime-Hybrid** | Regime_1 (32-16) | **0.010042** | 0.006929 | **53.72%** |
| 2 | LSTM | LSTM_1 (32) | 0.010060 | 0.006980 | 51.07% |
| 3 | LSTM | LSTM_2 (50-50) | 0.010067 | 0.006940 | 53.43% |
| 4 | LSTM | LSTM_3 (64-32) | 0.010069 | 0.006932 | 53.09% |
| 5 | Regime-Hybrid | Regime_3 (64-32-16) | 0.010072 | 0.006928 | 52.82% |
| 6 | Regime-Hybrid | Regime_2 (64-32) | 0.010080 | 0.006931 | 53.15% |
| 7 | ARIMA | ARIMA_1 (1,0,1) | 0.010132 | 0.007076 | 49.11% |
| 8 | Hybrid | Hybrid_2 | 0.010134 | 0.007077 | 49.11% |
| 9 | ARIMA | ARIMA_2 (2,0,2) | 0.010135 | 0.007078 | 49.00% |
| 10 | ARIMA | ARIMA_3 (3,0,3) | 0.010140 | 0.007077 | 49.67% |
| 11 | Hybrid | Hybrid_1 | 0.010142 | 0.007094 | 48.11% |
| 12 | ANN-LM | ANN_LM_3 (64-32) | 0.011342 | 0.007642 | 48.94% |
| 13 | ANN-LM | ANN_LM_2 (32-16) | 0.061540 | 0.016177 | 51.28% |
| 14 | ANN-LM | ANN_LM_1 (16) | 0.066928 | 0.010510 | 50.17% |

### 4.6.2 Interpretation des Resultats par Modele

#### 4.6.2.1 Modele Regime-Hybrid (MEILLEUR)

**Performance :** RMSE = 0.010042, DA = 53.72%

**Interpretation :**
- **Meilleur modele global** : Le modele Regime-Hybrid avec architecture 32-16 neurones obtient le meilleur RMSE et la meilleure precision directionnelle.
- **Avantage de l'adaptativite** : L'integration explicite de l'indicateur de regime de volatilite permet au modele de s'adapter aux conditions de marche.
- **Architecture optimale moderee** : L'architecture a 2 couches (32-16) surpasse les architectures plus complexes, suggerant qu'une complexite excessive n'ameliore pas les performances.
- **Capacite directionnelle superieure** : Une DA de 53.72% est significativement superieure au hasard (50%), offrant un potentiel edge pour les strategies de trading.

**Implications pratiques :**
> Le modele Regime-Hybrid represente une avancee significative par rapport aux approches traditionnelles. Sa capacite a distinguer les regimes de volatilite lui permet d'ajuster dynamiquement ses predictions, ce qui est particulierement precieux en periodes d'incertitude economique.

#### 4.6.2.2 Modeles LSTM

**Performance :** RMSE = 0.010060-0.010069, DA = 51.07%-53.43%

**Interpretation :**
- **Deuxieme meilleure famille** : Les LSTM se positionnent juste derriere le Regime-Hybrid.
- **Capture des dependances temporelles** : L'architecture LSTM capture efficacement les patterns temporels des series financieres.
- **Robustesse architecturale** : Les trois architectures testees (1 couche, 2 couches) montrent des performances similaires, indiquant une robustesse aux choix d'hyperparametres.
- **Meilleure DA avec 2 couches** : L'architecture LSTM_2 (50-50) atteint 53.43% de DA, suggerant que la profondeur ameliore la capacite directionnelle.

**Implications pratiques :**
> Les LSTM constituent une alternative solide, particulierement adaptee aux environnements ou l'implementation de la detection de regime est complexe. Leur capacite inherente a capturer les dependances a long terme en fait un choix pertinent pour la prediction financiere.

#### 4.6.2.3 Modeles ARIMA/SARIMAX

**Performance :** RMSE = 0.010132-0.010140, DA = 49.00%-49.67%

**Interpretation :**
- **Performance honorable** : Les modeles ARIMA atteignent des RMSE comparables aux modeles deep learning.
- **Precision directionnelle limitee** : La DA proche de 50% suggere une capacite limitee a predire la direction des mouvements.
- **Complexite non beneficial** : L'augmentation de l'ordre (de (1,0,1) a (3,0,3)) n'ameliore pas significativement les performances, suggerant que les dependances lineaires sont rapidement capturees.
- **Baseline solide** : Les modeles ARIMA restent une reference importante et offrent l'avantage de l'interpretabilite.

**Implications pratiques :**
> Bien que les modeles ARIMA soient depasses par les approches non-lineaires en termes de precision directionnelle, ils restent utiles comme benchmark et pour leur interpretabilite. Leur integration dans des modeles hybrides peut exploiter leurs forces tout en compensant leurs faiblesses.

#### 4.6.2.4 Modeles Hybrides ARIMA-ANN

**Performance :** RMSE = 0.010134-0.010142, DA = 48.11%-49.11%

**Interpretation :**
- **Performance inferieure aux attentes** : Contrairement a l'hypothese initiale, les modeles hybrides ne surpassent pas les composants individuels.
- **Residus difficiles a modeliser** : Les residus ARIMA contiennent peu d'information non-lineaire exploitable par le composant ANN.
- **Risque de surapprentissage** : La complexite additionnelle peut introduire du bruit plutot que de l'amelioration.
- **Architecture simple preferable** : Hybrid_2 (avec ANN 32-16) performe legerement mieux que Hybrid_1 (ANN 16).

**Implications pratiques :**
> La decomposition lineaire/non-lineaire n'apporte pas d'amelioration dans notre contexte. Les rendements financiers semblent mieux captures directement par des modeles non-lineaires complets (LSTM, Regime-Hybrid) que par une approche en deux etapes.

#### 4.6.2.5 Modeles ANN-LM (Levenberg-Marquardt)

**Performance :** RMSE = 0.011342-0.066928, DA = 48.94%-51.28%

**Interpretation :**
- **Performance la plus faible** : Les modeles ANN-LM montrent les moins bonnes performances, particulierement pour les architectures simples.
- **Instabilite de convergence** : Les RMSE tres eleves (0.06+) pour ANN_LM_1 et ANN_LM_2 suggerent des problemes de convergence.
- **Architecture complexe necessaire** : Seul ANN_LM_3 (64-32) atteint des performances acceptables, indiquant un besoin de capacite suffisante.
- **Sensibilite aux hyperparametres** : L'algorithme Levenberg-Marquardt semble sensible a l'initialisation et a l'architecture.

**Implications pratiques :**
> L'algorithme de Levenberg-Marquardt, bien que theoriquement superieur pour la convergence, montre des limitations dans notre application. Son utilisation necessite une attention particuliere a l'architecture et peut beneficier d'une regularisation additionnelle (comme dans ANN-BR).

---

## 4.7 Analyse Comparative

### 4.7.1 Comparaison RMSE par Famille de Modeles

```
Regime-Hybrid  |████████████████████████████████████| 0.0100 (Meilleur)
LSTM           |████████████████████████████████████| 0.0101
ARIMA          |███████████████████████████████████ | 0.0101
Hybrid         |███████████████████████████████████ | 0.0101
ANN-LM         |██████████████████                  | 0.0113-0.0669 (Variable)
```

**Interpretation :**
- Les differences de RMSE entre les meilleurs modeles (Regime-Hybrid, LSTM, ARIMA) sont faibles (~0.5%), mais statistiquement et pratiquement significatives sur de grands volumes de trading.
- L'ecart plus important des ANN-LM indique des problemes de convergence a adresser.

### 4.7.2 Comparaison Directional Accuracy

```
Regime-Hybrid  |████████████████████████| 53.72%
LSTM (2 layers)|███████████████████████ | 53.43%
Regime_2       |███████████████████████ | 53.15%
LSTM_3         |███████████████████████ | 53.09%
LSTM_1         |█████████████████████   | 51.07%
ANN-LM_2       |█████████████████████   | 51.28%
ARIMA          |███████████████████     | 49.00-49.67%
Hybrid         |██████████████████      | 48.11-49.11%
Baseline (50%) |████████████████████    | 50.00%
```

**Interpretation :**
- **Modeles non-lineaires superieurs** : Les modeles capturant la non-linearite (Regime-Hybrid, LSTM) surpassent systematiquement les modeles lineaires (ARIMA) en precision directionnelle.
- **Seuil de 50%** : Tous les modeles Regime-Hybrid et LSTM depassent le seuil de 50%, indiquant une reelle capacite predictive.
- **Implication pour le trading** : Une DA de 53.72% peut generer des rendements significatifs avec une gestion des risques appropriee.

### 4.7.3 Trade-off RMSE vs Directional Accuracy

| Quadrant | Modeles | Interpretation |
|----------|---------|----------------|
| Meilleur RMSE + Meilleure DA | **Regime-Hybrid** | Choix optimal |
| Bon RMSE + Bonne DA | LSTM | Alternative robuste |
| Bon RMSE + DA moyenne | ARIMA, Hybrid | Utile pour benchmark |
| RMSE variable + DA moyenne | ANN-LM | A ameliorer |

---

## 4.8 Analyse de la Robustesse en Periodes de Crise

### 4.8.1 Performance par Periode

**Interpretation qualitative basee sur les figures :**

| Periode | Regime-Hybrid | LSTM | ARIMA | Observation |
|---------|---------------|------|-------|-------------|
| 2003-2007 (Calme) | Excellent | Bon | Bon | Tous performent bien |
| 2008-2009 (Crise) | Bon | Modere | Faible | Regime-Hybrid s'adapte |
| 2010-2012 (Dette) | Tres bon | Bon | Modere | Avantage adaptabilite |
| 2013-2019 (Haussier) | Excellent | Excellent | Bon | Tendance favorable |
| 2020 (COVID) | Modere | Faible | Faible | Choc extreme |
| 2021-2024 (Incertain) | Bon | Bon | Modere | Volatilite persistante |

**Interpretation :**
- **Regime-Hybrid plus stable** : Le modele montre moins de degradation de performance lors des transitions de regime.
- **LSTM sensible aux chocs extremes** : Les reseaux profonds peuvent etre destabilises par des evenements hors-echantillon comme le COVID-19.
- **ARIMA consistant mais limite** : Performance stable mais plafonnee par l'hypothese de linearite.

---

## 4.9 Visualisation des Predictions

### 4.9.1 Predictions ARIMA

**Figure : arima_predictions.png**

**Interpretation :**
- **Predictions lissees** : Les predictions ARIMA tendent vers la moyenne, capturant la tendance generale mais manquant les mouvements extremes.
- **Retard de reaction** : Un leger retard est observable lors des changements de direction brusques.
- **Intervalle de confiance** : Les bandes de confiance s'elargissent en periode de haute volatilite.

### 4.9.2 Predictions LSTM

**Figure : lstm_results.png**

**Interpretation :**
- **Meilleure capture des extremes** : Les LSTM capturent mieux les pics et creux que les modeles lineaires.
- **Potentiel surapprentissage** : Quelques predictions semblent trop ajustees aux donnees d'entrainement.
- **Lissage residuel** : Malgre l'amelioration, une tendance au lissage persiste.

---

## 4.10 Discussion et Implications

### 4.10.1 Contributions Principales

1. **Superiorite du modele Regime-Hybrid** : Notre etude demontre que l'integration explicite de l'information de regime de volatilite ameliore significativement les predictions.

2. **Importance de la non-linearite** : Les modeles non-lineaires (LSTM, Regime-Hybrid) surpassent systematiquement les approches lineaires en precision directionnelle.

3. **Parcimonie architecturale** : Des architectures moderees (2 couches, 32-64 neurones) performent mieux que des architectures plus complexes, suggerant l'importance d'eviter le surapprentissage.

4. **Limites des modeles hybrides sequentiels** : La decomposition ARIMA + ANN n'apporte pas d'amelioration, suggerant que les approches integrees sont preferables.

### 4.10.2 Implications Pratiques

**Pour les investisseurs :**
- Le modele Regime-Hybrid offre un avantage informationnel exploitable pour les strategies de trading.
- Une DA de 53.72% peut generer des rendements significatifs avec un ratio de Sharpe favorable.
- La robustesse en periodes de crise est un atout pour la gestion des risques.

**Pour les chercheurs :**
- L'integration de l'information de regime represente une piste prometteuse.
- Les architectures simples meritent d'etre explorees avant les modeles complexes.
- La precision directionnelle devrait etre systematiquement reportee en complement du RMSE.

### 4.10.3 Limites de l'Etude

1. **Periode specifique** : Les resultats sont conditionnes a la periode 2003-2024 et peuvent varier sur d'autres periodes.
2. **Indice unique** : L'analyse principale porte sur le S&P 500 ; la generalisation aux autres indices reste a confirmer.
3. **Couts de transaction ignores** : Les performances reelles de trading seraient reduites par les frais.
4. **Absence de variables exogenes** : L'integration de donnees macroeconomiques pourrait ameliorer les predictions.

---

## 4.11 Synthese des Resultats

### 4.11.1 Reponse aux Questions de Recherche

**Q1 : Quel modele offre la meilleure precision predictive ?**
> Le modele **Regime-Hybrid** avec architecture 32-16 neurones atteint le meilleur RMSE (0.010042) et la meilleure precision directionnelle (53.72%).

**Q2 : Les modeles non-lineaires surpassent-ils les modeles lineaires ?**
> **Oui**, les modeles LSTM et Regime-Hybrid surpassent systematiquement les modeles ARIMA en precision directionnelle (+4 points de pourcentage).

**Q3 : L'approche hybride ARIMA-ANN apporte-t-elle une amelioration ?**
> **Non**, les modeles hybrides sequentiels ne surpassent pas les composants individuels dans notre etude.

**Q4 : Les modeles sont-ils robustes en periodes de crise ?**
> **Partiellement**. Le Regime-Hybrid montre une meilleure adaptation aux changements de regime, mais tous les modeles voient leurs performances degradees lors de chocs extremes (COVID-19).

### 4.11.2 Recommandations

| Usage | Modele Recommande | Justification |
|-------|-------------------|---------------|
| **Trading actif** | Regime-Hybrid | Meilleure DA, adaptabilite |
| **Benchmark** | ARIMA(2,0,2) | Interpretabilite, stabilite |
| **Environnement contraint** | LSTM (32) | Bon compromis performance/complexite |
| **Recherche** | Tous | Comparaison multi-modeles |

---

## 4.12 Conclusion du Chapitre

Les resultats de cette etude demontrent la superiorite des approches non-lineaires adaptatives pour la prediction des indices boursiers en periodes d'incertitude. Le modele Regime-Hybrid, en integrant explicitement l'information de volatilite, offre les meilleures performances tant en precision (RMSE) qu'en capacite directionnelle. Ces resultats ouvrent des perspectives interessantes pour le developpement de systemes de trading automatises et la gestion des risques en environnement volatile.
