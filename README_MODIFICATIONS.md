# Modifications apportées au Notebook Stock_Prediction_Thesis_Colab.ipynb

## Date: 13 Janvier 2026

---

## 1. Courbes de Prédiction Ajoutées

### 1.1 ARIMA (Module 9)
Ajout de visualisations après le calcul des prédictions ARIMA:

```python
# Plot ARIMA predictions
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Full test period
axes[0].plot(test_ret.index, test_ret.values, label='Actual', color='blue', linewidth=1, alpha=0.7)
axes[0].plot(arima_preds.index, arima_preds.values, label='ARIMA Predicted', color='red', linewidth=1, alpha=0.7)
axes[0].set_title(f'ARIMA{best_order} Predictions - Full Test Period', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Log Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# First 100 points zoom
n_points = min(100, len(test_ret))
axes[1].plot(range(n_points), test_ret.values[:n_points], label='Actual', color='blue', linewidth=1.5, marker='o', markersize=2)
axes[1].plot(range(n_points), arima_preds.values[:n_points], label='Predicted', color='red', linewidth=1.5, marker='x', markersize=2, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[1].set_title(f'ARIMA Predictions (First {n_points} Test Points)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Log Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('arima_predictions.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 1.2 ANN-LM (Module 10)
Ajout de visualisations pour le modèle Levenberg-Marquardt:

```python
# Plot ANN-LM predictions
test_dates_ann = y_ann.iloc[train_size+val_size:].index

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Full test period
axes[0].plot(test_dates_ann, y_test_ann, label='Actual', color='blue', linewidth=1, alpha=0.7)
axes[0].plot(test_dates_ann, lm_pred, label='ANN-LM Predicted', color='green', linewidth=1, alpha=0.7)
axes[0].set_title('ANN-LM (Levenberg-Marquardt) Predictions - Full Test Period', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Log Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# First 100 points zoom
n_points = min(100, len(y_test_ann))
axes[1].plot(range(n_points), y_test_ann[:n_points], label='Actual', color='blue', linewidth=1.5, marker='o', markersize=2)
axes[1].plot(range(n_points), lm_pred[:n_points], label='Predicted', color='green', linewidth=1.5, marker='x', markersize=2, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[1].set_title(f'ANN-LM Predictions (First {n_points} Test Points)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Log Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ann_lm_predictions.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 1.3 ANN-BR (Module 10)
Ajout de visualisations pour le modèle Bayesian Regularization:

```python
# Plot ANN-BR predictions
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Full test period
axes[0].plot(test_dates_ann, y_test_ann, label='Actual', color='blue', linewidth=1, alpha=0.7)
axes[0].plot(test_dates_ann, br_pred, label='ANN-BR Predicted', color='purple', linewidth=1, alpha=0.7)
axes[0].set_title('ANN-BR (Bayesian Regularization) Predictions - Full Test Period', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Log Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# First 100 points zoom
n_points = min(100, len(y_test_ann))
axes[1].plot(range(n_points), y_test_ann[:n_points], label='Actual', color='blue', linewidth=1.5, marker='o', markersize=2)
axes[1].plot(range(n_points), br_pred[:n_points], label='Predicted', color='purple', linewidth=1.5, marker='x', markersize=2, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[1].set_title(f'ANN-BR Predictions (First {n_points} Test Points)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Log Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('ann_br_predictions.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 1.4 Hybrid ARIMA-ANN (Module 11)
Ajout de visualisations pour le modèle hybride:

```python
# Plot Hybrid ARIMA-ANN predictions
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Full test period
axes[0].plot(test_ret.index, test_ret.values, label='Actual', color='blue', linewidth=1, alpha=0.7)
axes[0].plot(hybrid_arima_ann_pred.index, hybrid_arima_ann_pred.values, label='Hybrid ARIMA-ANN Predicted', color='orange', linewidth=1, alpha=0.7)
axes[0].set_title('Hybrid ARIMA-ANN Predictions - Full Test Period', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Log Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# First 100 points zoom
n_points = min(100, len(test_ret))
axes[1].plot(range(n_points), test_ret.values[:n_points], label='Actual', color='blue', linewidth=1.5, marker='o', markersize=2)
axes[1].plot(range(n_points), hybrid_arima_ann_pred.values[:n_points], label='Predicted', color='orange', linewidth=1.5, marker='x', markersize=2, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[1].set_title(f'Hybrid ARIMA-ANN Predictions (First {n_points} Test Points)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Log Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('hybrid_arima_ann_predictions.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 1.5 Regime-Hybrid (Module 11)
Ajout de visualisations pour le modèle hybride avec régimes:

```python
# Plot Regime-Hybrid predictions
fig, axes = plt.subplots(2, 1, figsize=(14, 8))

# Full test period
axes[0].plot(test_dates_reg, y_test_reg, label='Actual', color='blue', linewidth=1, alpha=0.7)
axes[0].plot(test_dates_reg, regime_pred, label='Regime-Hybrid Predicted', color='darkred', linewidth=1, alpha=0.7)
axes[0].set_title('Regime-Aware Hybrid ANN Predictions - Full Test Period', fontsize=12, fontweight='bold')
axes[0].set_xlabel('Date')
axes[0].set_ylabel('Log Return')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# First 100 points zoom
n_points = min(100, len(y_test_reg))
axes[1].plot(range(n_points), y_test_reg[:n_points], label='Actual', color='blue', linewidth=1.5, marker='o', markersize=2)
axes[1].plot(range(n_points), regime_pred[:n_points], label='Predicted', color='darkred', linewidth=1.5, marker='x', markersize=2, alpha=0.7)
axes[1].axhline(y=0, color='black', linestyle='--', linewidth=0.5)
axes[1].set_title(f'Regime-Hybrid Predictions (First {n_points} Test Points)', fontsize=12, fontweight='bold')
axes[1].set_xlabel('Time Step')
axes[1].set_ylabel('Log Return')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('regime_hybrid_predictions.png', dpi=300, bbox_inches='tight')
plt.show()
```

---

## 2. Graphiques Comparatifs Ajoutés (Module 12)

### 2.1 Comparaison côte à côte de tous les modèles

```python
# Comparative Visualization of ALL Model Predictions
fig, axes = plt.subplots(3, 2, figsize=(16, 14))

# Define colors for each model
model_colors = {
    'ARIMA': 'red',
    'LSTM': 'green',
    'ANN-LM': 'purple',
    'ANN-BR': 'orange',
    'Hybrid-ARIMA-ANN': 'brown',
    'Regime-Hybrid': 'darkblue'
}

n_points = 100

# 1. ARIMA
ax = axes[0, 0]
ax.plot(range(n_points), test_ret.values[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), arima_preds.values[:n_points], label='ARIMA', color=model_colors['ARIMA'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('ARIMA Predictions', fontsize=11, fontweight='bold')
ax.set_ylabel('Log Return')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# 2. LSTM
ax = axes[0, 1]
ax.plot(range(n_points), y_test_orig[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), lstm_pred[:n_points], label='LSTM', color=model_colors['LSTM'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('LSTM Predictions', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# 3. ANN-LM
ax = axes[1, 0]
ax.plot(range(n_points), y_test_ann[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), lm_pred[:n_points], label='ANN-LM', color=model_colors['ANN-LM'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('ANN-LM (Levenberg-Marquardt) Predictions', fontsize=11, fontweight='bold')
ax.set_ylabel('Log Return')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# 4. ANN-BR
ax = axes[1, 1]
ax.plot(range(n_points), y_test_ann[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), br_pred[:n_points], label='ANN-BR', color=model_colors['ANN-BR'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('ANN-BR (Bayesian Regularization) Predictions', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# 5. Hybrid ARIMA-ANN
ax = axes[2, 0]
ax.plot(range(n_points), test_ret.values[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), hybrid_arima_ann_pred.values[:n_points], label='Hybrid-ARIMA-ANN', color=model_colors['Hybrid-ARIMA-ANN'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('Hybrid ARIMA-ANN Predictions', fontsize=11, fontweight='bold')
ax.set_xlabel('Time Step')
ax.set_ylabel('Log Return')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

# 6. Regime-Hybrid
ax = axes[2, 1]
ax.plot(range(n_points), y_test_reg[:n_points], label='Actual', color='blue', linewidth=1.5)
ax.plot(range(n_points), regime_pred[:n_points], label='Regime-Hybrid', color=model_colors['Regime-Hybrid'], linewidth=1.2, alpha=0.8)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('Regime-Aware Hybrid Predictions', fontsize=11, fontweight='bold')
ax.set_xlabel('Time Step')
ax.legend(loc='upper right', fontsize=8)
ax.grid(True, alpha=0.3)

plt.suptitle(f'Comparison of All Model Predictions ({TARGET_INDEX})', fontsize=14, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig('all_models_comparison.png', dpi=300, bbox_inches='tight')
plt.show()
```

### 2.2 Prédictions superposées et erreurs

```python
# Superimposed Predictions (All Models on One Graph)
fig, axes = plt.subplots(2, 1, figsize=(16, 10))

n_plot = 80  # Points to show for clarity

# Plot 1: All models together
ax = axes[0]
ax.plot(range(n_plot), test_ret.values[:n_plot], label='Actual', color='blue', linewidth=2.5, marker='o', markersize=3)
ax.plot(range(n_plot), arima_preds.values[:n_plot], label='ARIMA', color='red', linewidth=1, alpha=0.7)
ax.plot(range(n_plot), lstm_pred[:n_plot], label='LSTM', color='green', linewidth=1, alpha=0.7)
ax.plot(range(n_plot), lm_pred[:n_plot], label='ANN-LM', color='purple', linewidth=1, alpha=0.7)
ax.plot(range(n_plot), br_pred[:n_plot], label='ANN-BR', color='orange', linewidth=1, alpha=0.7)
ax.plot(range(n_plot), hybrid_arima_ann_pred.values[:n_plot], label='Hybrid-ARIMA-ANN', color='brown', linewidth=1, alpha=0.7)
ax.plot(range(n_plot), regime_pred[:n_plot], label='Regime-Hybrid', color='darkblue', linewidth=1, alpha=0.7)
ax.axhline(y=0, color='gray', linestyle='--', linewidth=0.5)
ax.set_title('All Model Predictions Superimposed (First 80 Test Points)', fontsize=12, fontweight='bold')
ax.set_xlabel('Time Step')
ax.set_ylabel('Log Return')
ax.legend(loc='upper right', ncol=2, fontsize=9)
ax.grid(True, alpha=0.3)

# Plot 2: Prediction Errors (deviation from actual)
ax = axes[1]
ax.plot(range(n_plot), np.zeros(n_plot), label='Perfect Prediction', color='black', linewidth=2, linestyle='--')
ax.plot(range(n_plot), arima_preds.values[:n_plot] - test_ret.values[:n_plot], label='ARIMA Error', color='red', linewidth=1, alpha=0.6)
ax.plot(range(n_plot), lstm_pred[:n_plot] - y_test_orig[:n_plot], label='LSTM Error', color='green', linewidth=1, alpha=0.6)
ax.plot(range(n_plot), lm_pred[:n_plot] - y_test_ann[:n_plot], label='ANN-LM Error', color='purple', linewidth=1, alpha=0.6)
ax.plot(range(n_plot), br_pred[:n_plot] - y_test_ann[:n_plot], label='ANN-BR Error', color='orange', linewidth=1, alpha=0.6)
ax.plot(range(n_plot), hybrid_arima_ann_pred.values[:n_plot] - test_ret.values[:n_plot], label='Hybrid Error', color='brown', linewidth=1, alpha=0.6)
ax.plot(range(n_plot), regime_pred[:n_plot] - y_test_reg[:n_plot], label='Regime-Hybrid Error', color='darkblue', linewidth=1, alpha=0.6)
ax.set_title('Prediction Errors (Predicted - Actual)', fontsize=12, fontweight='bold')
ax.set_xlabel('Time Step')
ax.set_ylabel('Error')
ax.legend(loc='upper right', ncol=2, fontsize=9)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('all_predictions_superimposed.png', dpi=300, bbox_inches='tight')
plt.show()
```

---

## 3. Correction du Markov Switching (Module 6)

### Problèmes corrigés:
1. **Index mal alignés** entre `target_returns` et `regime_probs`
2. **Graphique des probabilités vide** à cause de `fill_between` avec des données mal formatées
3. **Fallback insuffisant** quand le modèle Markov échouait

### Nouvelle implémentation complète:

```python
# Markov Switching Model
print("\n🔄 MARKOV SWITCHING MODEL (2 Regimes):")

# Clean target returns
target_returns_clean = target_returns.dropna()

try:
    # Fit Markov Switching model
    ms_model = MarkovRegression(target_returns_clean, k_regimes=2, switching_variance=True)
    ms_fitted = ms_model.fit(disp=False)

    # Get smoothed probabilities
    smoothed_probs = ms_fitted.smoothed_marginal_probabilities

    # Handle different output formats from statsmodels
    if isinstance(smoothed_probs, pd.DataFrame):
        regime_probs = smoothed_probs.copy()
        regime_probs.columns = ['P(Regime_1)', 'P(Regime_2)']
    else:
        regime_probs = pd.DataFrame(
            smoothed_probs,
            index=target_returns_clean.index,
            columns=['P(Regime_1)', 'P(Regime_2)']
        )

    regime_probs['Regime'] = (regime_probs['P(Regime_2)'] > 0.5).astype(int) + 1

    # Regime statistics
    print("\n   📊 REGIME STATISTICS:")
    for i in [1, 2]:
        mask = regime_probs['Regime'] == i
        regime_returns = target_returns_clean[mask]
        print(f"\n   Regime {i} ({'Low Volatility/Bull' if i == 1 else 'High Volatility/Bear'}):")
        print(f"      Days: {mask.sum()} ({mask.mean()*100:.1f}%)")
        print(f"      Ann. Return: {regime_returns.mean()*252*100:.2f}%")
        print(f"      Ann. Volatility: {regime_returns.std()*np.sqrt(252)*100:.2f}%")

    ms_success = True
    print("\n   ✅ Markov Switching model fitted successfully!")

except Exception as e:
    print(f"   ⚠️ Markov Switching failed: {e}")
    print("   Using volatility-based regime detection instead...")

    # Fallback: Simple volatility-based regimes
    rolling_vol = target_returns_clean.rolling(21).std()
    vol_median = rolling_vol.median()

    regime_probs = pd.DataFrame(index=target_returns_clean.index)
    regime_probs['high_vol'] = (rolling_vol > vol_median).astype(int)
    regime_probs['Regime'] = regime_probs['high_vol'] + 1

    # Create smooth probabilities based on volatility percentile
    vol_percentile = rolling_vol.rank(pct=True)
    regime_probs['P(Regime_1)'] = 1 - vol_percentile
    regime_probs['P(Regime_2)'] = vol_percentile
    regime_probs = regime_probs.dropna()

    # Statistics for fallback
    print("\n   📊 REGIME STATISTICS (Volatility-based):")
    for i in [1, 2]:
        mask = regime_probs['Regime'] == i
        regime_returns = target_returns_clean.loc[regime_probs.index][mask]
        print(f"\n   Regime {i} ({'Low Volatility' if i == 1 else 'High Volatility'}):")
        print(f"      Days: {mask.sum()} ({mask.mean()*100:.1f}%)")
        print(f"      Ann. Return: {regime_returns.mean()*252*100:.2f}%")
        print(f"      Ann. Volatility: {regime_returns.std()*np.sqrt(252)*100:.2f}%")

    ms_success = False

# Align returns with regime_probs for plotting
returns_for_plot = target_returns_clean.loc[regime_probs.index]

# Plot regimes - Improved visualization (3 graphiques)
fig, axes = plt.subplots(3, 1, figsize=(14, 12))

# Plot 1: Returns colored by regime
ax1 = axes[0]
regime_colors = regime_probs['Regime'].map({1: 'green', 2: 'red'})
ax1.scatter(returns_for_plot.index, returns_for_plot.values,
           c=regime_colors.values, s=3, alpha=0.6)
ax1.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
ax1.set_title(f'{TARGET_INDEX} Returns Colored by Regime (Green=Bull/Low Vol, Red=Bear/High Vol)',
             fontsize=12, fontweight='bold')
ax1.set_ylabel('Log Return')
ax1.grid(True, alpha=0.3)

# Add crisis period shading
for crisis, (start, end) in CRISIS_PERIODS.items():
    ax1.axvspan(pd.to_datetime(start), pd.to_datetime(end), alpha=0.15, color='gray')

# Plot 2: Regime probabilities (smoothed)
ax2 = axes[1]
ax2.fill_between(regime_probs.index, 0, regime_probs['P(Regime_1)'],
                alpha=0.7, color='green', label='P(Regime 1 - Bull/Low Vol)')
ax2.fill_between(regime_probs.index, regime_probs['P(Regime_1)'], 1,
                alpha=0.7, color='red', label='P(Regime 2 - Bear/High Vol)')
ax2.axhline(y=0.5, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax2.set_title('Smoothed Regime Probabilities', fontsize=12, fontweight='bold')
ax2.set_ylabel('Probability')
ax2.legend(loc='upper right')
ax2.set_ylim(0, 1)
ax2.grid(True, alpha=0.3)

# Add crisis period shading
for crisis, (start, end) in CRISIS_PERIODS.items():
    ax2.axvspan(pd.to_datetime(start), pd.to_datetime(end), alpha=0.15, color='gray')

# Plot 3: Regime Timeline (clear binary view)
ax3 = axes[2]
regime_binary = (regime_probs['Regime'] == 2).astype(int)
ax3.fill_between(regime_probs.index, 0, regime_binary,
                step='post', alpha=0.7, color='red', label='Bear/High Vol Regime')
ax3.fill_between(regime_probs.index, regime_binary, 1,
                step='post', alpha=0.7, color='green', label='Bull/Low Vol Regime')

# Add vertical lines at regime changes
regime_changes = regime_probs['Regime'].diff().fillna(0) != 0
change_dates = regime_probs.index[regime_changes]
for date in change_dates[:50]:  # Limit to first 50 to avoid clutter
    ax3.axvline(x=date, color='black', linestyle='-', linewidth=0.3, alpha=0.5)

ax3.set_title('Regime Timeline (Detected Regime Changes)', fontsize=12, fontweight='bold')
ax3.set_xlabel('Date')
ax3.set_ylabel('Regime')
ax3.set_yticks([0.25, 0.75])
ax3.set_yticklabels(['Bull/Low Vol', 'Bear/High Vol'])
ax3.legend(loc='upper right')
ax3.grid(True, alpha=0.3, axis='x')

# Add crisis period annotations
for crisis, (start, end) in CRISIS_PERIODS.items():
    ax3.axvspan(pd.to_datetime(start), pd.to_datetime(end), alpha=0.2, color='orange')
    mid_date = pd.to_datetime(start) + (pd.to_datetime(end) - pd.to_datetime(start)) / 2
    if mid_date >= regime_probs.index.min() and mid_date <= regime_probs.index.max():
        ax3.annotate(crisis.split()[0], xy=(mid_date, 0.5), fontsize=7, ha='center', alpha=0.7)

plt.tight_layout()
plt.savefig('regime_detection.png', dpi=300, bbox_inches='tight')
plt.show()

# Summary statistics
print("\n" + "=" * 50)
print("REGIME CHANGE ANALYSIS")
print("=" * 50)
n_changes = regime_changes.sum()
print(f"\n   Total regime changes detected: {n_changes}")
print(f"   Average regime duration: {len(regime_probs) / (n_changes + 1):.1f} days")

# Regime changes during crisis periods
print("\n   Regime changes during known crisis periods:")
for crisis, (start, end) in CRISIS_PERIODS.items():
    mask = (regime_probs.index >= pd.to_datetime(start)) & (regime_probs.index <= pd.to_datetime(end))
    if mask.any():
        crisis_regimes = regime_probs.loc[mask, 'Regime']
        pct_bear = (crisis_regimes == 2).mean() * 100
        changes_in_crisis = regime_changes[mask].sum()
        print(f"   • {crisis}: {pct_bear:.1f}% in Bear regime, {changes_in_crisis} changes")
```

---

## 4. Fichiers Générés

### Nouveaux fichiers de visualisation:
| Fichier | Description |
|---------|-------------|
| `arima_predictions.png` | Prédictions ARIMA vs Actual |
| `ann_lm_predictions.png` | Prédictions ANN-LM vs Actual |
| `ann_br_predictions.png` | Prédictions ANN-BR vs Actual |
| `hybrid_arima_ann_predictions.png` | Prédictions Hybrid vs Actual |
| `regime_hybrid_predictions.png` | Prédictions Regime-Hybrid vs Actual |
| `all_models_comparison.png` | Grille 3x2 comparant tous les modèles |
| `all_predictions_superimposed.png` | Toutes prédictions superposées + erreurs |
| `regime_detection.png` | Détection de régimes améliorée (3 graphiques) |

---

## Résumé des Améliorations

1. **Visualisations complètes** pour chaque modèle (ARIMA, LSTM, ANN-LM, ANN-BR, Hybrid, Regime-Hybrid)
2. **Graphiques comparatifs** permettant une analyse visuelle directe
3. **Correction du Markov Switching** avec 3 graphiques clairs et gestion robuste des erreurs
4. **Annotations des périodes de crise** sur les graphiques de régime
5. **Statistiques détaillées** sur les changements de régime

---

## Date: 20 Janvier 2026

---

## 5. Migration ARIMA vers SARIMAX/ARIMAX (skforecast)

### 5.1 Installation de skforecast

Ajout dans la cellule d'installation:
```python
!pip install -q yfinance statsmodels arch ruptures scikit-learn tensorflow pandas numpy matplotlib seaborn scipy skforecast pmdarima
```

### 5.2 Nouveaux imports

Ajout des imports skforecast:
```python
# Skforecast for SARIMAX (optional - install with: pip install skforecast)
try:
    from skforecast.Sarimax import Sarimax
    from skforecast.ForecasterSarimax import ForecasterSarimax
    from skforecast.model_selection_sarimax import backtesting_sarimax
    SKFORECAST_AVAILABLE = True
except ImportError:
    SKFORECAST_AVAILABLE = False
```

### 5.3 Nouvelle cellule SARIMAX/ARIMAX

La cellule ARIMA a ete completement reecrite pour:

1. **Definir `all_results = []`** au debut (correction de l'erreur `NameError: name 'all_results' is not defined`)
2. **Definir `train_ret` et `test_ret`** pour la separation des donnees
3. **Definir `calculate_metrics()`** pour le calcul des metriques de performance
4. **Utiliser skforecast** pour un meilleur modele SARIMAX avec backtesting

```python
# Nouvelle implementation SARIMAX avec skforecast
if USE_SKFORECAST:
    forecaster = ForecasterSarimax(
        regressor=Sarimax(order=best_order, seasonal_order=(0, 0, 0, 0), maxiter=200),
    )
    forecaster.fit(y=train_ret, suppress_warnings=True)

    # Backtesting pour evaluation
    metric, predictions = backtesting_sarimax(
        forecaster=forecaster,
        y=target_returns,
        initial_train_size=train_size,
        fixed_train_size=False,
        steps=1,
        metric='mean_squared_error',
        refit=True,
        verbose=False,
        show_progress=True,
        suppress_warnings_fit=True
    )
```

### 5.4 Avantages de skforecast

| Fonctionnalite | ARIMA (statsmodels) | SARIMAX (skforecast) |
|----------------|---------------------|----------------------|
| Saisonnalite | Non | Oui (SARIMAX) |
| Variables exogenes | Non | Oui (ARIMAX) |
| Backtesting integre | Non | Oui |
| Optimisation des hyperparametres | Manuelle | Grid Search |
| API scikit-learn | Non | Oui |

### 5.5 Nouveaux scenarios SARIMAX/ARIMAX

Ajout de scenarios avec saisonnalite et variables exogenes dans `run_sarimax_scenarios.py`:

```python
SARIMAX_SCENARIOS = {
    'SARIMAX_1': {'order': (1, 0, 1), 'seasonal_order': (0, 0, 0, 0), 'description': 'SARIMAX(1,0,1) - Simple'},
    'SARIMAX_2': {'order': (2, 0, 2), 'seasonal_order': (0, 0, 0, 0), 'description': 'SARIMAX(2,0,2) - Moderate'},
    'SARIMAX_3': {'order': (3, 0, 3), 'seasonal_order': (0, 0, 0, 0), 'description': 'SARIMAX(3,0,3) - Complex'},
    'SARIMAX_4': {'order': (2, 1, 2), 'seasonal_order': (0, 0, 0, 0), 'description': 'SARIMAX(2,1,2) - With Differencing'},
    'SARIMAX_5': {'order': (1, 0, 1), 'seasonal_order': (1, 0, 1, 5), 'description': 'SARIMAX(1,0,1)(1,0,1,5) - Weekly Seasonality'},
}

ARIMAX_SCENARIOS = {
    'ARIMAX_1': {'order': (2, 0, 2), 'exog_vars': ['volatility', 'momentum'], 'description': 'ARIMAX(2,0,2) with Vol+Mom'},
    'ARIMAX_2': {'order': (2, 0, 2), 'exog_vars': ['volatility', 'momentum', 'cross_market'], 'description': 'ARIMAX(2,0,2) with Vol+Mom+Cross'},
    'ARIMAX_3': {'order': (3, 0, 3), 'exog_vars': ['volatility', 'momentum', 'cross_market', 'vol_regime'], 'description': 'ARIMAX(3,0,3) Full Features'},
}
```

### 5.6 Nouveaux fichiers crees

| Fichier | Description |
|---------|-------------|
| `run_sarimax_scenarios.py` | Script complet avec SARIMAX/ARIMAX via skforecast |
| `sarimax_scenarios_results.csv` | Resultats de tous les scenarios SARIMAX/ARIMAX |
| `sarimax_predictions.png` | Visualisation des predictions SARIMAX |

### 5.7 Sources et documentation

- [ARIMA and SARIMAX forecasting - skforecast](https://skforecast.org/0.12.1/user_guides/forecasting-sarimax-arima)
- [ForecasterSarimax API - skforecast](https://skforecast.org/0.14.0/api/forecastersarimax)
- [Backtesting SARIMAX - skforecast](https://skforecast.org/0.4.3/notebooks/backtesting-sarimax-arima)

---

## 6. Correction de l'erreur `all_results is not defined`

L'erreur se produisait car `all_results = []` n'etait pas defini avant d'appeler `all_results.append()`.

### Solution:
La cellule SARIMAX/ARIMA (Module 9) definit maintenant:
1. `all_results = []` - Liste pour stocker les resultats
2. `calculate_metrics()` - Fonction pour calculer RMSE, MAE, MAPE, Dir_Accuracy
3. `train_ret`, `test_ret` - Division des donnees d'entrainement et de test

---

## Resume Final des Modifications (20 Janvier 2026)

1. **Installation de skforecast** pour les modeles SARIMAX/ARIMAX avances
2. **Correction de l'erreur `all_results is not defined`** en definissant la liste au debut
3. **Migration vers SARIMAX** avec support de saisonnalite et variables exogenes
4. **Nouveau script `run_sarimax_scenarios.py`** avec tous les scenarios
5. **Backtesting integre** via skforecast pour une evaluation robuste
