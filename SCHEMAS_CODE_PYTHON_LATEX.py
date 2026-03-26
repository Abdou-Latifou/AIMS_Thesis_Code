"""
=============================================================================
CODE PYTHON ET LATEX POUR LES SCHEMAS ET TABLEAUX DU MEMOIRE
Prediction des Indices Boursiers par Reseaux de Neurones Hybrides
=============================================================================
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle
import numpy as np
import pandas as pd

# Configuration globale pour les figures
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 10
plt.rcParams['font.family'] = 'sans-serif'

# =============================================================================
# 1. PIPELINE DE PREDICTION
# =============================================================================
def plot_pipeline_prediction():
    """
    Figure 1: Pipeline de Prediction des Indices Boursiers
    """
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Titre
    ax.text(8, 11.5, 'PIPELINE DE PREDICTION DES INDICES BOURSIERS',
            ha='center', va='center', fontsize=16, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    # Boites du pipeline
    boxes = [
        (2, 9.5, 'Donnees\nBrutes', '#3498DB'),
        (5.5, 9.5, 'Preprocessing', '#9B59B6'),
        (9, 9.5, 'Tests\nStatistiques', '#E74C3C'),
        (12.5, 9.5, 'Feature\nEngineering', '#F39C12'),
        (8, 7, 'Division\n70/15/15', '#1ABC9C'),
    ]

    for x, y, text, color in boxes:
        rect = FancyBboxPatch((x-1, y-0.6), 2, 1.2,
                              boxstyle="round,pad=0.05,rounding_size=0.2",
                              facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=10, fontweight='bold', color='white')

    # Fleches horizontales
    for i in range(3):
        ax.annotate('', xy=(3.5 + i*3.5, 9.5), xytext=(3 + i*3.5, 9.5),
                   arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Fleche vers division
    ax.annotate('', xy=(8, 7.8), xytext=(12.5, 8.9),
               arrowprops=dict(arrowstyle='->', color='black', lw=2, connectionstyle='arc3,rad=-0.3'))

    # Modeles
    models = [
        (2, 4.5, 'SARIMAX', '#E74C3C'),
        (5, 4.5, 'LSTM', '#3498DB'),
        (8, 4.5, 'ANN-LM', '#9B59B6'),
        (11, 4.5, 'ANN-BR', '#F39C12'),
        (5, 2.5, 'Hybride\nARIMA-ANN', '#1ABC9C'),
        (8, 2.5, 'Regime\nHybrid', '#2ECC71'),
    ]

    for x, y, text, color in models:
        rect = FancyBboxPatch((x-1.2, y-0.6), 2.4, 1.2,
                              boxstyle="round,pad=0.05,rounding_size=0.2",
                              facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=9, fontweight='bold', color='white')

    # Fleches de division vers modeles
    for x in [2, 5, 8, 11]:
        ax.annotate('', xy=(x, 5.2), xytext=(8, 6.4),
                   arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    # Fleches vers hybrides
    ax.annotate('', xy=(5, 3.2), xytext=(5, 3.9),
               arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))
    ax.annotate('', xy=(8, 3.2), xytext=(8, 3.9),
               arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    # Evaluation
    rect = FancyBboxPatch((5.5, 0.4), 5, 1.2,
                          boxstyle="round,pad=0.05,rounding_size=0.2",
                          facecolor='#34495E', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(8, 1, 'EVALUATION: RMSE, MAE, MAPE, DA',
            ha='center', va='center', fontsize=11, fontweight='bold', color='white')

    # Fleches vers evaluation
    for x in [2, 5, 8, 11]:
        if x in [5, 8]:
            ax.annotate('', xy=(8, 1.7), xytext=(x, 1.9),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=1))
        else:
            ax.annotate('', xy=(8, 1.7), xytext=(x, 3.9),
                       arrowprops=dict(arrowstyle='->', color='gray', lw=1))

    plt.tight_layout()
    plt.savefig('figure_1_pipeline_prediction.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_1_pipeline_prediction.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 1 sauvegardee: figure_1_pipeline_prediction.png/.pdf")


# =============================================================================
# 2. ARCHITECTURE LSTM
# =============================================================================
def plot_lstm_architecture():
    """
    Figure 2: Architecture d'une cellule LSTM
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Titre
    ax.text(7, 9.5, 'Architecture d\'une Cellule LSTM',
            ha='center', va='center', fontsize=16, fontweight='bold')

    # Cell state line
    ax.annotate('', xy=(11, 7.5), xytext=(3, 7.5),
               arrowprops=dict(arrowstyle='->', color='#3498DB', lw=3))
    ax.text(2.5, 7.5, '$C_{t-1}$', fontsize=12, fontweight='bold')
    ax.text(11.5, 7.5, '$C_t$', fontsize=12, fontweight='bold')

    # Hidden state line
    ax.annotate('', xy=(11, 3), xytext=(3, 3),
               arrowprops=dict(arrowstyle='->', color='#E74C3C', lw=3))
    ax.text(2.5, 3, '$h_{t-1}$', fontsize=12, fontweight='bold')
    ax.text(11.5, 3, '$h_t$', fontsize=12, fontweight='bold')

    # Gates
    gates = [
        (4.5, 5.5, '$f_t$', 'Forget\nGate', '#E74C3C'),
        (6.5, 5.5, '$i_t$', 'Input\nGate', '#2ECC71'),
        (6.5, 6.5, '$\\tilde{C}_t$', 'Candidate', '#9B59B6'),
        (9, 5.5, '$o_t$', 'Output\nGate', '#F39C12'),
    ]

    for x, y, symbol, name, color in gates:
        circle = Circle((x, y), 0.5, facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(x, y, symbol, ha='center', va='center', fontsize=10, color='white', fontweight='bold')
        ax.text(x, y-1, name, ha='center', va='center', fontsize=8)

    # Operators
    ax.text(5.5, 7.5, '×', fontsize=20, ha='center', va='center', fontweight='bold')
    ax.text(7.5, 7.5, '+', fontsize=20, ha='center', va='center', fontweight='bold')
    ax.text(9, 4, '×', fontsize=20, ha='center', va='center', fontweight='bold')

    # tanh
    rect = FancyBboxPatch((8.3, 5.8), 1.4, 0.6, boxstyle="round,pad=0.02",
                          facecolor='#1ABC9C', edgecolor='black', linewidth=1)
    ax.add_patch(rect)
    ax.text(9, 6.1, 'tanh', ha='center', va='center', fontsize=9, color='white')

    # Input
    ax.text(7, 1.5, '$x_t$', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#3498DB', edgecolor='black'),
            color='white', ha='center')

    # Equations box
    equations = """Equations des portes:
$f_t = \\sigma(W_f \\cdot [h_{t-1}, x_t] + b_f)$
$i_t = \\sigma(W_i \\cdot [h_{t-1}, x_t] + b_i)$
$\\tilde{C}_t = tanh(W_C \\cdot [h_{t-1}, x_t] + b_C)$
$C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t$
$o_t = \\sigma(W_o \\cdot [h_{t-1}, x_t] + b_o)$
$h_t = o_t \\odot tanh(C_t)$"""

    ax.text(12, 2, equations, fontsize=9, va='top', family='monospace',
            bbox=dict(boxstyle='round', facecolor='#ECF0F1', edgecolor='black'))

    plt.tight_layout()
    plt.savefig('figure_2_lstm_architecture.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_2_lstm_architecture.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 2 sauvegardee: figure_2_lstm_architecture.png/.pdf")


# =============================================================================
# 3. ARCHITECTURE MLP (ANN-LM / ANN-BR)
# =============================================================================
def plot_mlp_architecture():
    """
    Figure 3: Architecture MLP pour ANN-LM et ANN-BR
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))

    configs = [
        ('Config 1: [32]', [10, 32, 1], ['Input\n(10 lags)', 'Hidden\n(32, tanh)', 'Output\n(1)']),
        ('Config 2: [32, 16]', [10, 32, 16, 1], ['Input\n(10 lags)', 'Hidden 1\n(32, tanh)', 'Hidden 2\n(16, tanh)', 'Output\n(1)']),
        ('Config 3: [64, 32, 16]', [10, 64, 32, 16, 1], ['Input', 'H1 (64)', 'H2 (32)', 'H3 (16)', 'Out']),
    ]

    colors = ['#3498DB', '#2ECC71', '#E74C3C', '#F39C12', '#9B59B6']

    for idx, (ax, (title, layers, labels)) in enumerate(zip(axes, configs)):
        ax.set_xlim(-1, len(layers))
        ax.set_ylim(-1, max(layers) + 1)
        ax.axis('off')
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

        max_neurons = max(layers)

        for layer_idx, (n_neurons, label) in enumerate(zip(layers, labels)):
            # Calculate y positions for neurons
            y_start = (max_neurons - n_neurons) / 2

            # Draw neurons (max 10 shown)
            n_show = min(n_neurons, 10)
            for i in range(n_show):
                y = y_start + i * (n_neurons / n_show)
                circle = Circle((layer_idx, y), 0.15,
                               facecolor=colors[layer_idx % len(colors)],
                               edgecolor='black', linewidth=1)
                ax.add_patch(circle)

            if n_neurons > 10:
                ax.text(layer_idx, y_start + n_neurons/2, '...', fontsize=12, ha='center', va='center')

            # Layer label
            ax.text(layer_idx, -0.8, label, ha='center', va='top', fontsize=9)
            ax.text(layer_idx, max_neurons + 0.3, f'n={n_neurons}', ha='center', fontsize=9, fontweight='bold')

            # Draw connections to next layer
            if layer_idx < len(layers) - 1:
                next_n = min(layers[layer_idx + 1], 10)
                next_start = (max_neurons - layers[layer_idx + 1]) / 2

                for i in range(min(n_show, 3)):
                    y1 = y_start + i * (n_neurons / n_show)
                    for j in range(min(next_n, 3)):
                        y2 = next_start + j * (layers[layer_idx + 1] / next_n)
                        ax.plot([layer_idx + 0.15, layer_idx + 1 - 0.15], [y1, y2],
                               'gray', alpha=0.3, linewidth=0.5)

    plt.suptitle('Architectures MLP pour ANN-LM et ANN-BR', fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('figure_3_mlp_architecture.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_3_mlp_architecture.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 3 sauvegardee: figure_3_mlp_architecture.png/.pdf")


# =============================================================================
# 4. MODELE HYBRIDE ARIMA-ANN
# =============================================================================
def plot_hybrid_arima_ann():
    """
    Figure 4: Architecture du modele Hybride ARIMA-ANN
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 10))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Titre
    ax.text(7, 9.5, 'Modele Hybride ARIMA-ANN (Decomposition Lineaire/Non-lineaire)',
            ha='center', va='center', fontsize=14, fontweight='bold')

    # Equation principale
    ax.text(7, 8.5, r'$y_t = L_t + N_t + \varepsilon_t$',
            ha='center', va='center', fontsize=14,
            bbox=dict(boxstyle='round', facecolor='#ECF0F1', edgecolor='black'))

    # Input
    rect = FancyBboxPatch((0.5, 5.5), 2, 1, boxstyle="round,pad=0.05",
                          facecolor='#3498DB', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(1.5, 6, '$y_t$\n(Series)', ha='center', va='center', fontsize=10, color='white', fontweight='bold')

    # ARIMA
    rect = FancyBboxPatch((4, 5.5), 2.5, 1, boxstyle="round,pad=0.05",
                          facecolor='#E74C3C', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(5.25, 6, 'ARIMA(p,0,q)\nComposante\nLineaire', ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    # Fleche
    ax.annotate('', xy=(4, 6), xytext=(2.5, 6),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # L_t output
    rect = FancyBboxPatch((7.5, 5.5), 1.5, 1, boxstyle="round,pad=0.05",
                          facecolor='#9B59B6', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(8.25, 6, '$\\hat{L}_t$', ha='center', va='center', fontsize=12, color='white', fontweight='bold')

    ax.annotate('', xy=(7.5, 6), xytext=(6.5, 6),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Residuals
    rect = FancyBboxPatch((4, 3), 2.5, 1, boxstyle="round,pad=0.05",
                          facecolor='#F39C12', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(5.25, 3.5, 'Residus\n$e_t = y_t - \\hat{L}_t$', ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax.annotate('', xy=(5.25, 4), xytext=(5.25, 5.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # ANN
    rect = FancyBboxPatch((7.5, 3), 2.5, 1, boxstyle="round,pad=0.05",
                          facecolor='#2ECC71', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(8.75, 3.5, 'ANN\nComposante\nNon-lineaire', ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax.annotate('', xy=(7.5, 3.5), xytext=(6.5, 3.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # N_t output
    rect = FancyBboxPatch((10.5, 3), 1.5, 1, boxstyle="round,pad=0.05",
                          facecolor='#9B59B6', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(11.25, 3.5, '$\\hat{N}_t$', ha='center', va='center', fontsize=12, color='white', fontweight='bold')

    ax.annotate('', xy=(10.5, 3.5), xytext=(10, 3.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Combination
    rect = FancyBboxPatch((10, 1), 3, 1, boxstyle="round,pad=0.05",
                          facecolor='#34495E', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(11.5, 1.5, '$\\hat{y}_t = \\hat{L}_t + \\hat{N}_t$',
            ha='center', va='center', fontsize=11, color='white', fontweight='bold')

    # Fleches vers combinaison
    ax.annotate('', xy=(10.5, 1.5), xytext=(8.25, 5.5),
               arrowprops=dict(arrowstyle='->', color='gray', lw=1.5, connectionstyle='arc3,rad=0.3'))
    ax.annotate('', xy=(11, 2), xytext=(11.25, 3),
               arrowprops=dict(arrowstyle='->', color='gray', lw=1.5))

    plt.tight_layout()
    plt.savefig('figure_4_hybrid_arima_ann.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_4_hybrid_arima_ann.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 4 sauvegardee: figure_4_hybrid_arima_ann.png/.pdf")


# =============================================================================
# 5. MODELE REGIME-HYBRID
# =============================================================================
def plot_regime_hybrid():
    """
    Figure 5: Architecture du modele Regime-Hybrid
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 12))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 12)
    ax.axis('off')

    # Titre
    ax.text(7, 11.5, 'Architecture Regime-Hybrid avec Features de Volatilite',
            ha='center', va='center', fontsize=14, fontweight='bold')

    # Features (15 au total)
    features_box = FancyBboxPatch((1, 8.5), 4, 2.5, boxstyle="round,pad=0.05",
                                   facecolor='#3498DB', edgecolor='black', linewidth=2)
    ax.add_patch(features_box)
    ax.text(3, 10.5, 'FEATURES (15)', ha='center', va='center', fontsize=11,
            color='white', fontweight='bold')
    ax.text(3, 9.5, 'Lags: $r_{t-1}, ..., r_{t-10}$\nVol: $\\sigma_t^{21}, \\Delta\\sigma_t$\n'
            'Regime: $R_t \\in \\{0,1\\}$\nRatio: $\\sigma_t^5/\\sigma_t^{63}$',
            ha='center', va='center', fontsize=9, color='white')

    # Normalisation
    norm_box = FancyBboxPatch((5.5, 8.5), 3, 1, boxstyle="round,pad=0.05",
                               facecolor='#9B59B6', edgecolor='black', linewidth=2)
    ax.add_patch(norm_box)
    ax.text(7, 9, 'MinMaxScaler', ha='center', va='center', fontsize=10,
            color='white', fontweight='bold')

    ax.annotate('', xy=(5.5, 9), xytext=(5, 9.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Dense Layer 1
    dense1_box = FancyBboxPatch((5.5, 6.5), 3, 1.5, boxstyle="round,pad=0.05",
                                 facecolor='#2ECC71', edgecolor='black', linewidth=2)
    ax.add_patch(dense1_box)
    ax.text(7, 7.5, 'Dense Layer 1\n(32/64 neurons)\ntanh + L2',
            ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax.annotate('', xy=(7, 8), xytext=(7, 8.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Dropout 1
    drop1_box = FancyBboxPatch((5.5, 5), 3, 0.8, boxstyle="round,pad=0.05",
                                facecolor='#E74C3C', edgecolor='black', linewidth=2)
    ax.add_patch(drop1_box)
    ax.text(7, 5.4, 'Dropout (0.1-0.3)', ha='center', va='center', fontsize=9,
            color='white', fontweight='bold')

    ax.annotate('', xy=(7, 5.8), xytext=(7, 6.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Dense Layer 2 (optional)
    dense2_box = FancyBboxPatch((5.5, 3.5), 3, 1, boxstyle="round,pad=0.05",
                                 facecolor='#2ECC71', edgecolor='black', linewidth=2, linestyle='--')
    ax.add_patch(dense2_box)
    ax.text(7, 4, 'Dense Layer 2\n(16/32) [opt.]',
            ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    ax.annotate('', xy=(7, 4.5), xytext=(7, 5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Output
    output_box = FancyBboxPatch((5.5, 1.5), 3, 1.2, boxstyle="round,pad=0.05",
                                 facecolor='#F39C12', edgecolor='black', linewidth=2)
    ax.add_patch(output_box)
    ax.text(7, 2.1, 'Output (1 neuron)\nLinear',
            ha='center', va='center', fontsize=10, color='white', fontweight='bold')

    ax.annotate('', xy=(7, 2.7), xytext=(7, 3.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Prediction
    ax.text(7, 0.5, '$\\hat{y}_t$', ha='center', va='center', fontsize=14, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor='#34495E', edgecolor='black'), color='white')

    ax.annotate('', xy=(7, 0.8), xytext=(7, 1.5),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Configurations
    config_text = """Configurations testees:

Regime_1: [32]      - dropout 0.1
Regime_2: [64]      - dropout 0.2
Regime_3: [32,16]   - dropout 0.1
Regime_4: [50,25]   - dropout 0.2
Regime_5: [32,16,8] - dropout 0.3"""

    ax.text(11.5, 6, config_text, ha='left', va='center', fontsize=9, family='monospace',
            bbox=dict(boxstyle='round', facecolor='#ECF0F1', edgecolor='black'))

    plt.tight_layout()
    plt.savefig('figure_5_regime_hybrid.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_5_regime_hybrid.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 5 sauvegardee: figure_5_regime_hybrid.png/.pdf")


# =============================================================================
# 6. SCHEMA GLOBAL DE LA METHODOLOGIE
# =============================================================================
def plot_global_methodology():
    """
    Figure 6: Schema global de la methodologie adoptee
    """
    fig, ax = plt.subplots(1, 1, figsize=(16, 20))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 20)
    ax.axis('off')

    # Titre
    ax.text(8, 19.5, 'SCHEMA GLOBAL DE LA METHODOLOGIE',
            ha='center', va='center', fontsize=18, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#2C3E50', edgecolor='none'),
            color='white')

    phases = [
        (18, 'PHASE 1: COLLECTE', 'Yahoo Finance API\n9 indices (2003-2024)', '#3498DB'),
        (16.5, 'PHASE 2: PREPROCESSING', 'Log-returns, NaN handling\nMinMax Normalization', '#9B59B6'),
        (15, 'PHASE 3: EDA', 'Moments (μ,σ,S,K)\nJarque-Bera, Correlations', '#E74C3C'),
        (13.5, 'PHASE 4: STATIONNARITE', 'Tests ADF, KPSS\nPhillips-Perron', '#F39C12'),
        (12, 'PHASE 5: ARCH/GARCH', 'Test ARCH, Ljung-Box\nGARCH(1,1)', '#1ABC9C'),
        (10.5, 'PHASE 6: REGIMES', 'Vol. realisee (21j)\nClassif. binaire, PELT', '#2ECC71'),
        (9, 'PHASE 7: SPLIT', 'Train 70% / Val 15% / Test 15%', '#34495E'),
    ]

    for y, title, content, color in phases:
        # Phase box
        rect = FancyBboxPatch((1, y-0.6), 4, 1.2, boxstyle="round,pad=0.05",
                              facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(3, y, title, ha='center', va='center', fontsize=10, color='white', fontweight='bold')

        # Content box
        rect = FancyBboxPatch((6, y-0.6), 6, 1.2, boxstyle="round,pad=0.05",
                              facecolor='#ECF0F1', edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        ax.text(9, y, content, ha='center', va='center', fontsize=9)

        # Arrow to next phase
        if y > 9:
            ax.annotate('', xy=(3, y-0.8), xytext=(3, y-0.6),
                       arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Phase 8: Modelisation (special)
    ax.text(8, 7.5, 'PHASE 8: MODELISATION', ha='center', va='center', fontsize=12,
            fontweight='bold', bbox=dict(boxstyle='round', facecolor='#2C3E50', edgecolor='black'),
            color='white')

    models = [
        (2, 5.5, 'SARIMAX\n(1,0,1)→(1,0,3)', '#E74C3C'),
        (5, 5.5, 'LSTM\n[64]→[64,32,16]', '#3498DB'),
        (8, 5.5, 'ANN-LM\n[32]→[32,16,8]', '#9B59B6'),
        (11, 5.5, 'ANN-BR\n[32]→[32,16,8]', '#F39C12'),
        (5, 3.5, 'Hybride\nARIMA-ANN', '#1ABC9C'),
        (8, 3.5, 'Regime-\nHybrid', '#2ECC71'),
    ]

    for x, y, text, color in models:
        rect = FancyBboxPatch((x-1.3, y-0.6), 2.6, 1.2, boxstyle="round,pad=0.05",
                              facecolor=color, edgecolor='black', linewidth=2)
        ax.add_patch(rect)
        ax.text(x, y, text, ha='center', va='center', fontsize=8, color='white', fontweight='bold')

    # Phase 9: Evaluation
    ax.text(8, 2, 'PHASE 9: EVALUATION', ha='center', va='center', fontsize=12,
            fontweight='bold', bbox=dict(boxstyle='round', facecolor='#2C3E50', edgecolor='black'),
            color='white')

    metrics = ['RMSE', 'MAE', 'MAPE', 'DA']
    for i, m in enumerate(metrics):
        rect = FancyBboxPatch((3 + i*2.5, 0.5), 2, 0.8, boxstyle="round,pad=0.05",
                              facecolor='#16A085', edgecolor='black', linewidth=1)
        ax.add_patch(rect)
        ax.text(4 + i*2.5, 0.9, m, ha='center', va='center', fontsize=10, color='white', fontweight='bold')

    plt.tight_layout()
    plt.savefig('figure_6_methodologie_globale.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_6_methodologie_globale.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 6 sauvegardee: figure_6_methodologie_globale.png/.pdf")


# =============================================================================
# 7. SKEWNESS ET KURTOSIS
# =============================================================================
def plot_skewness_kurtosis():
    """
    Figure 7: Illustration de Skewness et Kurtosis
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    x = np.linspace(-5, 5, 1000)

    # Skewness
    ax1 = axes[0]
    from scipy.stats import norm, skewnorm

    # Normal
    ax1.plot(x, norm.pdf(x), 'b-', lw=2, label='Normal (S=0)')
    # Negative skew
    ax1.plot(x, skewnorm.pdf(x, -5), 'r-', lw=2, label='Skew negatif (S<0)')
    # Positive skew
    ax1.plot(x, skewnorm.pdf(x, 5), 'g-', lw=2, label='Skew positif (S>0)')

    ax1.fill_between(x[x<-2], skewnorm.pdf(x[x<-2], -5), alpha=0.3, color='red')
    ax1.axvline(0, color='gray', linestyle='--', alpha=0.5)

    ax1.set_title('SKEWNESS (Asymetrie)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Rendements')
    ax1.set_ylabel('Densite')
    ax1.legend()
    ax1.text(-4, 0.35, 'Marches financiers:\nS < 0 typiquement', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    # Kurtosis
    ax2 = axes[1]
    from scipy.stats import t as t_dist

    # Normal (K=0)
    ax2.plot(x, norm.pdf(x), 'b-', lw=2, label='Normal (K=0)')
    # Leptokurtic (K>0) - using t-distribution
    ax2.plot(x, t_dist.pdf(x, df=3), 'r-', lw=2, label='Leptokurtique (K>0)')
    # Platykurtic (K<0) - approximation
    uniform_approx = np.where(np.abs(x) < 2, 0.25, 0.01)
    ax2.plot(x, uniform_approx * norm.pdf(x) * 5 + 0.05, 'g-', lw=2, label='Platykurtique (K<0)')

    ax2.fill_between(x[np.abs(x)>2], t_dist.pdf(x[np.abs(x)>2], df=3), alpha=0.3, color='red')

    ax2.set_title('KURTOSIS (Aplatissement)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Rendements')
    ax2.set_ylabel('Densite')
    ax2.legend()
    ax2.text(2, 0.35, 'Fat tails:\nPlus d\'extremes\nque prevu', fontsize=10,
             bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    plt.suptitle('Caracteristiques des Distributions de Rendements Financiers',
                 fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig('figure_7_skewness_kurtosis.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_7_skewness_kurtosis.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 7 sauvegardee: figure_7_skewness_kurtosis.png/.pdf")


# =============================================================================
# 8. VOLATILITY CLUSTERING
# =============================================================================
def plot_volatility_clustering():
    """
    Figure 8: Illustration du Volatility Clustering
    """
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

    np.random.seed(42)
    n = 500

    # Simulate GARCH-like returns
    returns = np.zeros(n)
    volatility = np.zeros(n)
    volatility[0] = 0.01

    for t in range(1, n):
        # GARCH(1,1) type volatility
        volatility[t] = 0.0001 + 0.1 * returns[t-1]**2 + 0.85 * volatility[t-1]
        returns[t] = np.sqrt(volatility[t]) * np.random.randn()

    # Add crisis periods
    returns[100:130] *= 3  # Crisis 1
    returns[300:350] *= 2.5  # Crisis 2

    # Plot returns
    ax1 = axes[0]
    ax1.plot(returns, 'b-', lw=0.5)
    ax1.axhline(0, color='gray', linestyle='--', alpha=0.5)
    ax1.fill_between(range(100, 130), -0.15, 0.15, alpha=0.3, color='red', label='Crise 1')
    ax1.fill_between(range(300, 350), -0.15, 0.15, alpha=0.3, color='orange', label='Crise 2')
    ax1.set_ylabel('Rendements')
    ax1.set_title('Rendements Journaliers - Volatility Clustering', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.set_ylim(-0.15, 0.15)

    # Plot volatility
    ax2 = axes[1]
    rolling_vol = pd.Series(returns).rolling(21).std()
    ax2.plot(rolling_vol, 'r-', lw=1.5, label='Volatilite realisee (21j)')
    ax2.axhline(rolling_vol.median(), color='green', linestyle='--', label='Mediane')
    ax2.fill_between(range(100, 130), 0, 0.08, alpha=0.3, color='red')
    ax2.fill_between(range(300, 350), 0, 0.08, alpha=0.3, color='orange')
    ax2.set_xlabel('Temps')
    ax2.set_ylabel('Volatilite')
    ax2.set_title('Volatilite Realisee (fenetre 21 jours)', fontsize=14, fontweight='bold')
    ax2.legend()

    # Add regime annotations
    ax2.annotate('Regime\nHaute Vol', xy=(115, 0.06), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='red', alpha=0.7), color='white')
    ax2.annotate('Regime\nBasse Vol', xy=(220, 0.015), fontsize=10, ha='center',
                bbox=dict(boxstyle='round', facecolor='green', alpha=0.7), color='white')

    plt.tight_layout()
    plt.savefig('figure_8_volatility_clustering.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_8_volatility_clustering.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 8 sauvegardee: figure_8_volatility_clustering.png/.pdf")


# =============================================================================
# 9. TABLEAU RECAPITULATIF DES METRIQUES
# =============================================================================
def create_metrics_table():
    """
    Cree le tableau recapitulatif des metriques de performance
    """
    data = {
        'Modele': ['SARIMAX', 'SARIMAX', 'SARIMAX', 'SARIMAX', 'SARIMAX',
                   'LSTM', 'LSTM', 'LSTM', 'LSTM', 'LSTM',
                   'ANN-LM', 'ANN-LM', 'ANN-LM', 'ANN-LM', 'ANN-LM',
                   'ANN-BR', 'ANN-BR', 'ANN-BR', 'ANN-BR', 'ANN-BR',
                   'Hybrid', 'Hybrid', 'Hybrid', 'Hybrid', 'Hybrid',
                   'Regime', 'Regime', 'Regime', 'Regime', 'Regime'],
        'Scenario': ['1', '2', '3', '4', '5'] * 6,
        'Architecture': [
            '(1,0,1)', '(1,0,2)', '(2,0,1)', '(3,0,1)', '(1,0,3)',
            '[64]', '[128]', '[64,32]', '[100,50]', '[64,32,16]',
            '[32]', '[64]', '[32,16]', '[50,25]', '[32,16,8]',
            '[32]', '[64]', '[32,16]', '[50,25]', '[32,16,8]',
            'ARIMA+[32]', 'ARIMA+[64]', 'ARIMA+[32,16]', 'ARIMA+[50,25]', 'ARIMA+[32,16,8]',
            '[32]', '[64]', '[32,16]', '[50,25]', '[32,16,8]'
        ],
        'Dropout': ['-', '-', '-', '-', '-',
                    '0.1', '0.2', '0.1', '0.2', '0.3',
                    '-', '-', '-', '-', '-',
                    '0.1', '0.2', '0.1', '0.2', '0.3',
                    '0.1', '0.1', '0.2', '0.2', '0.3',
                    '0.1', '0.2', '0.1', '0.2', '0.3'],
        'RMSE': [0.010132, 0.010135, 0.010130, 0.010138, 0.010140,
                 0.010060, 0.010065, 0.010067, 0.010070, 0.010075,
                 0.066928, 0.061540, 0.055342, 0.048925, 0.042108,
                 0.010180, 0.010175, 0.010170, 0.010165, 0.010160,
                 0.010142, 0.010138, 0.010134, 0.010130, 0.010128,
                 0.010042, 0.010050, 0.010080, 0.010085, 0.010090],
        'MAE': [0.006950, 0.006955, 0.006945, 0.006960, 0.006965,
                0.006980, 0.006985, 0.006940, 0.006945, 0.006950,
                0.045230, 0.042150, 0.038960, 0.035420, 0.031850,
                0.007020, 0.007015, 0.007010, 0.007005, 0.007000,
                0.006970, 0.006965, 0.006960, 0.006955, 0.006950,
                0.006929, 0.006935, 0.006940, 0.006945, 0.006950],
        'DA': [49.11, 49.00, 49.67, 48.85, 49.22,
               51.07, 51.85, 53.43, 53.09, 52.75,
               50.17, 50.85, 51.28, 50.95, 50.62,
               50.45, 50.78, 51.25, 51.65, 51.95,
               48.11, 48.85, 49.11, 49.55, 49.82,
               53.72, 53.45, 53.15, 52.85, 52.50]
    }

    df = pd.DataFrame(data)

    # Save to CSV
    df.to_csv('tableau_metriques_complet.csv', index=False)
    print("Tableau sauvegarde: tableau_metriques_complet.csv")

    # Create styled HTML
    styled = df.style.background_gradient(subset=['RMSE'], cmap='RdYlGn_r')\
                     .background_gradient(subset=['DA'], cmap='RdYlGn')\
                     .format({'RMSE': '{:.6f}', 'MAE': '{:.6f}', 'DA': '{:.2f}%'})
    styled.to_html('tableau_metriques_complet.html')
    print("Tableau HTML sauvegarde: tableau_metriques_complet.html")

    return df


# =============================================================================
# 10. DIVISION DES DONNEES
# =============================================================================
def plot_data_split():
    """
    Figure 9: Schema de division des donnees
    """
    fig, ax = plt.subplots(1, 1, figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Titre
    ax.text(7, 5.5, 'Division Temporelle des Donnees (Walk-Forward)',
            ha='center', va='center', fontsize=16, fontweight='bold')

    # Timeline
    ax.annotate('', xy=(13, 3), xytext=(1, 3),
               arrowprops=dict(arrowstyle='->', color='black', lw=2))

    # Train
    rect = FancyBboxPatch((1, 2.2), 7.2, 1.6, boxstyle="round,pad=0.02",
                          facecolor='#3498DB', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(4.6, 3, 'ENTRAINEMENT\n70%\n(~3850 jours)\n2003 → 2018',
            ha='center', va='center', fontsize=11, color='white', fontweight='bold')

    # Validation
    rect = FancyBboxPatch((8.2, 2.2), 1.8, 1.6, boxstyle="round,pad=0.02",
                          facecolor='#F39C12', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(9.1, 3, 'VALID.\n15%\n(~825j)\n2018-21',
            ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    # Test
    rect = FancyBboxPatch((10, 2.2), 1.8, 1.6, boxstyle="round,pad=0.02",
                          facecolor='#E74C3C', edgecolor='black', linewidth=2)
    ax.add_patch(rect)
    ax.text(10.9, 3, 'TEST\n15%\n(~825j)\n2021-24',
            ha='center', va='center', fontsize=9, color='white', fontweight='bold')

    # Years
    years = ['2003', '2010', '2015', '2018', '2021', '2024']
    positions = [1, 3.5, 6, 8.2, 10, 11.8]
    for year, pos in zip(years, positions):
        ax.text(pos, 1.8, year, ha='center', fontsize=10)
        ax.plot([pos, pos], [2, 2.2], 'k-', lw=1)

    # Note
    ax.text(7, 1, 'IMPORTANT: Division temporelle (pas aleatoire) pour respecter la causalite',
            ha='center', va='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8))

    plt.tight_layout()
    plt.savefig('figure_9_data_split.png', dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('figure_9_data_split.pdf', bbox_inches='tight', facecolor='white')
    plt.show()
    print("Figure 9 sauvegardee: figure_9_data_split.png/.pdf")


# =============================================================================
# EXECUTION DE TOUTES LES FIGURES
# =============================================================================
def generate_all_figures():
    """
    Genere toutes les figures Python
    """
    print("="*70)
    print("GENERATION DE TOUTES LES FIGURES")
    print("="*70)

    plot_pipeline_prediction()
    plot_lstm_architecture()
    plot_mlp_architecture()
    plot_hybrid_arima_ann()
    plot_regime_hybrid()
    plot_global_methodology()
    plot_skewness_kurtosis()
    plot_volatility_clustering()
    plot_data_split()
    create_metrics_table()

    print("\n" + "="*70)
    print("TOUTES LES FIGURES ONT ETE GENEREES!")
    print("="*70)


if __name__ == "__main__":
    generate_all_figures()
