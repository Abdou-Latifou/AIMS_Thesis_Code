"""
Configuration file for Stock Market Prediction Project
=======================================================
Master's Thesis: Predicting Prices of the US and G7 Stock Indices in Uncertain Times
AIMS - African Institute for Mathematical Sciences

This file contains all configuration parameters for reproducibility.
"""

import os
from datetime import datetime

# =============================================================================
# REPRODUCIBILITY SETTINGS
# =============================================================================
RANDOM_SEED = 42

# =============================================================================
# DATA COLLECTION PARAMETERS
# =============================================================================
START_DATE = "2003-01-01"
END_DATE = "2025-12-31"

# Stock indices tickers for Yahoo Finance
INDICES = {
    # USA
    "SP500": "^GSPC",
    "DowJones": "^DJI",
    "NASDAQ": "^IXIC",
    # G7 Countries
    "TSX": "^GSPTSE",       # Canada
    "FTSE100": "^FTSE",     # UK
    "DAX": "^GDAXI",        # Germany
    "CAC40": "^FCHI",       # France
    "FTSEMIB": "FTSEMIB.MI", # Italy
    "Nikkei225": "^N225"    # Japan
}

# Group indices by region
US_INDICES = ["SP500", "DowJones", "NASDAQ"]
G7_INDICES = ["TSX", "FTSE100", "DAX", "CAC40", "FTSEMIB", "Nikkei225"]
ALL_INDICES = US_INDICES + G7_INDICES

# =============================================================================
# DATA PATHS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIGURES_DIR = os.path.join(BASE_DIR, "figures")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create directories if they don't exist
for directory in [DATA_DIR, FIGURES_DIR, RESULTS_DIR, MODELS_DIR]:
    os.makedirs(directory, exist_ok=True)

# =============================================================================
# DATA PREPROCESSING PARAMETERS
# =============================================================================
# Outlier detection
OUTLIER_METHOD = "zscore"  # Options: "zscore", "iqr"
ZSCORE_THRESHOLD = 3.0
IQR_MULTIPLIER = 1.5

# Missing value handling
INTERPOLATION_METHOD = "linear"  # Options: "linear", "spline", "ffill"

# =============================================================================
# TRAIN/VALIDATION/TEST SPLIT
# =============================================================================
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# =============================================================================
# STATIONARITY TESTS
# =============================================================================
SIGNIFICANCE_LEVEL = 0.05

# =============================================================================
# ARIMA PARAMETERS
# =============================================================================
ARIMA_MAX_P = 5
ARIMA_MAX_D = 2
ARIMA_MAX_Q = 5

# =============================================================================
# LSTM PARAMETERS
# =============================================================================
LSTM_SEQUENCE_LENGTH = 60  # Number of time steps to look back
LSTM_UNITS = [50, 50]  # Units in each LSTM layer
LSTM_DROPOUT = 0.2
LSTM_EPOCHS = 100
LSTM_BATCH_SIZE = 32
LSTM_PATIENCE = 10  # Early stopping patience

# =============================================================================
# ANN PARAMETERS
# =============================================================================
ANN_HIDDEN_LAYERS = [64, 32, 16]  # Number of neurons in each hidden layer
ANN_ACTIVATION = "relu"  # Hidden layer activation
ANN_OUTPUT_ACTIVATION = "linear"  # Output layer activation
ANN_EPOCHS = 200
ANN_BATCH_SIZE = 32
ANN_PATIENCE = 15

# Levenberg-Marquardt specific
LM_MU_INITIAL = 0.001
LM_MU_INCREASE = 10
LM_MU_DECREASE = 0.1
LM_MAX_ITERATIONS = 1000
LM_TOLERANCE = 1e-7

# Bayesian Regularization specific
BR_ALPHA_INITIAL = 1.0
BR_BETA_INITIAL = 1.0

# =============================================================================
# GATELY METHOD PARAMETERS
# =============================================================================
GATELY_MAX_LAGS = 20
GATELY_SIGNIFICANCE = 0.05

# =============================================================================
# MARKOV SWITCHING PARAMETERS
# =============================================================================
MS_K_REGIMES = 2  # Number of regimes (bull/bear market)

# =============================================================================
# GARCH PARAMETERS
# =============================================================================
GARCH_P = 1
GARCH_Q = 1

# =============================================================================
# VISUALIZATION PARAMETERS
# =============================================================================
FIGURE_DPI = 300
FIGURE_FORMAT = "png"
FIGURE_SIZE = (12, 6)

# Color palette for indices
COLORS = {
    "SP500": "#1f77b4",
    "DowJones": "#ff7f0e",
    "NASDAQ": "#2ca02c",
    "TSX": "#d62728",
    "FTSE100": "#9467bd",
    "DAX": "#8c564b",
    "CAC40": "#e377c2",
    "FTSEMIB": "#7f7f7f",
    "Nikkei225": "#bcbd22"
}

# =============================================================================
# CRISIS PERIODS FOR ANALYSIS
# =============================================================================
CRISIS_PERIODS = {
    "Dot-com Bubble Aftermath": ("2003-01-01", "2003-12-31"),
    "Global Financial Crisis": ("2007-12-01", "2009-06-30"),
    "European Debt Crisis": ("2010-04-01", "2012-07-31"),
    "COVID-19 Pandemic": ("2020-02-01", "2020-06-30"),
    "Post-COVID Uncertainty": ("2022-01-01", "2022-12-31")
}

# =============================================================================
# LOGGING
# =============================================================================
LOG_LEVEL = "INFO"
LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
