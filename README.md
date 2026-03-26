# 📊 Predicting Prices of the US and G7 Stock Indices in Uncertain Times

## Evidence from the Application of a Hybrid Neural Network

---

## 🎓 Master's Thesis – African Institute for Mathematical Sciences (AIMS Senegal)

This repository contains the full implementation of my Master’s thesis, focusing on **forecasting stock market closing prices** for the **US and G7 indices** in periods of economic uncertainty.

The project develops a **robust and unified prediction framework** combining:

* Econometric models
* Deep learning techniques
* Advanced neural network training algorithms
* Hybrid modeling strategies

---

## 📌 Research Motivation

Financial markets are highly volatile, especially during periods of **economic instability, inflation shocks, and geopolitical tensions**.

This work aims to investigate whether **hybrid neural network models** can improve predictive accuracy compared to traditional and standalone machine learning approaches.

---

## 🎯 Objectives

* Predict **one-step-ahead closing prices** of major stock indices
* Compare **statistical, machine learning, and hybrid models**
* Evaluate model robustness during **uncertain economic periods**
* Assess the added value of **advanced neural network training methods**

---

## 🧠 Models Implemented

### 📈 Statistical Model

* **ARIMA (AutoRegressive Integrated Moving Average)**

### 🤖 Deep Learning

* **LSTM (Long Short-Term Memory networks)**

### 🧮 Advanced Neural Networks

* Neural Networks trained using:

  * **Levenberg-Marquardt Algorithm**
  * **Bayesian Regularization**

### 🔀 Hybrid Models

* Combination of:

  * Statistical models + Neural Networks
  * Designed to improve performance during **market instability**

---

## ⚙️ Methodology

1. **Data Collection**

   * Historical stock price data for US and G7 indices

2. **Data Preprocessing**

   * Handling missing values
   * Normalization and scaling
   * Stationarity checks (for ARIMA)

3. **Model Development**

   * Training econometric and ML models independently
   * Designing hybrid architectures

4. **Forecasting Strategy**

   * **One-step-ahead prediction of closing prices**
   * Reconstruction of closing price series

5. **Evaluation Metrics**

   * RMSE (Root Mean Squared Error)
   * MAE (Mean Absolute Error)
   * DA (Directional Accuracy)

---

## 📊 Key Contributions

* ✅ Development of a **hybrid neural network framework** for financial prediction
* ✅ Comparative analysis between **ARIMA, LSTM, and advanced ANN models**
* ✅ Application to **US and G7 stock indices**
* ✅ Focus on **uncertain economic periods (post-COVID, inflation shocks)**
* ✅ Integration of **Levenberg-Marquardt and Bayesian Regularization**



## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/Abdou-Latifou/AIMS_Thesis_Code.git
cd AIMS_Thesis_Code
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Train models

```bash
python src/train.py
```

### Run predictions

```bash
python src/predict.py
```

### Launch app (if available)

```bash
python app/app.py
```

---

## 📈 Results Overview

* Hybrid models show improved robustness during **volatile periods**
* ANN models trained with **Bayesian Regularization** perform consistently well
* LSTM models capture temporal dependencies but do not always outperform simpler models
* ARIMA remains competitive for structured financial patterns

---

## 🛠️ Technologies Used

* Python
* Pandas, NumPy
* Scikit-learn
* TensorFlow / PyTorch
* Statsmodels
* Matplotlib

---

## 🔮 Future Work

* Multi-step forecasting
* Integration of macroeconomic indicators
* Transformer-based models for time series
* Real-time deployment for financial decision support

---

## 👤 Author

**Abdou-Latifou KEDJERI**
Master’s in Data Science
African Institute for Mathematical Sciences (AIMS Senegal)

---

## 🙏 Acknowledgements

* AIMS Senegal
* Academic supervisors
* Open-source community

---

## ⭐ Support

If you find this work useful, feel free to ⭐ the repository.

---
