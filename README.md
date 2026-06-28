# 📉 Telecom Customer Churn Prediction — ML Pipeline

A complete end-to-end machine learning project that predicts customer churn for a telecom company using the IBM Telco Customer Churn dataset. Covers the full ML pipeline from EDA to ensemble modeling.

## 🤖 ML Pipeline

### Part 1 — Data Preprocessing & Feature Engineering
- One-Hot Encoding for categorical variables
- StandardScaler normalization for numerical features
- 80/20 stratified train-test split

### Part 2 — Baseline Model: Logistic Regression
- Trained and evaluated Logistic Regression
- Visualized top positive/negative feature coefficients (impact on churn)

### Part 3 — Decision Trees & Overfitting Analysis
- Unconstrained Decision Tree vs Pruned Decision Tree (max_depth=5)
- Overfitting analysis: generalization gap comparison
- Decision tree visualization

### Part 4 — Ensemble Learning
- **Bagging:** Random Forest (100 estimators)
- **Boosting:** XGBoost (binary:logistic, logloss)
- Feature importance comparison across models

### Part 5 — Model Evaluation
- Accuracy, Precision, Recall, F1 Score
- ROC Curves with AUC scores
- Confusion Matrix visualization

## 🛠️ Tech Stack
- Python, pandas, NumPy
- scikit-learn (Logistic Regression, Decision Tree, Random Forest)
- XGBoost
- Matplotlib, Seaborn

## 📁 Dataset
IBM Telco Customer Churn Dataset — 7,043 customer records, 21 features

## 🚀 How to Run
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn
jupyter notebook 23F-0781_23F-0567_DS_A05.ipynb
```
