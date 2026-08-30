# 📊 ChurnIQ — Customer Churn Prediction & Retention Analytics

ChurnIQ is a machine learning-based customer churn prediction and retention analytics application designed to identify customers who are at risk of leaving a service.

The project combines **data analysis, machine learning, model evaluation, and an interactive Streamlit dashboard** to transform customer data into actionable retention insights.

---

## 🚀 Live Project

🔗 **GitHub Repository:**  
https://github.com/anmolchaudhary-2005/customer-churn-prediction

---

## 🎯 Project Objective

Customer churn is a major challenge for subscription-based businesses.

The goal of this project is to:

- Predict whether a customer is likely to churn
- Estimate the probability of churn
- Identify important factors influencing churn
- Analyze customer behavior
- Evaluate machine learning model performance
- Provide actionable customer retention recommendations

---

## ✨ Key Features

### 🔮 Customer Churn Prediction

Enter customer information and the application predicts:

- Churn / No Churn
- Churn probability
- Risk category

Risk categories:

- 🟢 Low Risk
- 🟡 Medium Risk
- 🔴 High Risk

---

### 📊 Executive Dashboard

The dashboard provides an overview of:

- Total customers
- Churned customers
- Overall churn rate
- Average customer tenure
- Churn distribution
- Churn by contract type

---

### 🤖 Machine Learning Model

The project uses **Logistic Regression** as the primary classification model.

The machine learning pipeline includes:

1. Data cleaning
2. Missing value handling
3. Numerical feature scaling
4. Categorical feature encoding
5. Train-test split
6. Logistic Regression training
7. Probability prediction
8. Model evaluation

---

### 📈 Model Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve

---

### 📌 Feature Importance

The application analyzes model coefficients to identify features that have a strong relationship with customer churn.

This helps answer questions such as:

- Which customer characteristics are associated with churn?
- Which services may influence churn?
- Which customer segments require attention?

---

### 💡 Retention Recommendations

Based on customer information and predicted risk, the application provides potential retention strategies.

Examples include:

- Encourage customers to move to longer contracts
- Review high monthly charges
- Improve technical support
- Offer additional security services
- Encourage automatic payment methods
- Focus on newer customers

---

## 🧠 Machine Learning Workflow

```text
Customer Dataset
       │
       ▼
Data Cleaning
       │
       ▼
Feature Selection
       │
       ▼
Train / Test Split
       │
       ▼
Preprocessing
 ┌───────────────┐
 │ Numerical     │ → Imputation → Scaling
 │ Features      │
 └───────────────┘
 ┌───────────────┐
 │ Categorical   │ → Imputation → One-Hot Encoding
 │ Features      │
 └───────────────┘
       │
       ▼
Logistic Regression
       │
       ▼
Churn Prediction
       │
       ▼
Risk Probability
       │
       ▼
Retention Recommendations
