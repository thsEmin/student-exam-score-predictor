# Heart Disease Risk Prediction

A machine learning solution for predicting heart disease risk from clinical patient data using Scikit-Learn and Imbalanced-Learn. This project focuses on handling class imbalance, expanding feature non-linearities via polynomial transformations, and optimizing probability thresholds to maximize clinical recall while controlling false positive rates.

## Features

- **Automated Data Pipeline**: Integrates median imputation, polynomial feature expansion, feature scaling, and SMOTE oversampling.
- **Polynomial Logistic Regression**: Uses polynomial features (`degree=2`) and elastic net / L2 regularization to capture non-linear relationships without switching to complex ensemble models.
- **Threshold Optimization**: Tunes prediction thresholds on cross-validation probabilities using Precision-Recall curves to optimize Class 1 F1-score and Recall.
- **Evaluation Metrics**: Complete support for ROC-AUC, Precision-Recall curves, and custom confusion matrix visualizations.

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── heart.csv             # Clinical dataset
└── src/
    └── model_pipeline.py     # End-to-end training and evaluation script