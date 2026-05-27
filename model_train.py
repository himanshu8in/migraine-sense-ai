import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout

df = pd.read_csv("cleaned_migraine_dataset.csv")
X = df.drop('MigraineLabel', axis=1)
y = df['MigraineLabel']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
models = {
    'Logistic Regression': LogisticRegression(),

    'Random Forest': RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        random_state=42
    ),

    'SVM': SVC(
        probability=True,
        kernel='rbf'
    ),

    'KNN': KNeighborsClassifier(
        n_neighbors=5
    ),

    'XGBoost': XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss'
    ),

    'LightGBM': LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6
    ),

    'CatBoost': CatBoostClassifier(
        iterations=300,
        learning_rate=0.05,
        depth=6,
        verbose=0
    )
}

results = []

for name, model in models.items():

    print(f"Training {name}...")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:,1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    results.append([
        name,
        accuracy,
        precision,
        recall,
        f1,
        roc_auc
    ])

    print(classification_report(y_test, y_pred))
    results_df = pd.DataFrame(results, columns=[
    'Model',
    'Accuracy',
    'Precision',
    'Recall',
    'F1 Score',
    'ROC AUC'
])

results_df = results_df.sort_values(
    by='Accuracy',
    ascending=False
)

print(results_df)

plt.figure(figsize=(12,6))

sns.barplot(
    x='Accuracy',
    y='Model',
    data=results_df
)

plt.title("Model Accuracy Comparison")
plt.show()

best_model_name = results_df.iloc[0]['Model']

print("Best Model:", best_model_name)

best_model = models[best_model_name]

y_pred = best_model.predict(X_test)

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")

plt.show()

import joblib

joblib.dump(best_model, 'best_migraine_model.pkl')

loaded_model = joblib.load('best_migraine_model.pkl')

joblib.dump(scaler, "scaler.pkl")
feature_names = X.columns.tolist()
joblib.dump(feature_names, "feature_names.pkl")