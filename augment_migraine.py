import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import mutual_info_classif
from sklearn.feature_selection import RFE
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer

df = pd.read_csv("generated.csv")
# print(df.head())
# print(df.info())
# print(df.describe())

# #check missing values
# print(df.isnull().sum())

# #check duplicate rows
# print("Duplicate Rows: ", df.duplicated().sum())

#correlation
corr_matrix = df.corr()
plt.figure(figsize=(16,10))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm')
# plt.title("Correlatrion Heatmap")
# plt.show()

#correlaion with target
target_corr = corr_matrix['MigraineLabel'].sort_values(ascending=False)
# print(target_corr)

#finding Relevant features
threshold = 0.05
relevant_features = target_corr[abs(target_corr) > threshold].index.tolist()
# print("Relevant Features: ", relevant_features)

#Removing Irrelevant Features
irrelecant_col = [
    col for col in df.columns
    if col not in relevant_features
]

# print("Irrelevant_Columns: ",irrelecant_col)

#df = df[relevant_features]

X = df.drop('MigraineLabel', axis=1)
y = df['MigraineLabel']

rf = RandomForestClassifier(random_state=42)
rf.fit(X, y)

importance_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
})

importance_df = importance_df.sort_values(by='Importance', ascending=False)

# print(importance_df)

plt.figure(figsize=(12,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

# plt.title("Feature Importance")
# plt.show()

important_features = importance_df[
    importance_df['Importance'] > 0.02
]['Feature'].tolist()

important_features.append('MigraineLabel')

# print(important_features)

X = df.drop('MigraineLabel', axis=1)
y = df['MigraineLabel']

mi_scores = mutual_info_classif(X, y)

mi_df = pd.DataFrame({
    'Feature': X.columns,
    'MI Score': mi_scores
})

mi_df = mi_df.sort_values(by='MI Score', ascending=False)

# print(mi_df)

model = RandomForestClassifier(random_state=42)

rfe = RFE(model, n_features_to_select=8)

rfe.fit(X, y)

selected_features = X.columns[rfe.support_]

# print(selected_features)

plt.figure(figsize=(16,10))

for i, col in enumerate(df.select_dtypes(include=np.number).columns):
    plt.subplot(5,4,i+1)
    sns.boxplot(y=df[col])
    plt.title(col)

# plt.tight_layout()
# plt.show()

Q1 = df.quantile(0.25)
Q3 = df.quantile(0.75)

IQR = Q3 - Q1

clean_df = df[
    ~((df < (Q1 - 1.5 * IQR)) |
      (df > (Q3 + 1.5 * IQR))).any(axis=1)
]

# print(clean_df.shape)

clean_df.hist(figsize=(16,12))
# plt.tight_layout()
# plt.show()

X = clean_df.drop('MigraineLabel', axis=1)
y = clean_df['MigraineLabel']
X = clean_df.drop('MigraineLabel', axis=1)
y = clean_df['MigraineLabel']

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)

final_df = pd.DataFrame(X_scaled, columns=X.columns)

final_df['MigraineLabel'] = y.values

# print(final_df.head())

final_df.to_csv("cleaned_migraine_dataset.csv", index=False)