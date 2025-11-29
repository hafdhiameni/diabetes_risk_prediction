# This is a sample Python script.

# Press Maj+F10 to execute it or replace it with your code.
# Press Double Shift to search everywhere for classes, files, tool windows, actions, and settings.


def print_hi(name):
    # Use a breakpoint in the code line below to debug your script.
    print(f'Hi, {name}')  # Press Ctrl+F8 to toggle the breakpoint.


# Press the green button in the gutter to run the script.
if __name__ == '__main__':
    print_hi('PyCharm')

# See PyCharm help at https://www.jetbrains.com/help/pycharm/


# ============================================================
# 1. IMPORTS & LOADING DATA
# ============================================================

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Loading the dataset
df = pd.read_csv("C:\\Users\\ASUS\\Downloads\\archive (3)\\diabetes_012_health_indicators_BRFSS2015.csv")

print("\nDataset preview:")
print(df.head())

print("\nGeneral information:")
print(df.info())

print("\nDataset size:", df.shape)

# ============================================================
# 2. DESCRIPTIVE STATISTICS
# ============================================================

print("\nDescriptive statistics (numerical variables):")
print(df.describe())

# Target variable distribution
print("\nTarget variable distribution Diabetes_012:")
print(df['Diabetes_012'].value_counts(normalize=True) * 100)


# ============================================================
# 3. MISSING VALUES CHECK
# ============================================================

print("\nMissing values per column:")
print(df.isnull().sum())

# Checking outliers for BMI
print("\nBMI description:")
print(df['BMI'].describe())


# ============================================================
# 4. STATISTICAL ANALYSIS OF CATEGORICAL VARIABLES
# ============================================================

categorical_cols = [
    'HighBP', 'HighChol', 'CholCheck', 'Smoker',
    'Stroke', 'HeartDiseaseorAttack', 'PhysActivity', 'Fruits'
]

print("\n=== STATISTICAL ANALYSIS OF CATEGORICAL VARIABLES ===")
for col in categorical_cols:
    print(f"\n{col}:")
    print(df[col].value_counts(normalize=True) * 100)

# ============================================================
# 5. CROSS-TABULATION (TARGET vs FEATURES)
# ============================================================

print("\n=== CROSS-TABULATION: Diabetes_012 vs each variable ===")
for col in categorical_cols:
    print(f"\nRelationship between Diabetes_012 and {col}:")
    print(pd.crosstab(df[col], df['Diabetes_012'], normalize="index") * 100)


# ============================================================
# 6. DATA VISUALIZATION
# ============================================================

# ------------------------------------------------------------
# A. Distribution of the target variable Diabetes_012
# ------------------------------------------------------------

plt.figure(figsize=(7,4))
sns.countplot(x='Diabetes_012', data=df)
plt.title("Distribution of the target variable (Diabetes_012)")
plt.xlabel("0 = No Diabetes | 1 = Prediabetes | 2 = Diabetes")
plt.ylabel("Number of observations")
plt.show()


# ------------------------------------------------------------
# B. Histogram of BMI
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.histplot(df['BMI'], kde=True, bins=40)
plt.title("BMI Distribution")
plt.xlabel("BMI")
plt.ylabel("Frequency")
plt.show()


# ------------------------------------------------------------
# C. BMI Boxplot by Diabetes Status
# ------------------------------------------------------------

plt.figure(figsize=(8,5))
sns.boxplot(x='Diabetes_012', y='BMI', data=df)
plt.title("BMI by Diabetes Status")
plt.xlabel("Diabetes Class")
plt.ylabel("BMI")
plt.show()


# ------------------------------------------------------------
# D. Correlation Heatmap
# ------------------------------------------------------------

plt.figure(figsize=(14,10))
corr = df.corr()
sns.heatmap(corr, cmap="coolwarm", annot=False)
plt.title("Correlation Matrix")
plt.show()


# ------------------------------------------------------------
# E. Barplots of Binary Variables vs Diabetes
# ------------------------------------------------------------

binary_cols = [
    'HighBP', 'HighChol', 'CholCheck', 'Smoker',
    'Stroke', 'HeartDiseaseorAttack', 'PhysActivity',
    'Fruits', 'Veggies', 'DiffWalk'
]

for col in binary_cols:
    plt.figure(figsize=(7,4))
    sns.barplot(x=col, y="Diabetes_012", data=df, errorbar=None)
    plt.title(f"Average Diabetes Level by Variable: {col}")
    plt.xlabel(col)
    plt.ylabel("Average Diabetes_012")
    plt.show()


# ------------------------------------------------------------
# F. Distribution of Important Variables
# ------------------------------------------------------------

important_vars = ['GenHlth', 'Age', 'Income', 'Education']

for col in important_vars:
    plt.figure(figsize=(8,4))
    sns.countplot(x=col, data=df)
    plt.title(f"Distribution of {col}")
    plt.show()


# ------------------------------------------------------------
# G. Relationship Between Age and Diabetes
# ------------------------------------------------------------

plt.figure(figsize=(10,5))
sns.barplot(x='Age', y='Diabetes_012', data=df, errorbar=None)
plt.title("Relationship Between Age and Diabetes")
plt.xlabel("Age Group")
plt.ylabel("Average Diabetes Level")
plt.show()


df['Diabetes_binary'] = df['Diabetes_012'].replace({
    0: 0,
    1: 1,
    2: 1
})
X = df.drop(['Diabetes_012', 'Diabetes_binary'], axis=1)
y = df['Diabetes_binary']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

smote = SMOTE(random_state=42)
X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train_res, y_train_res)

y_pred = rf.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# ============================================================
# 7. MODEL VISUALIZATION & FEATURE IMPORTANCE
# ============================================================

from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

# ------------------------------------------------------------
# A. Confusion Matrix
# ------------------------------------------------------------
plt.figure(figsize=(6,5))
ConfusionMatrixDisplay.from_estimator(rf, X_test, y_test)
plt.title("Confusion Matrix - Random Forest")
plt.show()

# ------------------------------------------------------------
# B. ROC Curve
# ------------------------------------------------------------
y_proba = rf.predict_proba(X_test)[:, 1]
fpr, tpr, thresholds = roc_curve(y_test, y_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.title("ROC Curve - Random Forest")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.show()

# ------------------------------------------------------------
# C. Feature Importance
# ------------------------------------------------------------

importances = rf.feature_importances_
feat_names = X.columns

feat_imp_df = pd.DataFrame({
    "Feature": feat_names,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\n=== Top 15 Most Important Features ===")
print(feat_imp_df.head(15))

# ------------------------------------------------------------
# D. Plot Top 15 Feature Importances
# ------------------------------------------------------------

plt.figure(figsize=(10,6))
sns.barplot(
    x="Importance",
    y="Feature",
    data=feat_imp_df.head(15),
    palette="viridis"
)
plt.title("Top 15 Most Important Features - Random Forest")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

