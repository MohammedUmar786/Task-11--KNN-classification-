# Task 11: K-Nearest Neighbors (KNN) Classification
# Dataset: Social Network Ads
# Tools: Python

# ============================================
# Step 1 - Import Required Libraries
# ============================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

# ============================================
# Step 2 - Load Dataset
# ============================================

df = pd.read_csv("Social_Network_Ads.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ============================================
# Step 3 - Select Features and Target
# ============================================

# Using Age and EstimatedSalary as features
X = df[['Age', 'EstimatedSalary']]

# Purchased column as target
y = df['Purchased']

# ============================================
# Step 4 - Train-Test Split
# ============================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ============================================
# Step 5 - Feature Scaling
# ============================================

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ============================================
# Step 6 - Elbow Method to Find Optimal K
# ============================================

error_rate = []

for i in range(1, 21):
    knn = KNeighborsClassifier(n_neighbors=i)
    knn.fit(X_train, y_train)
    pred_i = knn.predict(X_test)
    error_rate.append(np.mean(pred_i != y_test))

# Plot Elbow Graph
plt.figure(figsize=(10,6))
plt.plot(range(1,21), error_rate,
         color='blue',
         linestyle='dashed',
         marker='o',
         markerfacecolor='red',
         markersize=8)

plt.title('Elbow Method For Optimal K')
plt.xlabel('K Value')
plt.ylabel('Error Rate')
plt.show()

# ============================================
# Step 7 - Train KNN Model
# ============================================

# Choosing K = 5 (example from elbow method)
classifier = KNeighborsClassifier(
    n_neighbors=5,
    metric='minkowski',
    p=2
)

classifier.fit(X_train, y_train)

# ============================================
# Step 8 - Predictions
# ============================================

y_pred = classifier.predict(X_test)

# ============================================
# Step 9 - Evaluation
# ============================================

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Heatmap for Confusion Matrix
plt.figure(figsize=(6,5))
sns.heatmap(cm,
            annot=True,
            fmt='d',
            cmap='Blues')

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ============================================
# Step 10 - ROC Curve
# ============================================

# Probability predictions
y_prob = classifier.predict_proba(X_test)[:,1]

# ROC values
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

# AUC Score
auc_score = roc_auc_score(y_test, y_prob)

# Plot ROC Curve
plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f'AUC = {auc_score:.2f}')
plt.plot([0,1], [0,1], linestyle='--')

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.show()

print("\nROC-AUC Score:", auc_score)

# ============================================
# Step 11 - Sample Prediction
# ============================================

sample = [[30, 87000]]

sample_scaled = sc.transform(sample)

prediction = classifier.predict(sample_scaled)

print("\nSample Prediction:")
if prediction[0] == 1:
    print("Customer will PURCHASE the product.")
else:
    print("Customer will NOT PURCHASE the product.")# Task-11--KNN-classification-
