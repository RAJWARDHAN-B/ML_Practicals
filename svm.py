import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
# Load dataset
data = pd.read_csv('bank_transactions_data_2.csv')

# Quick look at data
print(data.head())

# Handle categorical data (if present)
# Example: If 'Gender' or 'TransactionType' columns exist
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])

# Split into features (X) and target (y)
X = data.drop('Target', axis=1)   # Replace 'Target' with your actual target column name
y = data['Target']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Feature scaling
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
svm_linear = SVC(kernel='linear', random_state=0)
svm_linear.fit(X_train, y_train)

y_pred_linear = svm_linear.predict(X_test)
svm_poly = SVC(kernel='poly', degree=3, random_state=0)
svm_poly.fit(X_train, y_train)

y_pred_poly = svm_poly.predict(X_test)
# Linear Kernel Results
acc_linear = accuracy_score(y_test, y_pred_linear)
cm_linear = confusion_matrix(y_test, y_pred_linear)
report_linear = classification_report(y_test, y_pred_linear)

# Polynomial Kernel Results
acc_poly = accuracy_score(y_test, y_pred_poly)
cm_poly = confusion_matrix(y_test, y_pred_poly)
report_poly = classification_report(y_test, y_pred_poly)

print("🔹 Linear Kernel Accuracy:", acc_linear)
print("Confusion Matrix (Linear):\n", cm_linear)
print("\nClassification Report (Linear):\n", report_linear)

print("\n🔹 Polynomial Kernel Accuracy:", acc_poly)
print("Confusion Matrix (Polynomial):\n", cm_poly)
print("\nClassification Report (Polynomial):\n", report_poly)
print("=======================================")
print(f"Linear Kernel Accuracy     : {acc_linear*100:.2f}%")
print(f"Polynomial Kernel Accuracy : {acc_poly*100:.2f}%")
print("=======================================")

if acc_linear > acc_poly:
    print("✅ Linear kernel performed better.")
elif acc_poly > acc_linear:
    print("✅ Polynomial kernel performed better.")
else:
    print("⚖️ Both kernels performed equally well.")
