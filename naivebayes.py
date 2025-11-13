# Import required libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
df = pd.read_csv("NaiveBayes.csv")

# Display first few rows
print("Dataset Preview:\n", df.head())

# Check for missing values
print("\nMissing Values:\n", df.isnull().sum())

# Separate features and target variable
X = df[['Age', 'Salary']]
y = df['Purchased']

# Split into training and testing sets (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize Naïve Bayes model
model = GaussianNB()

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model performance
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Predict for a random new sample ---
sample = [[30, 87000]]  # Example: Age 30, Salary 87000
prediction = model.predict(sample)
print("\nPrediction for Age=30, Salary=87000 →", "Purchased" if prediction[0]==1 else "Not Purchased")




# Import necessary libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Define column names (since first 9 lines in the dataset are comments)
column_names = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

# Load dataset, skipping the first 9 descriptive rows
df = pd.read_csv("pima-indians-diabetes.csv", skiprows=9, names=column_names)

# Display dataset info
print("Dataset Preview:\n", df.head())

# Check for missing or invalid (zero) values in key columns
print("\nNumber of zero values in key columns:")
print((df[['Glucose', 'BloodPressure', 'BMI', 'Insulin']]==0).sum())

# Optionally replace zeros with median values (to avoid invalid entries)
cols_to_replace = ['Glucose', 'BloodPressure', 'BMI', 'Insulin']
for col in cols_to_replace:
    df[col] = df[col].replace(0, df[col].median())

# Split dataset into features (X) and target (y)
X = df.drop('Outcome', axis=1)
y = df['Outcome']

# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create Gaussian Naïve Bayes classifier
nb_model = GaussianNB()

# Train the model
nb_model.fit(X_train, y_train)

# Predict on test data
y_pred = nb_model.predict(X_test)

# Evaluate model performance
print("\nModel Evaluation Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# --- Test the model on a random sample ---
sample = X.sample(1, random_state=10)
print("\nRandom Sample:\n", sample)
prediction = nb_model.predict(sample)
print("\nPredicted Class:", "Diabetes" if prediction[0] == 1 else "No Diabetes")





import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score, classification_report
# Load dataset
dataset = pd.read_csv('Social_Network_Ads.csv')

# Encode categorical data (Gender)
le = LabelEncoder()
dataset['Gender'] = le.fit_transform(dataset['Gender'])  # Male=1, Female=0

# Select features and target
X = dataset[['Gender', 'Age', 'EstimatedSalary']]
y = dataset['Purchased']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

# Feature scaling (important for GaussianNB)
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)
classifier = GaussianNB()
classifier.fit(X_train, y_train)
y_pred = classifier.predict(X_test)
y_pred = classifier.predict(X_test)
cm = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred)

print("Confusion Matrix:\n", cm)
print("\nAccuracy:", accuracy)
print("\nClassification Report:\n", report)
