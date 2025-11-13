# Import necessary libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Load dataset
data = pd.read_csv('advertising.csv')

# Display first few rows
print(data.head())

# Check for missing values
print("\nMissing values:\n", data.isnull().sum())

# Select variables
X = data[['Newspaper']]  # independent variable
y = data['Sales']        # dependent variable

# Create and fit the model
model = LinearRegression()
model.fit(X, y)

# Regression coefficients
intercept = model.intercept_
slope = model.coef_[0]

print(f"\nRegression Equation: Sales = {intercept:.2f} + {slope:.2f} * Newspaper")

# Predictions
y_pred = model.predict(X)

# Model evaluation
r2 = r2_score(y, y_pred)
mse = mean_squared_error(y, y_pred)
print(f"\nR² Score: {r2:.4f}")
print(f"Mean Squared Error: {mse:.4f}")

# Plot regression line
plt.figure(figsize=(8,6))
sns.scatterplot(x='Newspaper', y='Sales', data=data, color='blue', label='Actual Data')
plt.plot(data['Newspaper'], y_pred, color='red', label='Regression Line')
plt.xlabel('Newspaper Advertising Spend')
plt.ylabel('Sales')
plt.title('Simple Linear Regression: Newspaper vs Sales')
plt.legend()
plt.show()
