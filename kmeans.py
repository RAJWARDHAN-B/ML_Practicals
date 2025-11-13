import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, StandardScaler
# Load dataset
data = pd.read_csv('Social_Network_Ads.csv')

# Display first few rows
print(data.head())
# Extract EstimatedSalary column
X = data[['EstimatedSalary']].values

# Standardize values (important for K-Means)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    wcss.append(kmeans.inertia_)

# Plot the Elbow curve
plt.figure(figsize=(8,5))
plt.plot(range(1,11), wcss, marker='o')
plt.title('Elbow Method - Optimal k for EstimatedSalary')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('WCSS')
plt.show()
# Apply K-Means
kmeans = KMeans(n_clusters=3, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X_scaled)

# Add cluster results to dataset
data['Cluster'] = y_kmeans

# Display cluster assignments
print(data[['EstimatedSalary', 'Cluster']].head(10))
plt.figure(figsize=(8,5))
plt.scatter(X, [0]*len(X), c=y_kmeans, cmap='rainbow', s=60)
plt.title('K-Means Clustering based on Estimated Salary')
plt.xlabel('Estimated Salary')
plt.yticks([])  # Remove y-axis for clarity
plt.show()
