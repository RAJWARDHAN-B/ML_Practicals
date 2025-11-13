import pandas as pd
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.cluster import AgglomerativeClustering

# Load dataset
data = pd.read_csv('50_Startups.csv')

# Display first few rows
print(data.head())
# Label Encoding for STATE column
le = LabelEncoder()
data['STATE'] = le.fit_transform(data['STATE'])

# Extract PROFIT column
X = data[['PROFIT']].values

# Standardize data
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
plt.figure(figsize=(8,5))
dendrogram = sch.dendrogram(sch.linkage(X_scaled, method='ward'))
plt.title('Dendrogram for Startups (Profit-based)')
plt.xlabel('Startups')
plt.ylabel('Euclidean Distance')
plt.show()
# Fit Agglomerative Clustering
hc = AgglomerativeClustering(n_clusters=3, affinity='euclidean', linkage='ward')
y_hc = hc.fit_predict(X_scaled)

# Add cluster labels to dataset
data['Cluster'] = y_hc

# Display cluster assignment
print(data[['PROFIT', 'Cluster']].head(10))
plt.figure(figsize=(8,5))
plt.scatter(data['PROFIT'], [0]*len(data), c=data['Cluster'], cmap='rainbow', s=60)
plt.xlabel('Profit')
plt.title('Hierarchical Clustering of Startups (based on Profit)')
plt.show()
