# Import required libraries
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

# Read dataset
data = pd.read_csv('/content/KMeans Dataset - Sheet1.csv')

# Select features
x = data[['X', 'Y']]

# Apply K-Means algorithm
kmeans = KMeans(n_clusters=3, random_state=0)
data['Cluster'] = kmeans.fit_predict(x)

# Print cluster centers
print("Cluster Centers:\n", kmeans.cluster_centers_)

# Plot clusters
plt.scatter(data['X'], data['Y'], c=data['Cluster'], cmap='viridis')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1],
            color='red', marker='X', s=200, label='Centroids')
plt.xlabel("X")
plt.ylabel("Y")
plt.title("K-Means Clustering")
plt.legend()
plt.show()
