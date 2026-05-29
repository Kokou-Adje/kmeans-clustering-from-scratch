"""
K-Means clustering with scikit-learn, for comparison.
Author: Kokou Adje
"""
import numpy as numberPython
import pandas as panda
import matplotlib.pyplot as plot
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# File loading
data_from_file = panda.read_csv('data/kmtest.csv')


# Normalization of data_from_file using z-score normalization
def normalization_with_z_score(data_from_file):
    return (data_from_file - data_from_file.mean()) / data_from_file.std()


# Customized k-means for the comparison
def k_means_no_normalization(data_from_file, K, max_iteration=99):
    centroid = data_from_file.sample(n=K).values

    for i in range(max_iteration):
        eucli_distance = numberPython.sqrt(((data_from_file.values[:, numberPython.newaxis] - centroid) ** 2).sum(axis=2))
        cluster_label = numberPython.argmin(eucli_distance, axis=1)
        new_cluster_centroid = numberPython.array([data_from_file.values[cluster_label == k].mean(axis=0) for k in range(K)])

        if numberPython.all(centroid == new_cluster_centroid):
            break
        centroid = new_cluster_centroid

    return centroid, cluster_label


# Plotting the clustering result
def cluster_plotting(data_from_file, centroid, labels, K, title):
    plot.figure()
    color = ['r', 'g', 'b', 'y', 'c', 'm']
    for k in range(K):
        clusters_point = data_from_file.values[labels == k]
        plot.scatter(clusters_point[:, 0], clusters_point[:, 1], c=color[k], label=f'Cluster {k + 1}')
    plot.scatter(centroid[:, 0], centroid[:, 1], s=300, c='black', marker='X', label='centroid')
    plot.title(title)
    plot.xlabel('Feature 1')
    plot.ylabel('Feature 2')
    plot.legend()
    plot.show()


# Python Built-in KMeans with Z-Score Normalization
# Using StandardScaler for Z-score normalization
standard_scaler = StandardScaler()
normalized_data = standard_scaler.fit_transform(data_from_file)

kmeans_clustering = KMeans(n_clusters=4, random_state=42)
kmeans_clustering.fit(normalized_data)
kmeans_labels = kmeans_clustering.labels_
centroid = kmeans_clustering.cluster_centers_

# Plot built-in KMeans results
cluster_plotting(panda.DataFrame(normalized_data), centroid, kmeans_labels, 4,
              'Built-in KMeans clustering with Z-Score Normalization (K=4)')