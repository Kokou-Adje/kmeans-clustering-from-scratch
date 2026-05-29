"""
K-Means on the Iris dataset (best/worst run selection by inertia).
Author: Kokou Adje
"""

import numpy as numberPython
import pandas as panda
import matplotlib.pyplot as plot
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

# File loading
data_from_file = panda.read_csv('data/iris.csv')

# Extraction of the first 4 column
features_iris = data_from_file.iloc[:, :-1]

# Data normalization using z-score normalization
standard_scaler = StandardScaler()
features_iris_normalized = standard_scaler.fit_transform(features_iris)


# Running k-means multiple times
def kmeans_running_multiple_times(iris_data, K, number_of_running=5):
    good_model = None
    bad_model = None
    inertia_low = float('inf')
    inertia_high = 0

    for i in range(number_of_running):
        kmeans_cluster = KMeans(n_clusters=K, random_state=None)
        kmeans_cluster.fit(iris_data)

        inertia = kmeans_cluster.inertia_
        if inertia < inertia_low:
            inertia_low = inertia
            good_model = kmeans_cluster
        if inertia > inertia_high:
            inertia_high = inertia
            bad_model = kmeans_cluster

    return good_model, bad_model


# Running 5 times
K = 3
good_model, bad_model = kmeans_running_multiple_times(features_iris_normalized, K, number_of_running=5)

# Extraction of cluster labels and centroids
good_label = good_model.labels_
good_centroid = good_model.cluster_centers_

worst_labels = bad_model.labels_
worst_centroids = bad_model.cluster_centers_


# Plotting for clusters visualization
def cluster_lotting(iris_data, label, centroid, title, attributes=[2, 3]):
    plot.figure()
    colors = ['r', 'g', 'b', 'y', 'c', 'm']
    for k in range(K):
        cluster_point = iris_data[label == k]
        plot.scatter(cluster_point[:, attributes[0]], cluster_point[:, attributes[1]],
                    c=colors[k], label=f'Cluster {k + 1}')
    plot.scatter(centroid[:, attributes[0]], centroid[:, attributes[1]],
                s=300, c='black', marker='X', label='Centroids')
    plot.title(title)
    plot.xlabel(f'Feature {attributes[0] + 1}')
    plot.ylabel(f'Feature {attributes[1] + 1}')
    plot.legend()
    plot.show()


# Plotting of the best clustering using attributes 3 and 4
cluster_lotting(features_iris_normalized, good_label, good_centroid, 'Best K-Means Clustering (K=3)', attributes=[2, 3])

# Plotting of worst clustering  using attributes 3 and 4
cluster_lotting(features_iris_normalized, worst_labels, worst_centroids, 'Worst K-Means Clustering (K=3)',
              attributes=[2, 3])

# Convertion into numeric labels
iris_label = data_from_file.iloc[:, -1].astype('category').cat.codes

# Plotting of original data
cluster_lotting(features_iris_normalized, iris_label.values, numberPython.zeros((3, 4)),
              'Original Data by Species (Attributes 3 and 4)', attributes=[2, 3])

# Add species labels to the normalized features
features_iris_normalized = panda.DataFrame(features_iris_normalized, columns=features_iris.columns)
features_iris_normalized['label'] = iris_label

# Calculate the mean for each cluster and group it
original_center = features_iris_normalized.groupby('label').mean().values

# Distance between best k-means centroids and original centers
distance = cdist(good_centroid, original_center, metric='euclidean')

# Print the original centers and the distances
print("Original Centers :\n", original_center)
print("\nDistances between original centers and best K-means centroids:\n", distance)
