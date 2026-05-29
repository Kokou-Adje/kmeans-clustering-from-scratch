"""
K-Means clustering implemented from scratch (no library K-Means).
Author: Kokou Adje
"""
# Import librairies
# Package for array and matrice
import numpy as numberPython
# Package for data_from_file manipulation - loading a file
import pandas as panda
# Library for plotting to create statistic and animation
import matplotlib.pyplot as plot

# Load the data_from_fileset from the file
data_from_file = panda.read_csv('data/kmtest.csv')


# Function of implementation of k-means clustering without normalization
def k_means_no_normalization(data_from_file, K, max_iteration=99):
    # Initialization of centroid randomly from the data_from_file points
    # centroid is array of shape(k, points)
    centroid = data_from_file.sample(n=K).values # Convert dataFrame to NumPy array

    for w in range(max_iteration):  # w is not used in the loop
        # distance between centroid and each point
        distance = numberPython.sqrt(((data_from_file.values[:, numberPython.newaxis] - centroid) ** 2).sum(axis=2))

        # Assign clusters according to the closest centroid
        cluster_lbl = numberPython.argmin(distance, axis=1)

        # New centroid
        new_centroids = numberPython.array([data_from_file.values[cluster_lbl == k].mean(axis=0) for k in range(K)])

        # Check for convergence
        if numberPython.all(centroid == new_centroids):
            break
        centroid = new_centroids

    return centroid, cluster_lbl


# Normalization of data_from_file using z-score normalization
def normalization_with_z_score(data_from_file):
    return (data_from_file - data_from_file.mean()) / data_from_file.std()


# Implementation of k-means clustering using z-score normalization
def k_means_normalization_with_z_score(data_from_file, K, max_iteration=99):
    # z-score normalization
    data_normalized_from_file = normalization_with_z_score(data_from_file)

    # k-means on normalized data_from_file
    centroid, label = k_means_no_normalization(data_normalized_from_file, K, max_iteration)

    return centroid, label, data_normalized_from_file


# Plotting the clustering result
def cluster_lotting(data_from_file, centroid, label, K, title):
    plot.figure()
    colors_array = ['r', 'g', 'b', 'y', 'c', 'm']
    for k in range(K):
        clusters_point = data_from_file.values[label == k]
        plot.scatter(clusters_point[:, 0], clusters_point[:, 1], c=colors_array[k], label=f'Cluster {k + 1}')
    plot.scatter(centroid[:, 0], centroid[:, 1], s=300, c='black', marker='X', label='centroid')
    plot.title(title)
    plot.xlabel('Feature 1')
    plot.ylabel('Feature 2')
    plot.legend()
    plot.show()


# K-means no normalization for K = 2, 4, 6
K_array = [2, 4, 6]
for K in K_array:
    centroids, labels = k_means_no_normalization(data_from_file, K)
    cluster_lotting(data_from_file, centroids, labels, K, f'K-Means Clustering without Normalization (K={K})')

# k-means with normalization for K = 2, 4, 6
for K in K_array:
    centroid, label, data_normalized_from_file = k_means_normalization_with_z_score(data_from_file, K)
    cluster_lotting(data_normalized_from_file, centroid, label, K,
                  f'K-Means Clustering with Z-Score Normalization (K={K})')
