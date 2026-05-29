# K-Means Clustering from Scratch

> Completed as part of **CS 7267: Machine Learning** (graduate course), Kennesaw State University, Fall 2024.

A from-scratch implementation of the K-Means algorithm in NumPy, checked against scikit-learn on two datasets. The goal was to understand the algorithm by building it, not just calling it.

## What this does

K-Means groups unlabeled data into K clusters by alternating two steps: assign each point to its nearest centroid, then move each centroid to the mean of its assigned points. Repeat until the centroids stop moving.

This repo implements that loop directly with NumPy and compares it to scikit-learn's `KMeans` on:

- **kmtest** — a small 2D dataset used to visualize how clusters form, with and without z-score normalization.
- **Iris** — the classic 4-feature flower dataset, where I run K-Means several times and keep the best and worst runs by inertia to show how sensitive K-Means is to its random starting point.

## Why normalization matters here

K-Means measures distance, so a feature with a large numeric range will dominate the result. Normalizing every feature to a comparable scale (z-score here) stops one axis from drowning out the others. The kmtest plots make the difference visible.

## Results

The from-scratch version and scikit-learn produce visually equivalent clusters on kmtest once both use z-score normalization:

![K-Means on kmtest](assets/p1_kmtest.png)

On Iris, the best run recovers the three species cleanly. The worst run shows the failure mode: a bad initialization splits one true cluster and merges two others.

![K-Means on Iris](assets/p1_iris.png)

The takeaway is that K-Means is cheap and effective but not deterministic. Running it multiple times and keeping the lowest-inertia result (what scikit-learn's `n_init` does for you) is not optional.

## Run it

```bash
pip install -r requirements.txt
python src/kmeans_from_scratch.py   # NumPy implementation, kmtest
python src/kmeans_sklearn.py        # scikit-learn version, kmtest
python src/kmeans_iris.py           # best/worst run comparison on Iris
```

Run from the repo root so the scripts find the CSVs in `data/`.

## What I'd improve

The from-scratch version picks initial centroids at random. K-Means++ initialization would make it converge faster and more reliably, and it would close most of the gap with the worst-case Iris runs. I'd also add the elbow method to choose K instead of fixing it.

## Notes

The Iris and kmtest datasets are public.
