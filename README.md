# Gaussian Mixture Model (GMM) Clustering on Iris Dataset

This project demonstrates the use of a Gaussian Mixture Model (GMM) for clustering the famous Iris dataset. The implementation uses scikit-learn and visualizes the clustering results along with accuracy evaluation.

## Project Overview

The goal of this project is to apply Gaussian Mixture Model clustering to the Iris dataset, specifically using the first two features (sepal length and sepal width). The code includes:

- Loading and preprocessing the Iris dataset
- Applying GMM clustering with 3 components
- Visualizing the clustering results
- Evaluating clustering accuracy
- Drawing ellipses around each cluster to represent the Gaussian distributions

## Requirements

- Python 3.x
- scikit-learn
- pandas
- numpy
- matplotlib
- seaborn

## Code Explanation

### Importing Libraries
```python
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, r2_score
from sklearn.datasets import load_iris
import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import seaborn as sns
```
- **train_test_split**: For splitting data into training and testing sets
- **accuracy_score, r2_score**: For evaluating model performance
- **load_iris**: To load the Iris dataset
- **pandas, numpy**: For data manipulation and numerical operations
- **GaussianMixture**: For implementing the Gaussian Mixture Model
- **matplotlib, seaborn**: For data visualization

### Loading and Preparing Data
```python
df = load_iris()
x = df.data[:, :2]  # Using only first two features (sepal length and width)
y = df.target
```
- Loads the Iris dataset and extracts the first two features for clustering
- `y` contains the true labels for accuracy comparison

### Applying GMM Clustering
```python
gmm = GaussianMixture(n_components=3, random_state=42, max_iter=300)
gmm.fit(x)
clusters = gmm.predict(x)
```
- Initializes GMM with 3 components (for the 3 Iris classes)
- Fits the model to the data and predicts cluster assignments

### Creating Results DataFrame
```python
df = pd.DataFrame(x, columns=load_iris().feature_names[:2])
df['cluster'] = clusters
display(df.head())
```
- Creates a DataFrame with the features and cluster assignments
- Displays the first few rows of the results

### Visualizing Clusters
```python
plt.scatter(x[:, 0], x[:, 1], c=clusters, cmap='viridis')
plt.xlabel('Length')
plt.ylabel('Width')
plt.title('Gaussian Mixture Model Clustering')
plt.show()
```
- Creates a scatter plot of the data points colored by their cluster assignments
- Uses the 'viridis' colormap for distinct cluster colors

### Evaluating Accuracy
```python
accuracy_score(y, clusters)
```
- Compares the cluster assignments with true labels to calculate accuracy
- The accuracy score indicates how well the clustering matches the true classes

### Drawing Ellipses for Clusters
```python
def draw_ellipse(position, covariance, ax=None, **kwargs):
    # Function to draw ellipses representing the Gaussian distributions
    
plt.figure(figsize=(8, 6))
ax = plt.gca()

for i in range(0, 3):
    plt.scatter(df.iloc[:, 0][clusters == i],
               df.iloc[:, 1][clusters == i], s=100,
               c=['red', 'green', 'blue'][i], label=f'Cluster {i+1}')

for i in range(gmm.n_components):
    draw_ellipse(gmm.means_[i], gmm.covariances_[i], ax=ax, alpha=0.2, 
                color=['red', 'green', 'blue'][i])

plt.title('Gaussian Mixture Model Clustering with Clusters and Ellipses')
plt.xlabel('Length')
plt.ylabel('Width')
plt.legend()
plt.show()
```
- Defines a function to draw ellipses based on the Gaussian parameters
- Creates a visualization with both data points and ellipses representing each cluster
- Each cluster is shown with a different color and transparent ellipse

## Results

The GMM clustering achieved an accuracy of 26% when compared to the true labels. While this might seem low, it's important to note that:

1. We're using only 2 of the 4 available features
2. Clustering is an unsupervised technique that doesn't use label information
3. The Iris classes have some overlap in the feature space, especially when using only two dimensions

The visualization shows how the GMM has partitioned the feature space into three clusters, with ellipses representing the Gaussian distributions learned by the model.

