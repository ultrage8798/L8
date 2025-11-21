#pca - principle component analysis

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_breast_cancer

data = load_breast_cancer()
print(data)

target = data["target"]
data = pd.DataFrame(data["data"],columns=data["feature_names"])

print(data.info())
print(data.head())

from sklearn.preprocessing import MinMaxScaler
scaler = MinMaxScaler()

scaler.fit(data)
scaled_data = scaler.transform(data)
print(scaled_data)

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
pca.fit(scaled_data)
new_data=pca.transform(scaled_data)
print("Actual Data: ", scaled_data.shape)
print("New Data: ", new_data.shape)

plt.figure(figsize=(10,10))
plt.scatter(new_data[:,0],new_data[:,1],c=target)

plt.xlabel("First Principle Component")
plt.ylabel("Second Principle Componenet")
plt.title("PCA Scatter Plot")
plt.show()