import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

data = {
    'Age':[20,30,25,40,62,48,53,46],
    'Income':[30000,52000,63000,45000,50000,25000,82000,69000],
    'spending':[2000,3000,5000,9000,7000,8000,6500,1200],
    'saving':[20000,30000,5000,45000,28163,7855,32564,12456]
}

df = pd.DataFrame(data)

scaler = StandardScaler()
scaled = scaler.fit_transform(df)

pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled)

pca_df = pd.DataFrame(pca_data, columns=['PCA1','PCA2'])

explained = pca.explained_variance_ratio_
print("Explained variance ratio:", explained)

plt.figure(figsize=(5,6))
plt.scatter(pca_df['PCA1'], pca_df['PCA2'], color='black', label='Data points')
plt.xlabel('PCA1')
plt.ylabel('PCA2')
plt.title('PCA Projection')
plt.grid(True)
plt.legend()
plt.show()

print(pca_df)