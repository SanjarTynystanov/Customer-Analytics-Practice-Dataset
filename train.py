import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import joblib
import matplotlib.pyplot as plt
import os

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

# Load dataset
df = pd.read_csv('Mall_Customers_Enhanced.csv')

print("Dataset shape:", df.shape)
print("\nFirst few rows:")
print(df.head())

# Feature selection for clustering
features = ['Age', 'Annual Income (k$)', 'Spending Score (1-100)',
            'Estimated Savings (k$)', 'Credit Score', 'Loyalty Years']

# Handle missing values (fill with median) - Fixed the warning
for col in features:
    df[col] = df[col].fillna(df[col].median())

# Encode Gender
le = LabelEncoder()
df['Gender_Encoded'] = le.fit_transform(df['Gender'])

# Add Gender to features
features_with_gender = features + ['Gender_Encoded']
X = df[features_with_gender]

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Determine optimal number of clusters using Elbow method
inertias = []
K_range = range(2, 11)
for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)

# Plot elbow curve
plt.figure(figsize=(10, 6))
plt.plot(K_range, inertias, 'bo-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k')
plt.savefig('elbow_curve.png')
plt.close()

# Choose k=5 based on elbow curve
optimal_k = 5
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to dataframe
df['Cluster'] = clusters

# Perform PCA for visualization
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot clusters
plt.figure(figsize=(12, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.7)
plt.colorbar(scatter, label='Cluster')
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('Customer Segments (K-Means Clustering)')
plt.savefig('cluster_visualization.png')
plt.close()

# Analyze cluster characteristics
print("\n" + "="*50)
print("CLUSTER ANALYSIS")
print("="*50)
cluster_summary = df.groupby('Cluster')[features].mean()
print(cluster_summary)

# Save model, scaler, and encoder
joblib.dump(kmeans, 'models/kmeans_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
joblib.dump(le, 'models/label_encoder.pkl')
joblib.dump(pca, 'models/pca.pkl')

print("\n✅ Models saved successfully!")
print(f"📁 Models saved in 'models/' directory")
print(f"📊 Optimal number of clusters: {optimal_k}")

# Save sample data for web display
sample_df = df.head(10)
sample_df.to_csv('models/sample_data.csv', index=False)

print("\n✅ Sample data saved!")