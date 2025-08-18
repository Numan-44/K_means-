import numpy as np
import pandas as pd


class KMeans:
    """Simple K-Means clustering implementation (loop-based)."""

    def __init__(self, k=5, max_iters=100):
        self.k = k
        self.max_iters = max_iters
        self.centroids_ = None
        self.labels_ = None
        self.inertia_ = None
        self.iteration_history_ = []

    def fit(self, X):
        """Run K-Means clustering."""
        X = np.array(X, dtype=float)
        n_samples = len(X)

        # STEP 1: Initialize random centroids
        random_indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids_ = X[random_indices].copy()

        # STEP 2: Repeat until centroids don't change or max_iters reached
        for _ in range(self.max_iters):
            # Assign points to nearest centroid
            labels = self._assign_clusters(X)

            # Calculate new centroids
            new_centroids = self._recalculate_centroids(X, labels)

            # Save history for debugging/visualization
            self.iteration_history_.append({
                'centroids': new_centroids.copy(),
                'labels': labels.copy()
            })

            # Stop if centroids have not changed
            if np.allclose(self.centroids_, new_centroids, rtol=1e-4):
                break

            self.centroids_ = new_centroids

        # Save results
        self.labels_ = labels
        self.inertia_ = self._calculate_sse(X, labels)

        return self

    def _assign_clusters(self, X):
        """Assign each point to the nearest centroid."""
        distances = []
        for point in X:
            point_distances = []
            for centroid in self.centroids_:
                distance = np.linalg.norm(point - centroid)
                point_distances.append(distance)
            distances.append(point_distances)

        return np.argmin(distances, axis=1)

    def _recalculate_centroids(self, X, labels):
        """Recalculate centroids as the mean of points in each cluster."""
        new_centroids = []
        for k in range(self.k):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                new_centroid = np.mean(cluster_points, axis=0)
            else:
                new_centroid = self.centroids_[k]
            new_centroids.append(new_centroid)
        return np.array(new_centroids)

    def _calculate_sse(self, X, labels):
        """Calculate Sum of Squared Errors."""
        sse = 0
        for k in range(self.k):
            cluster_points = X[labels == k]
            if len(cluster_points) > 0:
                centroid = self.centroids_[k]
                sse += np.sum((cluster_points - centroid) ** 2)
        return sse


def calculate_elbow_data(X, max_k=2):
    """Calculate SSE for different k values (Elbow Method)."""
    k_values = []
    sse_values = []
    for k in range(1, max_k + 1):
        if k > len(X):
            break
        kmeans = KMeans(k=k)
        kmeans.fit(X)
        k_values.append(k)
        sse_values.append(kmeans.inertia_)
    return k_values, sse_values


def generate_cluster_names(df, labels, centroids):
    """Generate descriptive names for each cluster based on characteristics."""
    cluster_names = []

    for k in range(len(centroids)):
        cluster_data = df[labels == k]

        if len(cluster_data) == 0:
            cluster_names.append(f"Empty Cluster {k}")
            continue

        # Analyze characteristics
        avg_age = cluster_data['Age'].mean()
        avg_income = cluster_data['Annual Income (k$)'].mean()
        gender_counts = cluster_data['Gender'].value_counts()
        dominant_gender = gender_counts.index[0] if len(gender_counts) > 0 else "Unknown"

        # Categorize age
        if avg_age < 25:
            age_category = "Young"
        elif avg_age < 40:
            age_category = "Middle-aged"
        elif avg_age < 55:
            age_category = "Mature"
        else:
            age_category = "Senior"

        # Categorize income
        if avg_income < 30:
            income_category = "Low Income"
        elif avg_income < 60:
            income_category = "Medium Income"
        elif avg_income < 90:
            income_category = "High Income"
        else:
            income_category = "Very High Income"

        # Create cluster name
        cluster_name = f"{age_category} {dominant_gender}s with {income_category}"
        cluster_names.append(cluster_name)

    return cluster_names


def analyze_clusters(df, labels, centroids, cluster_names):
    """Provide detailed analysis of each cluster."""
    print("\n" + "=" * 80)
    print("DETAILED CLUSTER ANALYSIS")
    print("=" * 80)

    for k in range(len(centroids)):
        cluster_data = df[labels == k]

        print(f"\nCluster {k}: {cluster_names[k]}")
        print("-" * 50)
        print(f"Number of customers: {len(cluster_data)}")

        if len(cluster_data) > 0:
            print(
                f"Age: {cluster_data['Age'].mean():.1f} (range: {cluster_data['Age'].min()}-{cluster_data['Age'].max()})")
            print(
                f"Annual Income: ${cluster_data['Annual Income (k$)'].mean():.1f}k (range: ${cluster_data['Annual Income (k$)'].min()}k-${cluster_data['Annual Income (k$)'].max()}k)")

            gender_counts = cluster_data['Gender'].value_counts()
            print("Gender distribution:")
            for gender, count in gender_counts.items():
                percentage = (count / len(cluster_data)) * 100
                print(f"  {gender}: {count} ({percentage:.1f}%)")

            print(
                f"Centroid: [Gender: {centroids[k][0]:.2f}, Age: {centroids[k][1]:.2f}, Income: {centroids[k][2]:.2f}]")


if __name__ == "__main__":
    # Read data from CSV file
    df = pd.read_csv('../Mall_Customers.csv')

    # Prepare data: Gender, Age, Annual Income (excluding Spending Score)
    # Convert Gender to numeric: Male=1, Female=0
    df_numeric = df.copy()
    df_numeric['Gender_Numeric'] = df_numeric['Gender'].map({'Male': 1, 'Female': 0})

    # Extract features for clustering: Gender, Age, Annual Income
    data = df_numeric[['Gender_Numeric', 'Age', 'Annual Income (k$)']].values

    # Run K-means clustering
    k = 5  # You can change this value
    kmeans = KMeans(k=k)
    kmeans.fit(data)

    # Generate cluster names
    cluster_names = generate_cluster_names(df, kmeans.labels_, kmeans.centroids_)

    # Basic results
    print("Centroids:", kmeans.centroids_)
    print("Labels:", kmeans.labels_)
    print("SSE:", kmeans.inertia_)

    print(f"\nCluster Names (k={k}):")
    for i, name in enumerate(cluster_names):
        print(f"Cluster {i}: {name}")

    # Detailed analysis
    analyze_clusters(df, kmeans.labels_, kmeans.centroids_, cluster_names)

    # Show some examples from each cluster
    print("\n" + "=" * 80)
    print("SAMPLE CUSTOMERS FROM EACH CLUSTER")
    print("=" * 80)

    for k in range(len(cluster_names)):
        cluster_customers = df[kmeans.labels_ == k]
        if len(cluster_customers) > 0:
            print(f"\nCluster {k}: {cluster_names[k]}")
            print("Sample customers:")
            sample_size = min(3, len(cluster_customers))
            for _, customer in cluster_customers.head(sample_size).iterrows():
                print(f"  - {customer['Gender']}, Age {customer['Age']}, Income ${customer['Annual Income (k$)']}k")