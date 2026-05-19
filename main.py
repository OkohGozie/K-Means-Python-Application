from src.data_loader import download_sample_files
from src.preprocess import load_expression_matrix
from src.clustering import run_kmeans_clustering
import matplotlib.pyplot as plt
import pandas as pd


def main():
    print("=== CPTAC K-Means Clustering Project ===\n")

    download_sample_files(max_files=20)

    print("\nStep 2: Loading expression matrix...")
    expr_matrix = load_expression_matrix(data_dir="data", max_files=20)

    print("\nStep 3: Running K-Means Clustering...")
    clusters, X_pca = run_kmeans_clustering(expr_matrix, n_clusters=5)

    # Results
    print("\n=== FINAL RESULTS ===")
    print(f"Total samples: {len(clusters)}")
    print("Samples per cluster:")
    print(pd.Series(clusters).value_counts().sort_index())

    # Plot + Save
    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', s=70, edgecolor='k')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.title('K-Means Clustering on CPTAC RNA-Seq Gene Expression Data')
    plt.colorbar(scatter, label='Cluster')
    plt.grid(True)

    plt.savefig('kmeans_clustering_plot.png', dpi=300, bbox_inches='tight')
    plt.show()

    print("\n✅ Plot saved as 'kmeans_clustering_plot.png'")
    print("🎉 Project completed successfully!")


if __name__ == "__main__":
    main()