import pandas as pd

from src.data_preprocessing import preprocess_data
from src.rfm_analysis import create_rfm
from src.pca_analysis import apply_pca
from src.clustering import elbow_method, perform_clustering
from src.visualization import plot_elbow, plot_clusters


def main():

    filepath = "dataset/Mall_Customers.csv"

    df, scaled_data = preprocess_data(filepath)

    rfm = create_rfm(df)

    reduced_data = apply_pca(scaled_data)

    inertia = elbow_method(reduced_data)

    plot_elbow(inertia)

    labels = perform_clustering(reduced_data, 5)

    df["Cluster"] = labels

    plot_clusters(reduced_data, labels)

    report = df.groupby("Cluster").mean(
        numeric_only=True
    )

    report.to_csv(
        "outputs/cluster_report.csv"
    )

    print("\nProject Completed Successfully!")
    print("Outputs saved in outputs folder.")


if __name__ == "__main__":
    main()