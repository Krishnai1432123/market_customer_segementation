import os
import matplotlib.pyplot as plt


def plot_elbow(inertia):

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(8, 5))
    plt.plot(range(1, 11), inertia, marker="o")

    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")

    plt.savefig("outputs/elbow_method.png")
    plt.close()


def plot_clusters(data, labels):

    os.makedirs("outputs", exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.scatter(data[:, 0], data[:, 1], c=labels)

    plt.title("Customer Segments")
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")

    plt.savefig("outputs/customer_clusters.png")
    plt.close()