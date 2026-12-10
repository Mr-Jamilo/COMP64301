import argparse
import os
import csv
import cv2
import numpy as np
import torchvision
import datetime
from torch.utils.data import random_split
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from sklearn import svm
from sklearn.metrics import accuracy_score


def prep_data(dataset):
    if dataset == "cifar10":
        dataset = torchvision.datasets.CIFAR10(
            root="./cifar10", train=True, download=True
        )
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        test_dataset = torchvision.datasets.CIFAR10(
            root="./cifar10", train=False, download=True
        )

        return train_dataset, val_dataset, test_dataset

    elif dataset == "imagenette":
        train_dataset = torchvision.datasets.ImageFolder("./imagenette2-320/train")
        val_full = torchvision.datasets.ImageFolder("./imagenette2-320/val")
        val_dataset, test_dataset = random_split(val_full, [0.5, 0.5])

        return train_dataset, val_dataset, test_dataset


def getDescriptors(sift, dataset):
    all_descs, all_lbls = [], []
    for i in range(len(dataset)):
        img, label = dataset[i]
        gray_img = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2GRAY)
        _, desc = sift.detectAndCompute(gray_img, None)
        all_descs.append(desc)
        all_lbls.append(label)
    return all_descs, all_lbls


def bow_histograms(descs, kmeans):
    k = kmeans.n_clusters
    hists = np.zeros((len(descs), k), dtype=np.float32)
    for i, desc in enumerate(descs):
        if desc is not None:
            hists[i] = np.bincount(kmeans.predict(desc), minlength=k)
    return normalize(hists)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, choices=["cifar10", "imagenette"], default="cifar10"
    )
    parser.add_argument("--features", type=int, default=5)
    parser.add_argument("--vocab", type=int, default=100)
    parser.add_argument("--c", type=float, default=1)
    parser.add_argument("--seed", type=int, default=42)
    opt = parser.parse_args()

    train_dataset, val_dataset, test_dataset = prep_data(opt.dataset)

    sift = cv2.SIFT.create(nfeatures=opt.features)
    train_descs, train_lbls = getDescriptors(sift, train_dataset)
    val_descs, val_lbls = getDescriptors(sift, val_dataset)
    test_descs, test_lbls = getDescriptors(sift, test_dataset)

    all_train_descs = np.vstack([d for d in train_descs if d is not None])

    kmeans = KMeans(n_clusters=opt.vocab, random_state=opt.seed).fit(all_train_descs)

    X_train = bow_histograms(train_descs, kmeans)
    X_val = bow_histograms(val_descs, kmeans)
    X_test = bow_histograms(test_descs, kmeans)

    clf = svm.SVC(C=opt.c)
    clf.fit(X_train, train_lbls)

    val_acc = accuracy_score(val_lbls, clf.predict(X_val))
    test_acc = accuracy_score(test_lbls, clf.predict(X_test))

    print(f"Validation Accuracy:{val_acc:.4f}")
    print(f"Test Accuracy:{test_acc:.4f}")

    row = {
        "timestamp": datetime.datetime.now(),
        "dataset": opt.dataset,
        "features": opt.features,
        "vocab": opt.vocab,
        "c": opt.c,
        "seed": opt.seed,
        "test_accuracy": round(test_acc, 4),
    }

    file_exists = os.path.isfile("results_trad.csv")

    with open("results_trad.csv", "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists or os.path.getsize("results_trad.csv") == 0:
            writer.writeheader()
        writer.writerow(row)
    print("results saved")


if __name__ == "__main__":
    main()
