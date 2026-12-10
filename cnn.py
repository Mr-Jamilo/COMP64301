import argparse
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import csv
import os
import datetime


class CNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.cnn_stack = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.cnn_stack(x)


def prep_data(dataset, batch_size):
    if dataset == "cifar10":
        train_transform = transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )
        test_transform = transforms.Compose(
            [
                transforms.ToTensor(),
            ]
        )
        dataset = torchvision.datasets.CIFAR10(
            root="./cifar10", train=True, download=True, transform=train_transform
        )
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

        test_dataset = torchvision.datasets.CIFAR10(
            root="./cifar10", train=False, download=True, transform=test_transform
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader

    elif dataset == "imagenette":
        train_transform = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
            ]
        )
        test_transform = transforms.Compose(
            [
                transforms.Resize((128, 128)),
                transforms.ToTensor(),
            ]
        )

        train_dataset = torchvision.datasets.ImageFolder(
            "./imagenette2-320/train", transform=train_transform
        )
        val_full = torchvision.datasets.ImageFolder(
            "./imagenette2-320/val", transform=test_transform
        )
        val_dataset, test_dataset = random_split(val_full, [0.5, 0.5])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

        return train_loader, val_loader, test_loader


def train_model(model, optimiser, loss_fn, train_loader, val_loader, epochs, device):
    history = {"loss": [], "val_loss": [], "accuracy": [], "val_accuracy": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct, total = 0, 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            optimiser.zero_grad()
            outputs = model(inputs)
            loss = loss_fn(outputs, labels)
            loss.backward()
            optimiser.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        val_loss, val_correct, val_total = 0.0, 0, 0
        model.eval()
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = loss_fn(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        history["loss"].append(running_loss / len(train_loader))
        history["val_loss"].append(val_loss / len(val_loader))
        history["accuracy"].append(correct / total)
        history["val_accuracy"].append(val_correct / val_total)
        print(
            f"Epoch {epoch + 1}/{epochs}, Loss: {history['loss'][-1]:.4f}, Accuracy: {history['accuracy'][-1]:.4f}, Val Loss: {history['val_loss'][-1]:.4f}, Val Accuracy: {history['val_accuracy'][-1]:.4f}"
        )

    print("Training complete.")
    return history


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device: ", device)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset", type=str, choices=["cifar10", "imagenette"], default="cifar10"
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    opt = parser.parse_args()

    torch.manual_seed(opt.seed)
    np.random.seed(opt.seed)

    train_loader, val_loader, test_loader = prep_data(opt.dataset, opt.batch_size)

    model = CNN().to(device)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimiser = torch.optim.Adam(
        model.parameters(), lr=opt.learning_rate, weight_decay=opt.weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()

    history = train_model(
        model, optimiser, loss_fn, train_loader, val_loader, opt.epochs, device
    )

    model.eval()
    test_loss = 0
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            test_loss += loss_fn(outputs, labels).item()
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    test_loss /= len(test_loader)
    test_accuracy = 100.0 * correct / total

    print(f"\nTest loss: {test_loss:.4f}")
    print(f"Test accuracy: {test_accuracy:.2f}%")

    row = {
        "timestamp": datetime.datetime.now(),
        "dataset": opt.dataset,
        "epochs": opt.epochs,
        "batch_size": opt.batch_size,
        "learning_rate": opt.learning_rate,
        "weight_decay": opt.weight_decay,
        "seed": opt.seed,
        "test_loss": round(test_loss, 4),
        "test_accuracy": round(test_accuracy, 4),
    }

    file_exists = os.path.isfile("results.csv")

    with open("results.csv", "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists or os.path.getsize("results.csv") == 0:
            writer.writeheader()
        writer.writerow(row)
    print("results saved")

    # plt.plot(history["accuracy"])
    # plt.plot(history["val_accuracy"])
    # plt.title("Model Accuracy")
    # plt.ylabel("Accuracy")
    # plt.xlabel("Epoch")
    # plt.legend(["Train", "Validation"], loc="upper left")
    # plt.show()
    #
    # plt.plot(history["loss"])
    # plt.plot(history["val_loss"])
    # plt.title("Model Loss")
    # plt.ylabel("Loss")
    # plt.xlabel("Epoch")
    # plt.legend(["Train", "Validation"], loc="upper left")
    # plt.show()


if __name__ == "__main__":
    main()
