from pathlib import Path
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from lab1_data import get_fast_data_loaders

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_model.pth"
EPOCHS = 25
LEARNING_RATE = 0.005


class SimpleNet(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 256)
        self.fc2 = nn.Linear(256, 128)
        self.fc3 = nn.Linear(128, 64)
        self.fc4 = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 784)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        return self.fc4(x)


def train_model(
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    model_path: Path | str = MODEL_PATH,
) -> SimpleNet:
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _ = get_fast_data_loaders()

    model = SimpleNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    print(
        f"Навчання SimpleNet (256->128->64) на {device} "
        f"(епох: {epochs}, lr: {learning_rate})"
    )

    start_time = time.time()
    model.train()
    for epoch in range(1, epochs + 1):
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        avg_loss = running_loss / len(train_loader)
        train_acc = 100.0 * correct / total
        print(f"Епоха [{epoch:2d}/{epochs}] — Loss: {avg_loss:.4f}, Точність: {train_acc:.2f}%")

    elapsed = time.time() - start_time
    torch.save(model.state_dict(), str(model_path))
    print(f"Навчання завершено за {elapsed:.1f} с. Ваги збережено у: {model_path}")
    return model


if __name__ == "__main__":
    train_model()
