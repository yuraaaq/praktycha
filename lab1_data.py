from pathlib import Path
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, TensorDataset

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
BATCH_SIZE = 64


def get_transform() -> transforms.Compose:
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])


def get_data_loaders(
    batch_size: int = BATCH_SIZE,
    data_dir: Path | str = DATA_DIR,
) -> tuple[DataLoader, DataLoader]:
    transform = get_transform()

    train_dataset = torchvision.datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=transform,
    )

    test_dataset = torchvision.datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    return train_loader, test_loader


def get_fast_data_loaders(
    batch_size: int = BATCH_SIZE,
    data_dir: Path | str = DATA_DIR,
) -> tuple[DataLoader, DataLoader]:
    """Попередньо нормалізує MNIST у пам'яті для швидкого навчання на багатьох епохах."""
    raw_train, raw_test = get_data_loaders(batch_size=batch_size, data_dir=data_dir)

    train_x = (raw_train.dataset.data.float().unsqueeze(1) / 255.0 - 0.5) / 0.5
    test_x = (raw_test.dataset.data.float().unsqueeze(1) / 255.0 - 0.5) / 0.5

    train_loader = DataLoader(
        TensorDataset(train_x, raw_train.dataset.targets),
        batch_size=batch_size,
        shuffle=True,
    )
    test_loader = DataLoader(
        TensorDataset(test_x, raw_test.dataset.targets),
        batch_size=batch_size,
        shuffle=False,
    )
    return train_loader, test_loader


def main() -> None:
    print("Завантаження та підготовка датасету MNIST...")
    train_loader, test_loader = get_data_loaders()

    train_count = len(train_loader.dataset)
    test_count = len(test_loader.dataset)
    images, labels = next(iter(train_loader))

    print(f"Тренувальних зображень: {train_count}")
    print(f"Тестових зображень: {test_count}")
    print(f"Батчів у train_loader: {len(train_loader)} (по {BATCH_SIZE} зображень)")
    print(f"Форма одного батчу: {images.shape}, міток: {labels.shape}")
    print(f"Діапазон пікселів: [{images.min():.2f}, {images.max():.2f}]")
    print(f"Дані збережено у: {DATA_DIR}")


if __name__ == "__main__":
    main()
