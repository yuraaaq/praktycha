from pathlib import Path
import sys
from PIL import Image, ImageOps
import torch

from lab1_data import get_fast_data_loaders, get_transform
from lab2_train import SimpleNet

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "mnist_model.pth"


def load_trained_model(
    model_path: Path | str = MODEL_PATH,
    device: torch.device | None = None,
) -> SimpleNet:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Файл ваг '{path}' не знайдено. Спочатку запустіть lab2_train.py."
        )

    model = SimpleNet().to(device)
    state_dict = torch.load(str(path), map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evaluate_model(model: SimpleNet, device: torch.device | None = None) -> float:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_fast_data_loaders()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    accuracy = 100.0 * correct / total
    print(f"Правильно розпізнано: {correct} з {total}")
    print(f"Точність моделі на тестових даних: {accuracy:.2f}%")

    if accuracy > 85.0:
        print("Успіх: точність моделі перевищує 85%!")
    else:
        print("Увага: точність нижча за 85%.")

    return accuracy


def load_and_preprocess_image(image_path: Path | str, invert: bool = True) -> torch.Tensor:
    img = Image.open(image_path).convert("L")
    img = img.resize((28, 28), Image.Resampling.LANCZOS)
    if invert:
        img = ImageOps.invert(img)
    return get_transform()(img).unsqueeze(0)


def predict_single_image(model: SimpleNet, image_path: str, device: torch.device) -> None:
    img_tensor = load_and_preprocess_image(image_path).to(device)
    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)[0]
        predicted_digit = int(torch.argmax(probs).item())
        confidence = float(probs[predicted_digit].item()) * 100.0
    print(f"Зображення '{image_path}': розпізнано цифру {predicted_digit} ({confidence:.2f}%)")


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_trained_model(MODEL_PATH, device=device)

    if len(sys.argv) > 1:
        predict_single_image(model, sys.argv[1], device)
        return

    evaluate_model(model, device=device)


if __name__ == "__main__":
    main()
