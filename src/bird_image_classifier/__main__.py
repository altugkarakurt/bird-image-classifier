import torch
from bird_image_classifier.model import BirdImageCNN
from bird_image_classifier.data import get_dataloaders


def get_device() -> torch.device:
    return (
        torch.device("mps")
        if (torch.backends.mps.is_available())
        else torch.device("cpu")
    )

def main() -> None:
    device = get_device()
    model = BirdImageCNN(num_classes=5).to(device)
    train_loader, test_loader = get_dataloaders()

if __name__ == "__man__":
    main()
