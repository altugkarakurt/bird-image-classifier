from collections.abc import Callable
import csv
import json
from pathlib import Path
from typing import Any, cast

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.transforms import v2


"""-------------------------------------------------------------------
    CONSTANTS
--------------------------------------------------------------------"""
DEFAULT_TRANSFORM = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])
DATA_PATH = "./data"

"""-------------------------------------------------------------------
    DATASET CLASS
--------------------------------------------------------------------"""
class BirdImageDataset(Dataset):
    def __init__(
        self,
        data_dir: str | Path = DATA_PATH,
        transform: Callable[[Any], Any] | None = None
    ) -> None:
        
        # Retrieving the data path and metadata
        self.data_dir = Path(data_dir)
        annotations_dir = self.data_dir / "annotations"
        meta = json.loads(
            (annotations_dir / "label_map.json").read_text(encoding="utf-8")
        )
        self.classes: list[str] = meta["classes"]
        self.label_to_idx: dict[str, int] = meta["label_to_idx"]
        with (annotations_dir / "labels.csv").open(
            newline="", encoding="utf-8"
        ) as f:
            self.rows = list(csv.DictReader(f))
        
        # Transformations to be applied to the images
        transforms : list[Callable[[Any], Any]] = [DEFAULT_TRANSFORM]
        if(transform is not None):
            transforms.append(transform)
        self.transform: v2.Compose = v2.Compose(transforms)

    def __len__(self) -> int:
        return len(self.rows)

    # Returns (Image Tensor, Class Label Index, Image ID)
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows[idx]
        img_path = self.data_dir / row["rel_path"]
        with Image.open(img_path) as img:
            image = img.convert("RGB")
        image_tensor = cast(torch.Tensor, self.transform(image))
        return image_tensor, int(row["label_idx"]), row["id"]

"""-------------------------------------------------------------------
    HIGH-LEVEL INTERFACE - REVISE
--------------------------------------------------------------------"""
# Returns a train- and test-dataloader
def get_dataloaders(
    test_size: float = 0.2,
    batch_size: int = 64,
    train_transform: Callable[[Any], Any] | None = None,
) -> tuple[DataLoader, DataLoader]:

    # Initialize the dataset, shuffle the samples, partition indices
    # for the train-test split
    base_dataset = BirdImageDataset()
    total_len = len(base_dataset)
    test_len = round(test_size*total_len)

    perm = torch.randperm(total_len).tolist()
    train_indices, test_indices = perm[test_len:], perm[:test_len]

    # Gather the train- and test-dataset with train_transform applied
    # to the former, but not latter
    train_dataset = Subset(
        BirdImageDataset(transform=train_transform),
        train_indices,
    )
    test_dataset = Subset(
        BirdImageDataset(transform=None),
        test_indices,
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
