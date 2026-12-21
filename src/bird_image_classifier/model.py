import torch
from torch import nn

class BirdImageCNN(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        # self.features = ...

        # self.classify = ...

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        flat_features = torch.flatten(features, start_dim=1)
        logits = self.classify(flat_features)
        return logits
