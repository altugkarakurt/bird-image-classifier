import torch
from torch import nn

class BirdImageCNN(nn.Module):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()

        # Feature Extraction
        self.features = nn.Sequential(
            ############
            ## LAYER 1
            ############
            # 240x240x3 -> 240x240x32
            nn.Conv2d(
                in_channels=3,
                out_channels=32,
                kernel_size=5,
                stride=1,
                padding=2,
                bias=False
            ),
            nn.BatchNorm2d(num_features=32),
            nn.ReLU(),
            
            # 240x240x32 -> 120x120x32
            nn.MaxPool2d(kernel_size=2),

            ############
            ## LAYER 2
            ############
            # 120x120x32 -> 120x120x64
            nn.Conv2d(
                in_channels=32,
                out_channels=64,
                kernel_size=5,
                stride=1,
                padding=2,
                bias=False
            ),
            nn.BatchNorm2d(num_features=64),
            nn.ReLU(),

            # 120x120x64 -> 60x60x64
            nn.MaxPool2d(kernel_size=2),

            ############
            ## LAYER 3
            ############
            # 60x60x64 -> 60x60x128
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(num_features=128),
            nn.ReLU(),

            # 60x60x128 -> 20x20x128
            nn.MaxPool2d(kernel_size=3),

            ############
            ## LAYER 4
            ############
            # 20x20x128 -> 20x20x256
            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                stride=1,
                padding=1,
            bias=False
            ),
            nn.BatchNorm2d(num_features=256),
            nn.ReLU(),

            # 20x20x256 -> 10x10x256
            nn.MaxPool2d(kernel_size=2)
        )

       # Classifying Extracted Features
        self.classify = nn.Sequential(
            # 10x10x256 -> 1x1x256
            nn.AdaptiveAvgPool2d(output_size=(1, 1)),
            # 1x1x256 -> 256
            nn.Flatten(),
            nn.Dropout(p=0.2),
            nn.Linear(in_features=256, out_features=num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.features(x)
        logits = self.classify(features)
        return logits
