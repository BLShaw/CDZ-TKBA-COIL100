import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from src.config import Config

class ResNet18Encoder(nn.Module):
    def __init__(self, frozen=True):
        super(ResNet18Encoder, self).__init__()
        
        # Load Pretrained ResNet
        print("Loading ResNet-18 (Pretrained)...")
        self.resnet = models.resnet18(pretrained=True)
        
        # Freeze Backbone
        if frozen:
            for param in self.resnet.parameters():
                param.requires_grad = False
        
        # Replace FC layer: 512 -> latent_dim (128)
        num_ftrs = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_ftrs, Config.VISUAL_LATENT_DIM)
        
        # Identify trainable params
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"ResNet Adapter Initialized. Trainable Params: {trainable}")

    def forward(self, x):
        x = self.resnet(x) # (B, 128)
        encoded_norm = F.normalize(x, dim=1)
        return encoded_norm, None

    def get_encoding(self, x):
        self.eval()
        with torch.no_grad():
            x = self.resnet(x)
            return F.normalize(x, dim=1)

    def decode(self, encoding):
        batch_size = encoding.shape[0] if isinstance(encoding, torch.Tensor) else 1
        return torch.zeros((batch_size, 3, Config.IMG_SIZE, Config.IMG_SIZE)).to(Config.DEVICE)
