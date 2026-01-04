import torch
import torch.nn as nn
import torch.nn.functional as F
from src.config import Config

class VisualAutoencoder(nn.Module):
    def __init__(self):
        super(VisualAutoencoder, self).__init__()
        
        # Input: (B, 3, 128, 128)
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1), # 128
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64
            
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32
            
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16
            
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 8
        )
        
        self.flatten_dim = 256 * 8 * 8
        self.fc_enc = nn.Linear(self.flatten_dim, Config.VISUAL_LATENT_DIM)
        
        self.fc_dec = nn.Linear(Config.VISUAL_LATENT_DIM, self.flatten_dim)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2), # 16
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # 32
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2), # 64
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 3, kernel_size=2, stride=2), # 128
            nn.Sigmoid() 
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.reshape(-1, self.flatten_dim)
        encoded = self.fc_enc(x)
        
        encoded_norm = F.normalize(encoded, dim=1)
        
        x = self.fc_dec(encoded_norm)
        x = x.reshape(-1, 256, 8, 8)
        decoded = self.decoder(x)
        
        return encoded_norm, decoded

    def get_encoding(self, x):
        with torch.no_grad():
            x = self.encoder(x)
            x = x.reshape(-1, self.flatten_dim)
            enc = self.fc_enc(x)
            return F.normalize(enc, dim=1)

    def decode(self, encoding):
        with torch.no_grad():
            if not isinstance(encoding, torch.Tensor):
                encoding = torch.tensor(encoding).float()
            device = next(self.parameters()).device
            encoding = encoding.to(device)
            
            x = self.fc_dec(encoding)
            x = x.reshape(-1, 256, 8, 8)
            return self.decoder(x)

class AudioAutoencoder(nn.Module):
    def __init__(self):
        super(AudioAutoencoder, self).__init__()
        
        # Input: (B, 1, 64, 64)
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32
            
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16
            
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)  # 8
        )
        
        self.flatten_dim = 128 * 8 * 8
        self.fc_enc = nn.Linear(self.flatten_dim, Config.AUDIO_LATENT_DIM)
        
        self.fc_dec = nn.Linear(Config.AUDIO_LATENT_DIM, self.flatten_dim)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2), # 16
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2), # 32
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, 1, kernel_size=2, stride=2), # 64
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.encoder(x)
        x = x.reshape(-1, self.flatten_dim)
        encoded = self.fc_enc(x)
        
        # Normalize latent vector before decoding
        encoded_norm = F.normalize(encoded, dim=1)
        
        x = self.fc_dec(encoded_norm)
        x = x.reshape(-1, 128, 8, 8)
        decoded = self.decoder(x)
        return encoded_norm, decoded

    def get_encoding(self, x):
        with torch.no_grad():
            x = self.encoder(x)
            x = x.reshape(-1, self.flatten_dim)
            enc = self.fc_enc(x)
            return F.normalize(enc, dim=1)

    def decode(self, encoding):
        with torch.no_grad():
            if not isinstance(encoding, torch.Tensor):
                encoding = torch.tensor(encoding).float()
            device = next(self.parameters()).device
            encoding = encoding.to(device)
            
            x = self.fc_dec(encoding)
            x = x.reshape(-1, 128, 8, 8)
            return self.decoder(x)
