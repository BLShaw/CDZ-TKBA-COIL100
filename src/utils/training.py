import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (SimCLR).
    """
    def __init__(self, batch_size, temperature=0.5, device='cpu'):
        super(NTXentLoss, self).__init__()
        self.batch_size = batch_size
        self.temperature = temperature
        self.device = device
        self.mask = self.mask_correlated_samples(batch_size)
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.similarity_f = nn.CosineSimilarity(dim=2)

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask

    def forward(self, z_i, z_j):
        """
        z_i, z_j: (B, D) latent vectors from two augmented views.
        """
        batch_size = z_i.shape[0]
        N = 2 * batch_size
        
        z = torch.cat((z_i, z_j), dim=0) # (2B, D)
        
        sim = self.similarity_f(z.unsqueeze(1), z.unsqueeze(0)) / self.temperature # (2B, 2B)
        
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)
        
        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        
        mask = torch.eye(N, dtype=bool).to(self.device)
        mask[torch.arange(batch_size), torch.arange(batch_size) + batch_size] = 1
        mask[torch.arange(batch_size) + batch_size, torch.arange(batch_size)] = 1
        
        mask_diag = torch.eye(N, dtype=bool).to(self.device)
        sim.masked_fill_(mask_diag, -9e15)
        
        positives = torch.cat([sim_i_j, sim_j_i], dim=0)
        
        labels = torch.arange(batch_size).to(self.device)
        labels = torch.cat([labels + batch_size, labels], dim=0)
        
        loss = self.criterion(sim, labels)
        return loss / N

class ContrastiveDataset(Dataset):
    def __init__(self, data, modality='visual'):
        # data: numpy array
        self.data = torch.from_numpy(data).float()
        self.modality = modality

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

def augment_audio_batch(spec):
    noise = torch.randn_like(spec) * 0.05
    return spec + noise

def train_autoencoder(model, data, epochs, batch_size, device='cpu', modality='visual', simclr_epochs=50):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    mse_criterion = nn.MSELoss()
    
    dataset = ContrastiveDataset(data, modality=modality)
    
    loader = DataLoader(
        dataset, 
        batch_size=batch_size, 
        shuffle=True, 
        drop_last=True,
        num_workers=2, 
        pin_memory=True
    )
    
    augmenter = None
    if modality == 'visual':
        try:
            augmenter = nn.Sequential(
                transforms.RandomResizedCrop(128, scale=(0.8, 1.0), antialias=True),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ).to(device)
        except TypeError:
            augmenter = nn.Sequential(
                transforms.RandomResizedCrop(128, scale=(0.8, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)
            ).to(device)
    ntxent_criterion = NTXentLoss(batch_size, temperature=0.5, device=device)
    lambda_mse = 1.0
    lambda_contrastive = 0.1 
    
    print(f"Training Autoencoder ({modality}) with Hybrid Strategy...")
    print(f"Total Epochs: {epochs}, SimCLR Phase: {simclr_epochs}, Pure MSE Phase: {epochs - simclr_epochs}")
    
    for epoch in range(epochs):
        total_loss = 0
        mse_accum = 0
        cont_accum = 0
        
        is_simclr_phase = epoch < simclr_epochs
        
        for x_orig in loader:
            x_orig = x_orig.to(device)
            optimizer.zero_grad()
            
            if is_simclr_phase:
                # --- SimCLR Phase (Augmentation + Contrastive) ---
                if modality == 'visual':
                    x_i = augmenter(x_orig)
                    x_j = augmenter(x_orig)
                else:
                    x_i = augment_audio_batch(x_orig)
                    x_j = augment_audio_batch(x_orig)
                
                # Forward pass for both views
                z_i, dec_i = model(x_i)
                z_j, dec_j = model(x_j)
                
                # Contrastive Loss
                cont_loss = ntxent_criterion(z_i, z_j)
                
                if dec_i is not None:
                    mse_loss = mse_criterion(dec_i, x_orig) + mse_criterion(dec_j, x_orig)
                    loss = (lambda_mse * mse_loss) + (lambda_contrastive * cont_loss)
                    mse_accum += mse_loss.item()
                else:
                    loss = cont_loss
                    mse_accum += 0.0

                cont_accum += cont_loss.item()
            else:
                # --- Pure MSE Phase (No Augmentation) ---
                z, dec = model(x_orig)
                
                if dec is not None:
                    mse_loss = mse_criterion(dec, x_orig)
                    loss = mse_loss
                    mse_accum += mse_loss.item()
                else:
                    loss = torch.tensor(0.0, requires_grad=True).to(device)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        
        if (epoch + 1) % 5 == 0:
            avg_loss = total_loss / len(loader)
            avg_mse = mse_accum / len(loader)
            if is_simclr_phase:
                avg_cont = cont_accum / len(loader)
                print(f"Epoch [{epoch+1}/{epochs}] (SimCLR) Total: {avg_loss:.4f} (MSE: {avg_mse:.4f}, Cont: {avg_cont:.4f})")
            else:
                print(f"Epoch [{epoch+1}/{epochs}] (Pure MSE) Total: {avg_loss:.4f} (MSE: {avg_mse:.4f})")

    return model
