import unittest
import torch
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import VisualAutoencoder, AudioAutoencoder
from src.config import Config

class TestModels(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cpu') # Use CPU for testing to be safe/fast

    def test_visual_ae_shapes(self):
        model = VisualAutoencoder().to(self.device)
        # Input: (B, 3, 128, 128)
        batch_size = 2
        dummy_input = torch.randn(batch_size, 3, 128, 128).to(self.device)
        
        encoded_norm, decoded = model(dummy_input)
        
        # Check latent shape
        self.assertEqual(encoded_norm.shape, (batch_size, Config.VISUAL_LATENT_DIM))
        
        # Check output shape
        self.assertEqual(decoded.shape, (batch_size, 3, 128, 128))

    def test_audio_ae_shapes(self):
        model = AudioAutoencoder().to(self.device)
        # Input: (B, 1, 64, 64)
        batch_size = 2
        dummy_input = torch.randn(batch_size, 1, 64, 64).to(self.device)
        
        encoded_norm, decoded = model(dummy_input)
        
        # Check latent shape
        self.assertEqual(encoded_norm.shape, (batch_size, Config.AUDIO_LATENT_DIM))
        
        # Check output shape
        self.assertEqual(decoded.shape, (batch_size, 1, 64, 64))

    def test_get_encoding_method(self):
        model = VisualAutoencoder().to(self.device)
        dummy_input = torch.randn(1, 3, 128, 128).to(self.device)
        
        enc = model.get_encoding(dummy_input)
        self.assertEqual(enc.shape, (1, Config.VISUAL_LATENT_DIM))
        # Check normalization (L2 norm should be approx 1)
        norm = torch.norm(enc, p=2, dim=1)
        self.assertTrue(torch.allclose(norm, torch.ones_like(norm), atol=1e-5))

    def test_decode_method(self):
        model = VisualAutoencoder().to(self.device)
        # Random latent vector
        latent = torch.randn(1, Config.VISUAL_LATENT_DIM).to(self.device)
        
        recon = model.decode(latent)
        self.assertEqual(recon.shape, (1, 3, 128, 128))

if __name__ == '__main__':
    unittest.main()
