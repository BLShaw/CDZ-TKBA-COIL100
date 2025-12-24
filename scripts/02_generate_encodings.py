import sys
import os
import numpy as np
import torch
import glob

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.models import Autoencoder
from src.utils.training import train_autoencoder

def generate_encodings():
    print("=== Step 2: Generating Encodings ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    processed_dir = 'data/processed'
    enc_dir = 'data/encodings'
    os.makedirs(enc_dir, exist_ok=True)

    # --- Visual (COIL-100) ---
    print("\n[Visual] Processing COIL-100...")
    if os.path.exists(os.path.join(processed_dir, 'visual_train_data.npy')):
        X_train = np.load(os.path.join(processed_dir, 'visual_train_data.npy'))
        X_test = np.load(os.path.join(processed_dir, 'visual_test_data.npy'))
        y_train = np.load(os.path.join(processed_dir, 'visual_train_labels.npy'))
        y_test = np.load(os.path.join(processed_dir, 'visual_test_labels.npy'))

        # Input shape: (N, 3, 64, 64)
        print(f"  Visual Data Shape: {X_train.shape}")
        
        visual_ae = Autoencoder(Config.VISUAL_LAYERS).to(device)
        
        # Flatten
        X_train_flat = torch.tensor(X_train).float().view(X_train.shape[0], -1)
        X_test_flat = torch.tensor(X_test).float().view(X_test.shape[0], -1)
        
        print(f"  Visual Flat Shape: {X_train_flat.shape}")
        
        # Train
        print("  Training Visual AE...")
        train_autoencoder(visual_ae, X_train_flat, Config.AE_EPOCHS_VISUAL, Config.AE_BATCH_SIZE, device)
        torch.save(visual_ae.state_dict(), 'data/visual_ae.pth')
        
        # Helper
        def get_encs(model, data_tensor):
            encs = []
            batch_size = 500
            model.eval()
            for i in range(0, len(data_tensor), batch_size):
                batch = data_tensor[i:i+batch_size].to(device)
                e = model.get_encoding(batch).cpu().numpy()
                encs.append(e)
            return np.concatenate(encs)

        print("  Generating Visual Encodings...")
        with torch.no_grad():
            vis_enc_train = get_encs(visual_ae, X_train_flat)
            vis_enc_test = get_encs(visual_ae, X_test_flat)

        np.save(os.path.join(enc_dir, 'visual_train_encodings.npy'), vis_enc_train)
        np.save(os.path.join(enc_dir, 'visual_test_encodings.npy'), vis_enc_test)
        np.save(os.path.join(enc_dir, 'visual_train_labels.npy'), y_train)
        np.save(os.path.join(enc_dir, 'visual_test_labels.npy'), y_test)
    else:
        print("  Visual data not found.")

    # --- Audio (gTTS) ---
    print("\n[Audio] Processing gTTS Audio...")
    if os.path.exists(os.path.join(processed_dir, 'audio_train_data.npy')):
        X_a_train = np.load(os.path.join(processed_dir, 'audio_train_data.npy'))
        X_a_test = np.load(os.path.join(processed_dir, 'audio_test_data.npy'))
        y_a_train = np.load(os.path.join(processed_dir, 'audio_train_labels.npy'))
        y_a_test = np.load(os.path.join(processed_dir, 'audio_test_labels.npy'))
        
        print(f"  Audio Data Shape: {X_a_train.shape}")

        audio_ae = Autoencoder(Config.AUDIO_LAYERS).to(device)
        
        # Flatten (N, 1, 64, 64) -> (N, 4096)
        X_a_train_flat = torch.tensor(X_a_train).float().view(X_a_train.shape[0], -1)
        X_a_test_flat = torch.tensor(X_a_test).float().view(X_a_test.shape[0], -1)
        
        print("  Training Audio AE...")
        train_autoencoder(audio_ae, X_a_train_flat, Config.AE_EPOCHS_AUDIO, Config.AE_BATCH_SIZE, device)
        torch.save(audio_ae.state_dict(), 'data/audio_ae.pth')
        
        print("  Generating Audio Encodings...")
        with torch.no_grad():
            aud_enc_train = get_encs(audio_ae, X_a_train_flat)
            aud_enc_test = get_encs(audio_ae, X_a_test_flat)
            
        np.save(os.path.join(enc_dir, 'audio_train_encodings.npy'), aud_enc_train)
        np.save(os.path.join(enc_dir, 'audio_test_encodings.npy'), aud_enc_test)
        np.save(os.path.join(enc_dir, 'audio_train_labels.npy'), y_a_train)
        np.save(os.path.join(enc_dir, 'audio_test_labels.npy'), y_a_test)
    else:
        print("  Audio data not found.")

if __name__ == "__main__":
    generate_encodings()