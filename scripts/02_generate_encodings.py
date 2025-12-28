import sys
import os
import numpy as np
import torch
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.models import VisualAutoencoder, AudioAutoencoder
from src.utils.training import train_autoencoder

def generate_encodings():
    print("=== Step 2: Generating Encodings ===")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    processed_dir = 'data/processed'
    enc_dir = 'data/encodings'
    os.makedirs(enc_dir, exist_ok=True)

    print("\n[Visual] Loading Visual Data...")
    try:
        X_vis = np.load(os.path.join(processed_dir, 'visual_data.npy')) 
        y_vis = np.load(os.path.join(processed_dir, 'visual_labels.npy'))
        print(f"  Loaded {X_vis.shape} images.")
        
        X_v_train, X_v_test, y_v_train, y_v_test = train_test_split(
            X_vis, y_vis, test_size=0.2, random_state=42, stratify=y_vis
        )
        
        print("  Training Visual Autoencoder...")
        vis_ae = VisualAutoencoder().to(device)
        train_autoencoder(vis_ae, X_v_train, Config.AE_EPOCHS_VISUAL, Config.AE_BATCH_SIZE, device, modality='visual', simclr_epochs=Config.AE_SIMCLR_EPOCHS)
        
        torch.save(vis_ae.state_dict(), 'data/visual_ae.pth')
        
        print("  Generating Visual Encodings...")
        def get_encs(model, data_np):
            model.eval()
            encs = []
            batch_size = 100
            with torch.no_grad():
                for i in range(0, len(data_np), batch_size):
                    batch = torch.from_numpy(data_np[i:i+batch_size]).float().to(device)
                    e = model.get_encoding(batch).cpu().numpy()
                    encs.append(e)
            return np.concatenate(encs)

        vis_enc_train = get_encs(vis_ae, X_v_train)
        vis_enc_test = get_encs(vis_ae, X_v_test)
        
        np.save(os.path.join(enc_dir, 'visual_train_encodings.npy'), vis_enc_train)
        np.save(os.path.join(enc_dir, 'visual_test_encodings.npy'), vis_enc_test)
        np.save(os.path.join(enc_dir, 'visual_train_labels.npy'), y_v_train)
        np.save(os.path.join(enc_dir, 'visual_test_labels.npy'), y_v_test)
        print("  Visual encodings saved.")
        
    except FileNotFoundError:
        print("  Visual data not found. Run Step 1.")
        return

    print("\n[Audio] Loading Audio Data...")
    try:
        X_aud = np.load(os.path.join(processed_dir, 'audio_data.npy')) 
        y_aud = np.load(os.path.join(processed_dir, 'audio_labels.npy'))
        print(f"  Loaded {X_aud.shape} spectrograms.")
        
        X_a_train, X_a_test, y_a_train, y_a_test = train_test_split(
            X_aud, y_aud, test_size=0.2, random_state=42, stratify=y_aud
        )
        
        print("  Training Audio Autoencoder...")
        aud_ae = AudioAutoencoder().to(device)
        train_autoencoder(aud_ae, X_a_train, Config.AE_EPOCHS_AUDIO, Config.AE_BATCH_SIZE, device, modality='audio', simclr_epochs=Config.AE_SIMCLR_EPOCHS)
        
        torch.save(aud_ae.state_dict(), 'data/audio_ae.pth')
        
        print("  Generating Audio Encodings...")
        aud_enc_train = get_encs(aud_ae, X_a_train)
        aud_enc_test = get_encs(aud_ae, X_a_test)
        
        np.save(os.path.join(enc_dir, 'audio_train_encodings.npy'), aud_enc_train)
        np.save(os.path.join(enc_dir, 'audio_test_encodings.npy'), aud_enc_test)
        np.save(os.path.join(enc_dir, 'audio_train_labels.npy'), y_a_train)
        np.save(os.path.join(enc_dir, 'audio_test_labels.npy'), y_a_test)
        print("  Audio encodings saved.")
        
    except FileNotFoundError:
        print("  Audio data not found. Run Step 1.")

if __name__ == "__main__":
    generate_encodings()
