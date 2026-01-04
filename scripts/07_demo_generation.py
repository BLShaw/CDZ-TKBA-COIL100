import sys
import os
import pickle
import numpy as np
import torch
import matplotlib.pyplot as plt
import scipy.io.wavfile as wav

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import Config
from src.models import VisualAutoencoder, AudioAutoencoder
from src.models_transfer import ResNet18Encoder
from src.core.database import db

def reconstruct_audio_from_spectrogram(spec, n_iter=32, fs=22050, n_fft=2048, hop_length=512):
    """
    Reconstructs time-domain audio from a magnitude spectrogram using Griffin-Lim.
    spec: (freq, time) numpy array (linear magnitude, not log)
    """
    import librosa
    S_db = np.clip(spec, 0, 1) * 80.0 - 80.0 
    S = librosa.db_to_power(S_db)
    
    # Inverse Mel
    try:
        audio = librosa.feature.inverse.mel_to_audio(S, sr=fs, n_fft=n_fft, hop_length=hop_length)
        # Normalize volume to -1..1
        if np.max(np.abs(audio)) > 0:
            audio = audio / np.max(np.abs(audio))
    except Exception as e:
        print(f"Inverse Mel failed: {e}. Trying simple GL.")
        audio = np.zeros(fs)
        
    return audio

def demo_generation():
    print("=== Step 6: Generative Association Demo ==")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check for librosa
    try:
        import librosa
    except ImportError:
        print("WARNING: 'librosa' not found. Cannot save .wav files. Run 'pip install librosa'.")
    
    # 1. Load Brain
    brain_path = 'data/brain.pkl'
    if not os.path.exists(brain_path):
        print("Brain not found. Run Step 3 first.")
        return

    with open(brain_path, 'rb') as f:
        data_dump = pickle.load(f)
        if isinstance(data_dump, tuple):
            brain, db_state = data_dump
            # Restore DB
            db.nodes.data = db_state['nodes']
            db.clusters.data = db_state['clusters']
            db.nodes_to_clusters.data = db_state['nodes_to_clusters']
            db.clusters_to_nodes.data = db_state['clusters_to_nodes']
            db.node_manager_to_nodes.data = db_state['node_manager_to_nodes']
        else:
            brain = data_dump
            
    v_cortex = brain.get_cortex('visual')
    a_cortex = brain.get_cortex('audio')
    
    # 2. Load Autoencoders
    print("Loading Autoencoders...")
    visual_ae = None
    if hasattr(Config, 'USE_RESNET') and Config.USE_RESNET:
        visual_ae = ResNet18Encoder(frozen=True).to(device)
        # Check standard paths
        if os.path.exists('data/visual_resnet.pth'):
             visual_ae.load_state_dict(torch.load('data/visual_resnet.pth', map_location=device))
        print("  [Visual] Loaded ResNet Adapter")
    else:
        visual_ae = VisualAutoencoder().to(device)
        visual_ae.load_state_dict(torch.load('data/visual_ae.pth', map_location=device))
        print("  [Visual] Loaded Standard AE")
    visual_ae.eval()
    
    audio_ae = AudioAutoencoder().to(device)
    audio_ae.load_state_dict(torch.load('data/audio_ae.pth', map_location=device))
    audio_ae.eval()
    
    # 3. Load Test Data (Non-Augmented)
    enc_dir = 'data/encodings'
    X_v_test = np.load(os.path.join(enc_dir, 'visual_test_encodings.npy'))
    y_v_test = np.load(os.path.join(enc_dir, 'visual_test_labels.npy'))
    
    # Load map if exists to show class names
    label_map_path = 'data/processed/label_map.npy'
    if os.path.exists(label_map_path):
        label_map = np.load(label_map_path, allow_pickle=True).item()
        # Invert map: int -> name
        int_to_name = {v: k for k, v in label_map.items()}
    else:
        int_to_name = {}

    out_dir = 'data/demo_outputs'
    os.makedirs(out_dir, exist_ok=True)
    
    # --- Scenario 1: Image -> Sound ---
    print("\n[Scenario 1] Vision -> Audio Generation")
    # Pick random samples
    unique_labels = np.unique(y_v_test)
    selected_labels = np.random.choice(unique_labels, min(5, len(unique_labels)), replace=False)
    
    for label_idx in selected_labels:
        indices = np.where(y_v_test == label_idx)[0]
        if len(indices) == 0: continue
        
        idx = indices[0]
        sample_enc = X_v_test[idx] # Latent vector
        
        label_name = int_to_name.get(label_idx, str(label_idx))
        print(f"Processing Class: {label_name}")
        
        # A. Visual Cortex Fires
        v_cluster = v_cortex.receive_sensory_input(sample_enc, learn=False)
        
        if not v_cluster:
            print(f"  No visual cluster fired.")
            continue
            
        # B. CDZ Association
        if v_cluster.name not in brain.cdz.correlations:
             print(f"  Cluster {v_cluster.name} has no CDZ correlations.")
             continue
             
        cdz_conn = brain.cdz.correlations[v_cluster.name]
        
        if cdz_conn:
            a_cluster, strength = cdz_conn.get_strongest_correlation()
            if not a_cluster:
                print("  No strong audio correlation.")
                continue
                
            a_node = a_cluster.get_strongest_node()
            
            if a_node:
                # C. Decode Audio
                # Position is latent vector
                audio_enc = torch.tensor(a_node.position).unsqueeze(0).to(device).float()
                audio_recon = audio_ae.decode(audio_enc).cpu().detach().numpy()
                # Shape (1, 128, 8, 8) -> Decoder -> (1, 1, 64, 64)
                audio_spec = audio_recon.reshape(64, 64)
                
                # Plot
                fig, ax = plt.subplots(1, 2, figsize=(10, 5))
                
                # Reconstruct Input Image
                vis_enc_t = torch.tensor(sample_enc).unsqueeze(0).to(device).float()
                vis_recon = visual_ae.decode(vis_enc_t).cpu().detach().numpy()
                # Shape (1, 256, 8, 8) -> Decoder -> (1, 3, 128, 128)
                vis_img = vis_recon.squeeze().transpose(1, 2, 0) # CHW -> HWC
                
                # Clamp for display
                vis_img = np.clip(vis_img, 0, 1)
                
                ax[0].imshow(vis_img)
                ax[0].set_title(f"Input: {label_name}\n(Unsupervised Recall)", fontsize=12)
                ax[0].axis('off')
                
                # Generated Audio Spec
                ax[1].imshow(audio_spec, cmap='magma', origin='lower')
                ax[1].set_title(f"Hallucinated Audio Spec", fontsize=12)
                ax[1].axis('off')
                
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, f"gen_vis2aud_{label_name}.png"), dpi=150)
                plt.close()
                
                # Save WAV
                # Scale up to decent resolution for Griffin Lim
                import scipy.ndimage
                audio_spec_large = scipy.ndimage.zoom(audio_spec, (2, 2)) # 128x128
                wav_data = reconstruct_audio_from_spectrogram(audio_spec_large)
                wav.write(os.path.join(out_dir, f"gen_vis2aud_{label_name}.wav"), 22050, wav_data)
                
            else:
                print("  Associated Audio Cluster empty.")
        else:
            print("  No CDZ association found.")

    # --- Scenario 2: Sound -> Image ---
    print("\n[Scenario 2] Audio -> Vision Generation")
    
    if os.path.exists(os.path.join(enc_dir, 'audio_test_encodings.npy')):
        X_a_test = np.load(os.path.join(enc_dir, 'audio_test_encodings.npy'))
        y_a_test = np.load(os.path.join(enc_dir, 'audio_test_labels.npy'))
        
        selected_labels_a = np.random.choice(np.unique(y_a_test), min(5, len(np.unique(y_a_test))), replace=False)
        
        for label_idx in selected_labels_a:
            indices = np.where(y_a_test == label_idx)[0]
            if len(indices) == 0: continue
            
            idx = indices[0]
            sample_enc = X_a_test[idx]
            label_name = int_to_name.get(label_idx, str(label_idx))
            
            # A. Audio Cortex Fires
            a_cluster = a_cortex.receive_sensory_input(sample_enc, learn=False)
            if not a_cluster: continue
                
            # B. CDZ Association
            cdz_conn = brain.cdz.correlations.get(a_cluster.name)
            
            if cdz_conn:
                sorted_conns = sorted(cdz_conn.connections.items(), key=lambda x: x[1], reverse=True)[:3]
                
                fig, ax = plt.subplots(1, 4, figsize=(16, 4))
                
                # Input Audio
                aud_enc_t = torch.tensor(sample_enc).unsqueeze(0).to(device)
                aud_recon = audio_ae.decode(aud_enc_t).cpu().detach().numpy().reshape(64, 64)
                
                ax[0].imshow(aud_recon, cmap='inferno', origin='lower')
                ax[0].set_title(f"Input: Audio {label_name}")
                ax[0].axis('off')
                
                # Save Input WAV
                wav_data_in = reconstruct_audio_from_spectrogram(aud_recon)
                wav.write(os.path.join(out_dir, f"input_aud2vis_{label_name}.wav"), 22050, wav_data_in)
                
                for i, (c_name, strength) in enumerate(sorted_conns):
                    v_c = brain.cdz.correlations[a_cluster.name].cluster_objects[c_name]
                    v_nodes = db.get_clusters_nodes(v_c)
                    
                    if v_nodes:
                        positions = np.array([n.position for n in v_nodes])
                        centroid = np.mean(positions, axis=0)
                        
                        vis_enc_t = torch.tensor(centroid).unsqueeze(0).float().to(device)
                        vis_recon = visual_ae.decode(vis_enc_t).cpu().detach().numpy()
                        vis_img = vis_recon.squeeze().transpose(1, 2, 0)
                        
                        ax[i+1].imshow(vis_img)
                        ax[i+1].set_title(f"{c_name}\nStr: {strength:.2f}")
                        ax[i+1].axis('off')
                    else:
                        ax[i+1].axis('off')
                        
                plt.suptitle(f"Aud -> Vis: {label_name}")
                plt.savefig(os.path.join(out_dir, f"gen_aud2vis_{label_name}.png"))
                plt.close()

    print(f"\nResults saved to {out_dir}")

if __name__ == "__main__":
    demo_generation()
