import sys
import os
import torch
import numpy as np
import pickle
import streamlit as st
from PIL import Image
import librosa
import soundfile as sf

# --- Path Setup ---
current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if root_dir not in sys.path:
    sys.path.append(root_dir)

from src.models import VisualAutoencoder, AudioAutoencoder
from src.models_transfer import ResNet18Encoder
from src.config import Config
from src.core.database import db

# --- Constants ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BRAIN_PATH = os.path.join(root_dir, 'data', 'brain.pkl')
AUDIO_AE_PATH = os.path.join(root_dir, 'data', 'audio_ae.pth')

@st.cache_resource
def load_system():
    """
    Loads:
      1. Brain state (CDZ)
      2. Visual Autoencoder (Weights) OR ResNet Adapter
      3. Audio Autoencoder (Weights)
    """
    print(f">> Loading System on {DEVICE}...")
    
    # 1. Load Brain
    if not os.path.exists(BRAIN_PATH):
        st.error(f"Brain file not found at {BRAIN_PATH}")
        return None, None, None, None

    # Custom Unpickler to force CPU loading
    class CpuUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
                return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
            return super().find_class(module, name)

    import io
    with open(BRAIN_PATH, 'rb') as f:
        if DEVICE.type == 'cpu':
            try:
                data_dump = CpuUnpickler(f).load()
            except Exception as e:
                print(f"CpuUnpickler failed: {e}. Trying standard load.")
                f.seek(0)
                data_dump = pickle.load(f)
        else:
             data_dump = pickle.load(f)

        if isinstance(data_dump, tuple):
            brain, db_state = data_dump
            db.nodes.data = db_state['nodes']
            db.clusters.data = db_state['clusters']
            db.nodes_to_clusters.data = db_state['nodes_to_clusters']
            db.clusters_to_nodes.data = db_state['clusters_to_nodes']
            db.node_manager_to_nodes.data = db_state['node_manager_to_nodes']
        else:
            brain = data_dump
            
    # 2. Load Visual AE (or ResNet)
    visual_ae = None
    vis_path = ""
    
    if hasattr(Config, 'USE_RESNET') and Config.USE_RESNET:
        visual_ae = ResNet18Encoder(frozen=True).to(DEVICE)
        vis_path = os.path.join(root_dir, 'data', 'visual_resnet.pth')
    else:
        visual_ae = VisualAutoencoder().to(DEVICE)
        vis_path = os.path.join(root_dir, 'data', 'visual_ae.pth')

    if os.path.exists(vis_path):
        visual_ae.load_state_dict(torch.load(vis_path, map_location=DEVICE))
    else:
        print(f"Warning: Visual weights not found at {vis_path}")
    
    visual_ae.eval()

    # 3. Load Audio AE
    audio_ae = AudioAutoencoder().to(DEVICE)
    if os.path.exists(AUDIO_AE_PATH):
        audio_ae.load_state_dict(torch.load(AUDIO_AE_PATH, map_location=DEVICE))
    audio_ae.eval()
    
    # 4. Load Memory Bank (For ResNet Retrieval)
    memory_bank = {}
    if hasattr(Config, 'USE_RESNET') and Config.USE_RESNET:
        try:
            print(">> Loading Memory Bank for Retrieval...")
            # Load Encodings
            enc_path = os.path.join(root_dir, 'data', 'encodings', 'visual_train_encodings.npy')
            if os.path.exists(enc_path):
                encs = np.load(enc_path)
                
                # Load Raw Images and Reconstruct Split
                raw_path = os.path.join(root_dir, 'data', 'processed', 'visual_data.npy')
                lbl_path = os.path.join(root_dir, 'data', 'processed', 'visual_labels.npy')
                
                if os.path.exists(raw_path) and os.path.exists(lbl_path):
                    X_all = np.load(raw_path)
                    y_all = np.load(lbl_path)
                    
                    # Deterministic Split to match Encodings
                    from sklearn.model_selection import train_test_split
                    X_train, _, _, _ = train_test_split(
                        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
                    )
                    
                    memory_bank['encs'] = encs
                    memory_bank['imgs'] = X_train
                    print(f"   Memory Bank Loaded: {len(encs)} items.")
        except Exception as e:
            print(f"   Memory Bank Failed: {e}")

    print(">> System Loaded Successfully.")
    return brain, visual_ae, audio_ae, memory_bank

def process_image(uploaded_file, visual_ae):
    """
    Input: UploadedFile (Streamlit) or PIL Image
    Output: Latent Vector (numpy), Reconstructed Image (numpy - for display)
    """
    # Load Image
    if isinstance(uploaded_file, Image.Image):
        img = uploaded_file.convert('RGB')
    else:
        img = Image.open(uploaded_file).convert('RGB')
        
    # Resize
    img = img.resize((Config.IMG_SIZE, Config.IMG_SIZE)) # 128x128
    
    # Normalize (0-1) -> CHW
    img_arr = np.array(img).transpose(2, 0, 1) / 255.0
    
    # Tensor - use from_numpy for zero-copy (more efficient)
    img_t = torch.from_numpy(img_arr.astype(np.float32)).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        z = visual_ae.get_encoding(img_t).cpu().numpy()[0]
        
    return z, img

def process_audio(uploaded_file, audio_ae):
    """
    Input: Uploaded Audio (WAV)
    Output: Latent Vector (numpy), Spectrogram (for display)
    """
    # Load audio
    y, sr = librosa.load(uploaded_file, sr=None)
    
    # MATCH TRAINING DATA PREPROCESSING
    # 1. Trim Silence
    y, _ = librosa.effects.trim(y)
    
    # 2. Mel Spectrogram (Variable width based on time)
    mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=Config.AUDIO_SPEC_SIZE, fmax=8000)
    mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
    
    # 3. Normalize
    spec_norm = (mel_spec_db - mel_spec_db.min()) / (mel_spec_db.max() - mel_spec_db.min() + 1e-6)
    
    # 4. Resize/Stretch to 64x64 (Interpolation)
    spec_t = torch.tensor(spec_norm).float().unsqueeze(0).unsqueeze(0) # 1, 1, H, W
    
    # Interpolate to strictly 64x64
    spec_resized = torch.nn.functional.interpolate(spec_t, size=(Config.AUDIO_SPEC_SIZE, Config.AUDIO_SPEC_SIZE))
    spec_final = spec_resized.to(DEVICE)
    
    with torch.no_grad():
        z = audio_ae.get_encoding(spec_final).cpu().numpy()[0]
        
    return z, spec_norm

def dream_audio(latent_vector, audio_ae):
    """
    Input: Latent Vector
    Output: Audio Waveform (numpy), Sample Rate
    """
    if latent_vector is None:
        return np.zeros(22050), 22050  # Return silence if no latent
    
    z_t = torch.from_numpy(np.array(latent_vector).astype(np.float32)).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        rec_spec = audio_ae.decode(z_t).cpu().numpy()[0, 0] # 64x64
        
    # Invert Spectrogram (Griffin Lim)
    rec_db = rec_spec * 80.0 - 80.0
    rec_power = librosa.db_to_power(rec_db)
    
    # GL - Iterations increased for quality
    y_inv = librosa.feature.inverse.mel_to_audio(rec_power, sr=22050, n_fft=2048, n_iter=64)

    try:
        y_inv = librosa.effects.time_stretch(y_inv, rate=1.5)
    except Exception as e:
        print(f"Time stretch failed: {e}")

    y_inv = librosa.util.normalize(y_inv)
    
    # Clear CUDA cache to prevent memory buildup
    if DEVICE.type == 'cuda':
        torch.cuda.empty_cache()
    
    return y_inv, 22050

def dream_visual(latent_vector, visual_ae, memory_bank=None):
    """
    Input: Latent Vector
    Output: Image (PIL)
    """
    # 1. Retrieval Mode (ResNet)
    if memory_bank and 'encs' in memory_bank and 'imgs' in memory_bank:
        sims = np.dot(memory_bank['encs'], latent_vector)
        best_idx = np.argmax(sims)
        
        # Get Image (CHW)
        rec_img = memory_bank['imgs'][best_idx]
        
        # CHW -> HWC
        rec_img = rec_img.transpose(1, 2, 0)
        rec_img = np.clip(rec_img * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(rec_img)

    # 2. Generative Mode (Autoencoder)
    if latent_vector is None:
        return Image.new('RGB', (128, 128), (26, 26, 26))  # Return dark placeholder
    
    z_t = torch.from_numpy(np.array(latent_vector).astype(np.float32)).unsqueeze(0).to(DEVICE)
    
    with torch.no_grad():
        rec_img = visual_ae.decode(z_t).cpu().numpy()[0] # 3, 128, 128
        
    # CHW -> HWC
    rec_img = rec_img.transpose(1, 2, 0)
    rec_img = np.clip(rec_img * 255, 0, 255).astype(np.uint8)
    
    return Image.fromarray(rec_img)
