import sys
import os
import glob
import subprocess
import shutil
import zipfile
import asyncio
import numpy as np
import torch
import requests
import cv2
import scipy.io.wavfile as wav
import scipy.signal
import librosa
import edge_tts
from tqdm import tqdm
import matplotlib.pyplot as plt

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import Config

# --- Constants ---
DATA_DIR = 'data'
RAW_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DIR = os.path.join(DATA_DIR, 'processed')
SPECTROGRAMS_DIR = os.path.join(DATA_DIR, 'spectrograms')
AUDIO_RAW_DIR = os.path.join(DATA_DIR, 'audio_raw')
COIL_URL = "https://huggingface.co/datasets/BrokenLawShaw/coil-100-labeled/resolve/main/data.zip"
COIL_ZIP_PATH = os.path.join(RAW_DIR, 'coil-100-labeled.zip')
EXTRACT_DIR = os.path.join(RAW_DIR, 'coil-100-extracted')

VOICES = [
    'en-US-AriaNeural', 
    'en-US-GuyNeural', 
    'en-US-JennyNeural', 
    'en-GB-SoniaNeural', 
    'en-GB-RyanNeural'
]
RATES = ['+0%', '+10%', '-10%']

def ensure_dirs():
    for d in [DATA_DIR, RAW_DIR, PROCESSED_DIR, SPECTROGRAMS_DIR, AUDIO_RAW_DIR]:
        os.makedirs(d, exist_ok=True)

def download_file(url, dest):
    if os.path.exists(dest):
        print(f"File {dest} already exists. Skipping download.")
        return
    print(f"Downloading {url} to {dest}...")
    try:
        response = requests.get(url, stream=True)
        response.raise_for_status()
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024
        with open(dest, 'wb') as f, tqdm(total=total_size, unit='iB', unit_scale=True) as bar:
            for data in response.iter_content(block_size):
                bar.update(len(data))
                f.write(data)
    except Exception as e:
        print(f"Download failed: {e}")
        sys.exit(1)

def unzip_file(zip_path, extract_to):
    if os.path.exists(extract_to) and os.listdir(extract_to):
        print(f"Directory {extract_to} not empty. Skipping extraction.")
        return
    print(f"Extracting {zip_path}...")
    try:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_to)
    except zipfile.BadZipFile:
        print("Error: The zip file is corrupted. Please delete it and try again.")
        sys.exit(1)

def process_images():
    print("=== Processing Images ===")
    
    # Find all pngs
    image_files = []
    for root, dirs, files in os.walk(EXTRACT_DIR):
        for file in files:
            if file.lower().endswith('.png'):
                image_files.append(os.path.join(root, file))
    
    print(f"Found {len(image_files)} images.")
    
    if len(image_files) == 0:
        print("No images found! Check extraction.")
        return [], [], {}

    data = []
    labels = []
    label_map = {} # Name -> Int
    
    for img_path in tqdm(image_files, desc="Processing Images"):
        filename = os.path.basename(img_path)
        
        # Check if files are in subfolders
        parent_dir = os.path.basename(os.path.dirname(img_path))
        if parent_dir == 'coil-100-extracted': 
            # Flat structure. 
            name_no_ext = os.path.splitext(filename)[0]
            if '__' in name_no_ext:
                class_name = name_no_ext.split('__')[0]
            else:
                parts = name_no_ext.split('_')
                if parts[-1].isdigit():
                    class_name = "_".join(parts[:-1])
                else:
                    class_name = name_no_ext 
        else:
            class_name = parent_dir
            
        if class_name not in label_map:
            label_map[class_name] = len(label_map)
            
        label_idx = label_map[class_name]
        
        # Load and Resize
        try:
            img = cv2.imread(img_path)
            if img is None:
                print(f"Warning: Could not read image {img_path}")
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (Config.IMG_SIZE, Config.IMG_SIZE))
            
            # Normalize to 0-1 and CHW
            img = img.astype(np.float32) / 255.0
            img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
            
            data.append(img)
            labels.append(label_idx)
        except Exception as e:
            print(f"Error reading {img_path}: {e}")

    if not data:
        return [], [], {}

    X = np.stack(data)
    y = np.array(labels)
    
    print(f"Processed shape: {X.shape}")
    print(f"Unique classes: {len(label_map)}")
    
    return X, y, label_map

async def generate_audio_for_label(text, output_path, voice, rate, semaphore):
    async with semaphore:
        try:
            communicate = edge_tts.Communicate(text, voice, rate=rate)
            await communicate.save(output_path)
        except Exception as e:
            print(f"Failed to generate {output_path}: {e}")

async def process_audio(label_map):
    print("=== Generating Audio (TTS) ===")
    
    if not label_map:
        print("No labels to generate audio for.")
        return
        
    generated_files = []
    tasks = []
    
    # Limit concurrency to avoid rate limits
    semaphore = asyncio.Semaphore(20) 
    
    for class_name, class_idx in label_map.items():
        spoken_text = class_name.replace('_', ' ')
        
        for v_idx, voice in enumerate(VOICES):
            for r_idx, rate in enumerate(RATES):
                fname = f"{class_idx}_{v_idx}_{r_idx}.mp3"
                fpath = os.path.join(AUDIO_RAW_DIR, fname)
                
                # Check if file exists AND has valid size
                if not os.path.exists(fpath) or os.path.getsize(fpath) < 100:
                    tasks.append(generate_audio_for_label(spoken_text, fpath, voice, rate, semaphore))
                
                generated_files.append((fpath, class_idx))
    
    if tasks:
        print(f"Generating {len(tasks)} audio files with concurrency limit...")
        for f in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="TTS Generation"):
            await f
    else:
        print("All audio files already exist.")
        
    # Process into Spectrograms
    print("=== Processing Audio to Spectrograms ===")
    audio_data = []
    audio_labels = []
    
    # Suppress librosa warnings about PySoundFile/audioread
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    
    for fpath, label in tqdm(generated_files, desc="Spectrograms"):
        if not os.path.exists(fpath):
             continue
            
        try:
            # Use a try-except block specifically for loading
            try:
                y, sr = librosa.load(fpath, sr=None)
            except Exception:
                continue

            y, _ = librosa.effects.trim(y)
            
            if len(y) < 100: continue
            
            S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)
            S_db = librosa.power_to_db(S, ref=np.max)
            
            s_min, s_max = S_db.min(), S_db.max()
            if s_max - s_min > 0:
                S_norm = (S_db - s_min) / (s_max - s_min)
            else:
                S_norm = np.zeros_like(S_db)
                
            S_t = torch.tensor(S_norm).unsqueeze(0).unsqueeze(0) 
            S_resized = torch.nn.functional.interpolate(S_t, size=(64, 64), mode='bilinear', align_corners=False)
            
            audio_data.append(S_resized.squeeze().numpy())
            audio_labels.append(label)
            
        except Exception:
            pass
            
    if len(audio_data) > 0:
        X_audio = np.stack(audio_data)
        y_audio = np.array(audio_labels)
        X_audio = X_audio[:, np.newaxis, :, :]
        
        print(f"Audio shape: {X_audio.shape}")
        
        np.save(os.path.join(PROCESSED_DIR, 'audio_data.npy'), X_audio)
        np.save(os.path.join(PROCESSED_DIR, 'audio_labels.npy'), y_audio)
    else:
        print("Failed to generate audio data.")

def main():
    ensure_dirs()
    
    # 1. Visual Data
    download_file(COIL_URL, COIL_ZIP_PATH)
    unzip_file(COIL_ZIP_PATH, EXTRACT_DIR)
    
    X_vis, y_vis, label_map = process_images()
    
    if len(X_vis) > 0:
        np.save(os.path.join(PROCESSED_DIR, 'visual_data.npy'), X_vis)
        np.save(os.path.join(PROCESSED_DIR, 'visual_labels.npy'), y_vis)
        # Save label map
        np.save(os.path.join(PROCESSED_DIR, 'label_map.npy'), label_map)
        
    # 2. Audio Data
    if label_map:
        asyncio.run(process_audio(label_map))

if __name__ == "__main__":
    main()
