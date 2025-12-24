import sys
import os
import shutil
import numpy as np
import torch
import scipy.signal
import matplotlib.pyplot as plt
from datasets import load_dataset
from gtts import gTTS
from pydub import AudioSegment
import io
from torchvision import transforms
from PIL import Image

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def prepare_data():
    print("=== Step 1: Preparing COIL-100 + gTTS Data ===")
    
    # Paths
    root_dir = 'data'
    processed_dir = os.path.join(root_dir, 'processed')
    spectrograms_dir = os.path.join(root_dir, 'spectrograms')
    
    # Clean previous data
    if os.path.exists(processed_dir): shutil.rmtree(processed_dir)
    if os.path.exists(spectrograms_dir): shutil.rmtree(spectrograms_dir)
    
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(spectrograms_dir, exist_ok=True)
    os.makedirs(os.path.join(spectrograms_dir, 'train'), exist_ok=True)
    os.makedirs(os.path.join(spectrograms_dir, 'test'), exist_ok=True)

    # --- 1. COIL-100 (Visual) ---
    print("\n[Visual] Loading COIL-100 from Hugging Face...")
    ds = load_dataset("BrokenLawShaw/coil-100-labeled", split="train") # It usually comes as one split
    
    print(f"  Loaded {len(ds)} images.")
    
    # Get Label Names from ClassLabel feature
    if hasattr(ds.features['label'], 'names'):
        label_names = ds.features['label'].names
    else:
        # Fallback if not ClassLabel (unlikely given inspection)
        label_names = [str(i) for i in range(100)]
        
    # Resize transform
    resize_transform = transforms.Resize((64, 64))
    
    # Lists
    images = []
    labels = []
    
    print("  Processing Images...")
    for item in ds:
        img = item['image']
        label_idx = item['label'] 
        label_str = label_names[label_idx] # Convert int to string name
        
        # Resize
        img = resize_transform(img)
        img_np = np.array(img) # (64, 64, 3)
        
        # Normalize [0, 1]
        img_np = img_np.astype(np.float32) / 255.0
        
        # Channel first for PyTorch consistency? 
        # Config implies flattened. Standard AE usually takes (N, D).
        # We will save as (64, 64, 3) in numpy, then flatten later.
        # Wait, PyTorch prefers (C, H, W).
        img_np = np.transpose(img_np, (2, 0, 1)) # (3, 64, 64)
        
        images.append(img_np)
        labels.append(label_str)
        
    X_all = np.array(images)
    y_all = np.array(labels)
    
    # Split Train/Test (Random 80/20)
    indices = np.arange(len(X_all))
    np.random.shuffle(indices)
    split_idx = int(len(X_all) * 0.8)
    
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]
    
    X_train, X_test = X_all[train_idx], X_all[test_idx]
    y_train, y_test = y_all[train_idx], y_all[test_idx]
    
    np.save(os.path.join(processed_dir, 'visual_train_data.npy'), X_train)
    np.save(os.path.join(processed_dir, 'visual_train_labels.npy'), y_train)
    np.save(os.path.join(processed_dir, 'visual_test_data.npy'), X_test)
    np.save(os.path.join(processed_dir, 'visual_test_labels.npy'), y_test)
    
    print(f"  Saved Visual: Train {X_train.shape}, Test {X_test.shape}")
    
    # --- 2. gTTS (Audio) ---
    print("\n[Audio] Generating Synthetic Audio (gTTS)...")
    unique_labels = sorted(list(set(labels)))
    print(f"  Found {len(unique_labels)} unique labels.")
    
    audio_data_train = []
    audio_labels_train = []
    audio_data_test = []
    audio_labels_test = []
    
    # We generate a few variations per label to mimic a dataset
    VARIATIONS = 5 # Generate 5 times (maybe gTTS is deterministic, so we add noise or speed?)
    # gTTS is deterministic for same text.
    # To add variation, we can add noise or shift pitch/speed using pydub.
    
    for label in unique_labels:
        # Generate base audio
        tts = gTTS(text=label, lang='en')
        mp3_fp = io.BytesIO()
        tts.write_to_fp(mp3_fp)
        mp3_fp.seek(0)
        
        base_audio = AudioSegment.from_file(mp3_fp, format="mp3")
        
        # Create variations
        for i in range(VARIATIONS):
            # 1. Base
            # 2. Slower (manual stretch not easy in pydub without artifacts, maybe just Pitch shift)
            # Simple approach: Add random noise to spectrogram or raw audio
            
            # Convert to numpy
            samples = np.array(base_audio.get_array_of_samples()).astype(np.float32)
            rate = base_audio.frame_rate
            
            # Add Noise
            if i > 0:
                noise_amp = 0.05 * np.max(np.abs(samples))
                noise = np.random.normal(0, noise_amp, samples.shape)
                samples = samples + noise
            
            # Spectrogram
            f_freq, t_time, Sxx = scipy.signal.spectrogram(samples, fs=rate, nperseg=256, noverlap=128)
            Sxx = np.log(Sxx + 1e-10)
            
            # Normalize [0, 1]
            s_min, s_max = Sxx.min(), Sxx.max()
            if s_max - s_min > 0:
                Sxx = (Sxx - s_min) / (s_max - s_min)
            else:
                Sxx = np.zeros_like(Sxx)
                
            # Resize to 64x64
            # Input Sxx shape is (Freq, Time).
            Sxx_t = torch.tensor(Sxx).unsqueeze(0).unsqueeze(0)
            Sxx_t = torch.nn.functional.interpolate(Sxx_t, size=(64, 64), mode='bilinear', align_corners=False)
            spec_np = Sxx_t.squeeze().numpy() # 64x64
            
            # Save
            # We add to both lists based on split? 
            # Ideally we want class balance.
            # Let's put 4 in train, 1 in test
            
            spec_tensor_np = Sxx_t.numpy() # (1, 64, 64)
            
            if i < 4:
                audio_data_train.append(spec_tensor_np)
                audio_labels_train.append(label)
                # Save visualization
                plt.imsave(os.path.join(spectrograms_dir, 'train', f'{label}_{i}.png'), spec_np, cmap='gray')
                np.save(os.path.join(spectrograms_dir, 'train', f'{label}_{i}.npy'), spec_np)
            else:
                audio_data_test.append(spec_tensor_np)
                audio_labels_test.append(label)
                plt.imsave(os.path.join(spectrograms_dir, 'test', f'{label}_{i}.png'), spec_np, cmap='gray')
                np.save(os.path.join(spectrograms_dir, 'test', f'{label}_{i}.npy'), spec_np)
                
        print(f"  Processed '{label}'", end='\r')
        
    print(f"\n  Done generating audio.")
    
    # Save Aggregated Audio
    X_a_train = np.concatenate(audio_data_train, axis=0)
    y_a_train = np.array(audio_labels_train)
    X_a_test = np.concatenate(audio_data_test, axis=0)
    y_a_test = np.array(audio_labels_test)
    
    np.save(os.path.join(processed_dir, 'audio_train_data.npy'), X_a_train)
    np.save(os.path.join(processed_dir, 'audio_train_labels.npy'), y_a_train)
    np.save(os.path.join(processed_dir, 'audio_test_data.npy'), X_a_test)
    np.save(os.path.join(processed_dir, 'audio_test_labels.npy'), y_a_test)
    
    print(f"  Saved Audio: Train {X_a_train.shape}, Test {X_a_test.shape}")

if __name__ == "__main__":
    prepare_data()