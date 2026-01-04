import sys
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

def visualize():
    print("=== Step 5: Visualization ===")
    sns.set_theme(style="white")
    
    enc_dir = 'data/encodings'
    save_dir = 'data/plots'
    os.makedirs(save_dir, exist_ok=True)

    def plot_tsne(data, labels, title, filename):
        print(f"Generating t-SNE for {title}...")
        
        MAX_SAMPLES = 2500
        if len(data) > MAX_SAMPLES:
            idx = np.random.choice(len(data), MAX_SAMPLES, replace=False)
            plot_data = data[idx]
            plot_labels = labels[idx]
        else:
            plot_data = data
            plot_labels = labels

        tsne = TSNE(n_components=2, random_state=42, perplexity=50, max_iter=2000, init='pca', learning_rate='auto')
        embedded = tsne.fit_transform(plot_data)
        
        plt.figure(figsize=(10, 8))
        
        scatter = plt.scatter(
            embedded[:, 0], 
            embedded[:, 1], 
            c=plot_labels, 
            cmap='jet',
            alpha=0.7, 
            s=150,
            edgecolors='k',
            linewidth=0.5
        )
        
        plt.title(title, fontsize=16, fontweight='bold', pad=15)
        
        # Boundary Coordinate Boxes (Axes on)
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.tick_params(labelsize=10)
        
        # Add a border
        for spine in plt.gca().spines.values():
            spine.set_visible(True)
            spine.set_linewidth(1.5)
        
        # Save high quality
        plt.tight_layout()
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"  Saved to {filename}")

    # --- Processing Combinations ---
    modalities = ['visual', 'audio']
    subsets = ['train', 'test']
    
    for mod in modalities:
        for sub in subsets:
            enc_path = os.path.join(enc_dir, f'{mod}_{sub}_encodings.npy')
            lbl_path = os.path.join(enc_dir, f'{mod}_{sub}_labels.npy')
            
            if os.path.exists(enc_path):
                print(f"\nProcessing {mod.capitalize()} ({sub.capitalize()})...")
                data = np.load(enc_path)
                labels = np.load(lbl_path)
                
                title = f"{mod.capitalize()} Encodings ({sub.capitalize()}) - t-SNE"
                filename = os.path.join(save_dir, f"{mod}_{sub}_tsne.png")
                
                plot_tsne(data, labels, title, filename)
            else:
                pass

    print("\nVisualization complete. Check data/plots/")

if __name__ == "__main__":
    visualize()
