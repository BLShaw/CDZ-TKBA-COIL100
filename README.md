# Multimodal Brain Project - Execution Guide

This project implements a **Decoupled Multimodal Unsupervised Learning Architecture** designed for real-world agents. It uses **COIL-100** (3D Object Vision) and **Synthetic Spoken Labels** (Audio) to demonstrate robust unsupervised grounding, clustering, and generative recall.

## Key Features
*   **Hierarchical TKBA:** Dual-layer Topological Kernel Bayesian ART for instance and concept clustering.
*   **SimCLR Encodings:** Hybrid Contrastive + MSE Autoencoders for semantically invariant latent spaces.
*   **GPU Acceleration:** Vectorized distance kernels for high-performance simulation.
*   **Generative Replay:** "Dreaming" cycles to consolidate memory and prevent forgetting.

## Prerequisites

1.  **Python 3.8+** installed.
2.  **CUDA-capable GPU** 

## Setup

1.  **Install Dependencies**:
    Open a terminal in the project root and run:
    ```bash
    pip install -r requirements.txt
    ```

## Execution Pipeline

Run the following scripts in sequence from the project root directory:

### 1. Prepare Data
Downloads the COIL-100 dataset and generates synthetic spoken audio labels (TTS).
```bash
python scripts/01_prepare_data.py
```
*   **Output**: `data/processed/*.npy`, `data/audio_raw/*.wav`

### 2. Generate Encodings
Trains **Hybrid Autoencoders** (SimCLR + MSE) on the GPU. This forces the model to learn object invariance (rotation/zoom) while maintaining reconstruction capability.
```bash
python scripts/02_generate_encodings.py
```
*   **Output**: `data/encodings/*.npy` (Normalized Latent Vectors)

### 3. Run TKBA Learning (Simulation)
Runs the core Brain simulation. It initializes Hierarchical Cortices (L1/L2), feeds paired encodings, and learns topology dynamically using **Vectorized TKBA**. Includes "Dreaming" cycles for memory consolidation.
```bash
python scripts/03_run_TKBA.py
```
*   **Output**: `data/brain.pkl` (Saved Brain state)

### 4. Evaluate
Performs two types of evaluation:
1.  **Supervised**: Linear probe to verify latent quality (~99% accuracy).
2.  **Unsupervised**: Passes test data through the frozen Brain to measure clustering **Purity** and **Homogeneity**.
    *   *Target:* ~90% Visual, ~85%+ Audio.
```bash
python scripts/04_evaluate.py
```

### 5. Visualize
Generates high-resolution t-SNE plots to visualize the semantic separation in the latent spaces.
```bash
python scripts/05_visualize.py
```
*   **Output**: `data/plots/*.png`

### 6. Hyperparameter Tuning (Optional)
Optimizes TKBA parameters (Sigma, Vigilance) for new datasets.
```bash
python scripts/06_tune_hyperparams.py
```

### 7. Generative Demonstration
Demonstrates the system's **Associative Memory**. It takes an input image, "hallucinates" the corresponding sound via the CDZ, and vice versa.
```bash
python scripts/07_demo_generation.py
```
*   **Output**: `data/demo_outputs/*.png`, `data/demo_outputs/*.wav`
