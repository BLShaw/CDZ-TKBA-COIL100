# Decoupled Multimodal Unsupervised Learning Architecture: CDZ-TKBA-COIL100

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 🧠 Overview

**CDZ-TKBA-COIL100** is a cutting-edge, biologically inspired machine learning system designed for **unsupervised multimodal learning**. It simulates a "Brain" capable of independently learning visual and audio concepts and associating them through a **Convergence Divergence Zones (CDZ)** using Hebbian learning mechanisms.

Unlike traditional supervised models that require massive labeled datasets, this architecture learns from raw sensory inputs (images and audio) in a continuous, online manner. It utilizes a **Topological Kernel Bayesian Adaptive Resonance Theory (TKBA)**—an advancement on Adaptive Resonance Theory (ART)—to dynamically cluster information and adapt to new data without catastrophic forgetting.

## 🏗️ Architecture

The system consists of three main components:
1.  **Sensory Cortices**: Independent modules (Visual and Audio) that process latent embeddings from autoencoders.
2.  **Node Managers**: Implement the TKBA algorithm to cluster data based on vigilance and resonance.
3.  **Convergence Divergence Zones (CDZ)**: Facilitates communication and associative learning between cortices.

```mermaid
graph TD
    subgraph Input Processing
        IMG[Visual Input] --> VAE[Visual Autoencoder]
        AUD[Audio Input] --> AAE[Audio Autoencoder]
    end

    subgraph The Brain
        VAE -->|Latent Vector| VC[Visual Cortex]
        AAE -->|Latent Vector| AC[Audio Cortex]

        subgraph Convergence Divergence Zones
            VC <-->|Hebbian Learning| CDZ((CDZ))
            AC <-->|Hebbian Learning| CDZ
        end
    end

    VC -.->|Retrieved Concept| OUT[Output Stream]
    AC -.->|Retrieved Concept| OUT

    style CDZ fill:#f8bbd0,stroke:#880e4f,stroke-width:4px,color:#000
    style VC fill:#bbdefb,stroke:#0d47a1,stroke-width:2px,color:#000
    style AC fill:#bbdefb,stroke:#0d47a1,stroke-width:2px,color:#000
```

## ✨ Key Features

-   **Unsupervised Learning**: No labels required during training. Clusters are formed based on feature similarity.
-   **Multimodality**: Simultaneously processes and correlates visual and audio data.
-   **Dynamic Growth**: The network grows its capacity automatically as it encounters novel information.
-   **Cross-Modal Retrieval**: Can "hallucinate" the corresponding audio for a given image, or envisage an image from a sound.
-   **GPU Acceleration**: Optimized `cim_torch` distance calculations for efficient processing on CUDA devices.
-   **Interactive Demo**: Includes a Streamlit-based web application for real-time interaction and visualization.

## 🚀 Getting Started

### Prerequisites

-   Python 3.8+
-   CUDA-capable GPU (Recommended)

### Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/BLShaw/CDZ-TKBA-COIL100.git
    cd CDZ-TKBA-COIL100
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 🛠️ Usage Pipeline

The project follows a structured pipeline in the `scripts/` directory:

1.  **Prepare Data**:
    ```bash
    python scripts/01_prepare_data.py
    ```
2.  **Generate Encodings** (Train Autoencoders):
    ```bash
    python scripts/02_generate_encodings.py
    ```
3.  **Run TKBA Training** (Train the Brain):
    ```bash
    python scripts/03_run_TKBA.py
    ```
4.  **Evaluate Performance**:
    ```bash
    python scripts/04_evaluate.py
    ```
5.  **Visualize Clusters** (t-SNE):
    ```bash
    python scripts/05_visualize.py
    ```

### 🖥️ Run the Web Demo
Explore the learned concepts and cross-modal capabilities interactively:
```bash
streamlit run web_app/app.py
```

## 🧩 Technical Details

### TKBA Algorithm
The **Temporal Knowledge-Based Architecture** uses a modified Correntropy Induced Metric (CIM) to determine similarity.
- **Resonance**: If a new input is close enough to an existing node (within `vigilance` threshold), the node's position is updated.
- **Novelty**: If no match is found, a new node is created.

### Cross-Domain Association
The **CDZ** uses a competitive Hebbian learning rule. When a visual node and an audio node fire deeply within a temporal window, their connection is strengthened. Connections are normalized to prevent unbounded growth, and "old" weak connections are pruned (Anti-Hebbian).
