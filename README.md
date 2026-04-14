# CDZ-TKBA-COIL100: An Unsupervised, Multimodal Learning System with Decoupled Architecture for Real-World Agents

## Research Final Year Project

A biologically inspired, **fully unsupervised** machine learning framework that learns visual and auditory representations independently and associates them through Convergence-Divergence Zones (CDZ) using competitive Hebbian learning. Built on Topological Kernel Bayesian Adaptive Resonance Theory (TKBA) with Correntropy Induced Metrics (CIM), the system performs unsupervised multimodal clustering, cross-modal retrieval, and memory consolidation **all without requiring a single labeled training sample.** By removing the reliance on manual annotations, this architecture represents a step toward autonomous, self-organizing artificial agents.

---

## Motivation

State-of-the-art multimodal AI systems overwhelmingly depend on supervised learning with massive, manually labeled datasets. They fuse modalities into shared latent spaces using end-to-end backpropagation, which introduces several fundamental problems:

- **The Annotation Bottleneck** -- requiring vast amounts of human-labeled data limits scalability and restricts autonomous real-world deployment.
- **Cross-modality interference** -- noise in one modality corrupts representations in the other when sharing latent spaces.
- **Representation collapse** -- dominant modalities suppress weaker ones during joint optimization.
- **Stability-plasticity dilemma** -- catastrophic forgetting of previously learned knowledge when incorporating new information.
- **Inflexibility** -- adding new modalities requires full retraining of the entire system.

This project completely abandons supervised learning and shared latent spaces. Instead, it addresses these limitations by proposing a **fully unsupervised, decoupled multimodal architecture** grounded in the Convergence-Divergence Zone (CDZ) theory of human cognition (Damasio, 1989; Meyer & Damasio, 2009). Each modality is self-organized in complete isolation. Associations between modalities arise exclusively through unsupervised temporal co-occurrence, mirroring how the human brain organically binds disparate sensory inputs through convergence zones without external teaching signals.

---

## Architecture

### System Overview

The system is organized as a hierarchical pipeline with two parallel, independent processing pathways:

![Figure 3.1.2: Multimodal System Architecture](assets/image12.jpg)

The architecture consists of three principal subsystems:

1. **Sensory Cortices** -- Independent visual and audio processing modules that encode raw inputs into L2-normalized 128-dimensional latent embeddings.
2. **Node Managers** -- Implement the TKBA algorithm to dynamically cluster encoded data based on vigilance thresholds and CIM-based resonance.
3. **Convergence-Divergence Zones** -- Facilitate cross-modal association through competitive Hebbian learning, enabling bidirectional retrieval between modalities.

### Visual Encoder Subsystem

Two encoder architectures are supported:

**CNN Autoencoder** -- A symmetric encoder-decoder processing 128x128x3 RGB images:
- Encoder: `Conv(3->32) -> BN -> ReLU -> MaxPool -> ... -> FC(256*8*8 -> 128)`
- Decoder: `FC(128 -> 256*8*8) -> ConvTranspose -> ... -> Sigmoid`

![Figure 3.3.2(a): CNN Autoencoder Architecture](assets/image14.jpeg)

**ResNet-18 Transfer Encoder** -- A frozen ImageNet-pretrained backbone with a trainable linear adapter (`FC 512->128`) and L2 normalization. This option provides higher-quality representations with significantly less training time.

![Figure 3.3.2(b): ResNet-18 Transfer Encoder](assets/image15.png)

### Audio Encoder Subsystem

Audio inputs are first converted into 64x64 mel-spectrograms using librosa, then processed through a CNN autoencoder architecturally similar to the visual encoder. All encoders produce L2-normalized 128-dimensional embeddings.

![Figure 3.3.3: Audio Encoder](assets/image16.png)

### Hybrid Training Strategy

Encoder training relies exclusively on **self-supervised learning** techniques, ensuring the system requires zero external labels. It follows a two-phase sequential strategy that combines contrastive and reconstructive objectives:

**Phase 1: SimCLR Contrastive Learning (Epochs 1--50)**

Minimizes the NT-Xent (Normalized Temperature-scaled Cross-Entropy) loss to learn discriminative, class-separating features. Data augmentations include random crop/resize, horizontal flip, color jitter, Gaussian blur, and grayscale conversion.

**Phase 2: Pure MSE Reconstruction (Epochs 51--100)**

Switches to mean squared error reconstruction loss to ensure the decoder can faithfully reconstruct inputs from latent vectors. This generative capability is critical for the memory consolidation (dreaming/replay) mechanism.

The sequential design prevents objective interference between the contrastive and reconstructive losses. SimCLR learns *what makes inputs different*; MSE learns *how to recreate them*.

![Figure 3.3.4: SimCLR Contrastive Learning Framework](assets/image17.png)

### CIM-Based TKBA Clustering

The receptive layer performs fully **unsupervised topological clustering** using Adaptive Resonance Theory extended with Correntropy Induced Metrics. By dynamically creating nodes only when novel inputs surpass a vigilance threshold, the system autonomously organizes its latent space into meaningful categories without any predefined classes. The CIM between an input `u` and a node `v` with bandwidth `sigma` is computed as:

```
CIM(u, v) = (1/D) * sum_{d=1}^{D} exp(-||u_d - v_d||^2 / (2 * sigma^2))
```

The learning procedure:

![Figure 3.3.5: TKBA Clustering Mechanism](assets/image19.png)

1. **Winner Node Selection** -- Find the two most similar nodes using CIM distance.
2. **Vigilance Test** -- Check whether the input falls within the winner's acceptance boundary.
3. **Node Learning** -- If vigilance is satisfied, update the winner's position toward the input.
4. **Node Creation** -- If no node passes vigilance, create a new node at the input's position.
5. **Topology Construction** -- Create edges between co-winning nodes to capture the topological structure.
6. **Pruning** -- Delete isolated nodes and high-error nodes periodically.

### Concept Layer

The concept layer generates compressed symbolic representations for receptive-layer clusters. This enables efficient storage, simplified downstream computation, and bidirectional symbol-to-encoding lookups for cross-modal retrieval.

### CDZ Associative Layer

Instead of relying on supervised backpropagation to map between modalities, cross-modal associations are learned entirely organically through **unsupervised temporal coincidence** using competitive Hebbian learning with anti-Hebbian stabilization:

**Hebbian Strengthening (Excitation):**
When visual cluster `V` and audio cluster `A` co-occur at timestep `t`:
```
W[V -> A] += eta * (1 / freq_penalty)
W[A -> V] += eta * (1 / freq_penalty)
```

**Anti-Hebbian Weakening (Inhibition):**
When new evidence contradicts a previously dominant association:
```
W[V -> old_A] -= 0.5 * eta
W[A -> old_V] -= 0.5 * eta
```
The 0.5x asymmetry ensures net-positive learning. Weights are clamped to non-negative values. The `max(W, 0)` constraint prevents negative weights.

**Competitive Normalization:**
After each update, connection weights are row-normalized to maintain competition and prevent unbounded growth:
```
W[V -> A_j] = W[V -> A_j] / (sum_k W[V -> A_k] + epsilon)
```

![Figure 3.3.7: CDZ Hebbian Learning Mechanism](assets/image19.png)

### Memory Consolidation

Based on Complementary Learning Systems (CLS) theory, the system implements a generative replay mechanism analogous to sleep consolidation:

1. **Dream Selection** -- Randomly sample a node from the receptive layer.
2. **Decode** -- Pass the node's latent vector through the decoder to reconstruct a synthetic sensory input.
3. **Re-encode** -- Pass the reconstruction back through the encoder.
4. **Reinforce** -- Process the re-encoded vector through TKBA with learning enabled, strengthening existing clusters.
5. **Associate** -- If a cross-modal pair exists, trigger Hebbian updates in the CDZ.

Consolidation cycles run at regular intervals (every ~2,000 steps) alongside node growth (every ~2,160 steps) and cleanup (every ~1,800 steps).

---

## Repository Structure

```
CDZ-TKBA-COIL100/
|
|-- notebooks/
|   +-- CDZ_TKBA_v4.ipynb          # Full pipeline in a single notebook
|
|-- scripts/
|   |-- 01_prepare_data.py         # Download and preprocess COIL-100 dataset
|   |-- 02_generate_encodings.py   # Train autoencoders, generate latent embeddings
|   |-- 03_run_TKBA.py             # Run TKBA clustering and CDZ association
|   |-- 04_evaluate.py             # Compute clustering and cross-modal metrics
|   |-- 05_visualize.py            # Generate t-SNE plots and Voronoi tessellations
|
|-- src/
|   |-- __init__.py
|   |-- config.py                  # Hyperparameter configuration
|   |-- models.py                  # CNN autoencoder architectures
|   |-- models_transfer.py         # ResNet-18 transfer encoder
|   |
|   |-- core/
|   |   |-- brain.py               # Top-level Brain orchestrator
|   |   |-- cortex.py              # Sensory cortex (visual / audio)
|   |   |-- cdz.py                 # Convergence-Divergence Zone
|   |   |-- cluster.py             # TKBA clustering implementation
|   |   |-- cluster_correlation.py # Cluster correlation analysis
|   |   |-- node.py                # Node data structure
|   |   |-- node_manager.py        # Node lifecycle management
|   |   |-- data_packet.py         # Inter-module data transport
|   |   |-- database.py            # Memory storage backend
|   |   |-- core_utils.py          # Shared core utilities
|   |   +-- tkba_utils.py          # CIM distance computation (GPU-accelerated)
|   |
|   +-- utils/
|       +-- training.py            # Encoder training loops (SimCLR + MSE)
|
|-- web_app/
|   |-- app.py                     # Streamlit interactive demo application
|   |-- processing.py              # Input processing for the web app
|   +-- style.css                  # Custom styling
|
|-- requirements.txt               # Python dependencies
+-- .gitignore
```

---

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended; CPU execution is supported but significantly slower)
- 8 GB+ system RAM

---

## Installation

1. Clone the repository:

```bash
git clone https://github.com/BLShaw/CDZ-TKBA-COIL100.git
cd CDZ-TKBA-COIL100
```

2. Create and activate a virtual environment (recommended):

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

The `requirements.txt` includes:

| Package | Purpose |
|---|---|
| `torch`, `torchvision`, `torchaudio` | Deep learning framework, pretrained models, audio processing |
| `numpy`, `scipy` | Numerical computation |
| `matplotlib` | Visualization and plotting |
| `librosa`, `soundfile` | Audio loading and mel-spectrogram generation |
| `edge-tts` | Microsoft Edge TTS for synthetic audio generation |
| `opencv-python`, `Pillow` | Image loading and preprocessing |
| `tqdm` | Progress bars |
| `streamlit` | Interactive web demo |

> **Note:** For PyTorch with GPU support, install the appropriate CUDA version from [pytorch.org](https://pytorch.org/get-started/locally/) before running `pip install -r requirements.txt`.

---

## Usage

### Training Pipeline

The project provides a structured, sequential pipeline through numbered scripts in the `scripts/` directory. Run them in order:

**Step 1 -- Prepare Data:**

Downloads and preprocesses the COIL-100 dataset. Generates synthetic audio labels using Microsoft Edge TTS with five neural voices and +/-10% speed variation for acoustic diversity.

```bash
python scripts/01_prepare_data.py
```

**Step 2 -- Generate Encodings:**

Trains the visual and audio autoencoders using the hybrid SimCLR + MSE strategy (100 epochs total), then generates 128-dimensional latent embeddings for all inputs.

```bash
python scripts/02_generate_encodings.py
```

**Step 3 -- Run TKBA:**

Executes the full TKBA clustering pipeline: receptive layer formation, concept layer abstraction, and CDZ associative learning with Hebbian/anti-Hebbian updates.

```bash
python scripts/03_run_TKBA.py
```

**Step 4 -- Evaluate:**

Computes quantitative metrics: cluster purity, Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), homogeneity, completeness, V-measure, and cross-modal recall rates.

```bash
python scripts/04_evaluate.py
```

**Step 5 -- Visualize:**

Generates t-SNE projections of the latent space, Voronoi tessellations of the feature space topology, viewpoint invariance analysis, and concept hierarchy visualizations.

```bash
python scripts/05_visualize.py
```


### Interactive Demo

A Streamlit-based web application provides real-time interaction with the trained system:
![Figure 3.3.8: Streamlit Demo](assets/image11.png)

```bash
streamlit run web_app/app.py
```

The demo allows you to:
- Upload or select visual inputs and observe cross-modal audio retrieval
- Upload or select audio inputs and observe cross-modal visual retrieval
- Inspect cluster assignments, concept hierarchies, and CDZ association weights
- Visualize latent space projections interactively

### Jupyter Notebook

For an end-to-end walkthrough in a single environment:

```bash
jupyter notebook notebooks/CDZ_TKBA_v4.ipynb
```

The notebook contains the complete pipeline from data preparation through evaluation, with inline visualizations and commentary.

---

## Results


### Unsupervised Clustering Performance

CIM-based TKBA clustering without any label information:

| Metric | Visual | Audio |
|---|---|---|
| Cluster Purity (Accuracy) | 87.8% | 86.0% |
| Homogeneity | >94% | >94% |

![Figure 5.3.2: Confusion Matrices](assets/image24.png) ![Figure 5.3.3: Confusion Matrices](assets/image25.png)

### Cross-Modal Association

Bidirectional retrieval accuracy through CDZ Hebbian associations:

| Direction | Recall Rate |
|---|---|
| Visual -> Audio | 87.8% |
| Audio -> Visual | 86.0% |

![Figure 5.3.3: Bidirectional Cross-Modal Generation](assets/image26.jpg) ![Figure 5.3.4: Bidirectional Cross-Modal Generation](assets/image27.png)

### Viewpoint Invariance

Cosine similarity of representations across 72 rotation angles (5-degree increments) of COIL-100 objects:

| Metric | Value |
|---|---|
| Cross-viewpoint cosine similarity | 0.95 -- 0.98 |

![Figure 5.3.3: Viewpoint Invariance Analysis](assets/image30.png)

### Cross-Dataset Generalization (MNIST + FSDD)

Validation on a second dataset pair (MNIST handwritten digits + Free Spoken Digit Dataset):

| Metric | Visual (MNIST) | Audio (FSDD) |
|---|---|---|
| Unsupervised Accuracy | 89.96% | 92.33% |

### Ablation Study

Removal of individual components produces significant performance degradation, confirming the necessity of each architectural element (SimCLR pretraining, anti-Hebbian inhibition, generative replay, concept layer abstraction).

![Figure 5.3.4: Ablation Study Results](assets/image32.png)

---

## Algorithm Details

### TKBA Node Learning

```
Algorithm: TKBA_Learning(U, V, Sigma, M, N)
Input:  U -- set of input data points
        V -- set of existing nodes
        Sigma -- bandwidth parameters per node
        M, N -- accumulation counters
Output: Updated V, Sigma, M, N

1.  for each input u_l in U do:
2.      if network is empty then
3.          Create node: v_{k+1} = u_l
4.          Initialize bandwidth: sigma_{k+1} = sigma_init
5.      else
6.          Find winner nodes v_{k1}, v_{k2} using CIM distances
7.          Perform vigilance test: beta_k <= mean(Sigma)
8.          if v_{k1} satisfies vigilance then
9.              Update node position toward u_l
10.             Update counters M_k, N_k
11.             if v_{k2} also satisfies vigilance then
12.                 Create topological edge between winners
13.         else if no node passes vigilance then
14.             Create new node: v_{k+1} = u_l
15.         Periodically delete isolated and high-error nodes
16. return V, Sigma, M, N
```

### Competitive Hebbian Learning

```
Algorithm: CDZ_AssociativeLearning(v_cluster, a_cluster)
Input: Visual cluster V, Audio cluster A

 1.  // Strengthen current co-occurring association (Hebbian)
 2.  W[V -> A] += eta
 3.  W[A -> V] += eta
 4.
 5.  // Weaken previously dominant associations (Anti-Hebbian)
 6.  old_A = GetPreviousStrongest(V)
 7.  old_V = GetPreviousStrongest(A)
 8.  W[V -> old_A] -= 0.5 * eta
 9.  W[A -> old_V] -= 0.5 * eta
10.
11.  // Row-normalize to maintain competition
12.  Normalize(W[V -> *])
13.  Normalize(W[A -> *])


Algorithm: TopDownRetrieval(input_modality, input_cluster)

 1.  associated = GetStrongestAssociation(input_cluster)
 2.  concept_symbol = associated.GetConceptSymbol()
 3.  receptive_nodes = concept_symbol.GetReceptiveNodes()
 4.  return MostFrequentWinner(receptive_nodes)
```

---

## Computational Requirements

| Phase | Approximate Time | Notes |
|---|---|---|
| Encoder training (SimCLR + MSE) | ~45 minutes | 100 epochs on COIL-100 |
| TKBA clustering + CDZ learning | ~3 hours (worst case) | Online, incremental |
| Full pipeline end-to-end | ~4 hours | Single GPU |

Benchmarked on an NVIDIA GeForce GTX 1660 Ti with 8 GB system RAM on Python 3.12.10

CIM distance computations are GPU-accelerated via `tkba_utils.py` using PyTorch CUDA tensors. CPU fallback is supported but will increase TKBA clustering time substantially.

---

## Datasets

### COIL-100 (Primary)

The Columbia Object Image Library contains 7,200 images of 100 objects, each photographed at 72 viewpoints (5-degree rotation increments). Audio labels are synthetically generated using Microsoft Edge TTS with five distinct neural voices and randomized speaking rate to introduce natural acoustic variation.

- Reference: Nene, S.A. et al., "Columbia Object Image Library (COIL-100)," Technical Report CUCS-006-96, Columbia University, 1996.
- Self labeled: https://huggingface.co/datasets/BrokenLawShaw/coil-100-labeled

### MNIST + FSDD (Generalization Validation)

The MNIST handwritten digit dataset paired with the Free Spoken Digit Dataset (FSDD) is used to validate cross-dataset generalization. FSDD contains natural human speech recordings, providing a test against real (non-synthetic) audio.

- Reference: Jackson, Z. et al., "Free Spoken Digit Dataset (FSDD)," https://github.com/Jakobovski/free-spoken-digit-dataset, 2018.

---

## References

1. Damasio, A. "Time-locked multiregional retroactivation: A systems-level proposal for the neural substrates of recall and recognition." *Cognition*, 33, 25-62, 1989.
2. Meyer, K. and Damasio, A. "Convergence and divergence in a neural architecture for recognition and memory." *Trends in Neurosciences*, 32(7), 376-382, 2009.
3. Carpenter, G.A. and Grossberg, S. *Pattern Recognition by Self-organizing Neural Networks*. MIT Press, 1991.
4. Liu, W., Pokharel, P.P., and Principe, J.C. "Correntropy: Properties and applications in non-Gaussian signal processing." *IEEE Trans. Signal Process.*, 55(11), 5286-5298, 2007.
5. McClelland, J.L. et al. "Why there are complementary learning systems in the hippocampus and neocortex." *Psychological Review*, 102(3), 419-457, 1995.
6. Chen, T. et al. "A simple framework for contrastive learning of visual representations." *ICML*, 2020.
7. He, K. et al. "Deep residual learning for image recognition." *CVPR*, 2016.
8. McFee, B. et al. "librosa: Audio and music signal analysis in Python." *SciPy*, 2015.

---

## License

This project was developed as a Final Year Project (FYP) for academic research purposes. It is not intended for commercial use.
