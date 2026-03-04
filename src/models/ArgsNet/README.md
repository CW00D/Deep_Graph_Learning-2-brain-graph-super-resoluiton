# ArgsNet — Adaptive Graph Super-Resolution Network

ArgsNet is a graph neural network for **brain connectome super-resolution**: given a low-resolution (LR) brain connectivity graph (e.g. 160 nodes from the Dosenbach parcellation), it predicts the corresponding high-resolution (HR) graph (e.g. 268 nodes from the Shen parcellation). This task is medically useful because acquiring fine-grained connectivity data is expensive, and a model that can reliably upsample coarse measurements saves time and cost.

The architecture combines spectral graph theory, U-Net-style hierarchical feature extraction, and adversarial training.

---

## High-Level Data Flow

```
LR adjacency (160×160)
        │
        ▼
  normalize_adj_torch          ← symmetric normalisation
        │
        ▼
   GraphUnet                   ← hierarchical feature extractor
        │  net_outs (160×268)
        ▼
   GSRLayer                    ← spectral super-resolution
        │  adj (268×268),  Z (268×268)
        ▼
  GraphConvolution × 2         ← HR graph refinement
        │
        ▼
  symmetrise + fill diagonal   ← enforce valid adjacency structure
        │
        ▼
HR adjacency prediction (268×268)
```

The **Discriminator** and **gaussian_noise_layer** are used alongside this during training (see below).

---

## Components

### 1. `normalize_adj_torch` — Symmetric Adjacency Normalisation (`preprocessing.py`)

```
D^{-1/2} A D^{-1/2}
```

Standard symmetric normalisation from Kipf & Welling (2017). It rescales the adjacency matrix so that the spectral radius stays bounded during propagation, preventing gradients from exploding or vanishing as signals diffuse across the graph. Without this step, nodes with many connections would dominate and learning would be unstable.

---

### 2. `GCN` — Basic Graph Convolution Block (`ops.py`)

A lightweight building block used throughout `GraphUnet`:

```
X ← Dropout(X)
X ← A · X          (neighbourhood aggregation)
X ← Linear(X)      (feature projection)
```

Each layer aggregates features from a node's neighbours (via the adjacency multiplication) and then projects them to a new feature space. Stacking these allows the model to capture multi-hop structural patterns in the brain graph.

---

### 3. `GraphPool` — Learnable Top-k Pooling (`ops.py`)

At each encoder step, `GraphPool` **coarsens** the graph by selecting the `k` most "important" nodes:

1. A linear layer projects each node's feature vector to a scalar score.
2. A sigmoid squashes scores to `(0, 1)` (divided by 100 to keep scores soft).
3. The top `k × N` nodes by score are kept; the rest are discarded.
4. Kept node features are scaled by their scores (a soft gate that lets gradients flow back through the selection).
5. The adjacency matrix is subsampled to match the retained nodes.

This is the mechanism that lets the U-Net path operate at multiple resolutions. By compressing the graph, later layers see broader structural context rather than just local neighbourhoods.

---

### 4. `GraphUnpool` — Unpooling (`ops.py`)

The inverse of `GraphPool`. Given the indices that were kept during pooling, it reconstructs a full-size node feature matrix by placing computed features back at their original positions and zero-padding the discarded positions. This allows the decoder path to restore spatial/structural resolution.

---

### 5. `GraphUnet` — Hierarchical Encoder–Decoder (`ops.py`)

A graph analogue of the U-Net architecture from image segmentation, applied here to extract rich multi-scale features from the LR connectome.

**Structure:**

```
start_gcn  (in_dim → 320)
│
├── [Encoder] for each pooling ratio k_i:
│     down_gcn_i  (320 → 320)
│     GraphPool_i         ← coarsen graph, save adjacency + indices
│
├── bottom_gcn  (320 → 320)   ← bottleneck (most compressed)
│
└── [Decoder] for each level (reverse order):
      GraphUnpool_i       ← restore original node count
      up_gcn_i  (320 → 320)
      skip connection     ← add encoder output (residual)

cat([decoder_out, start_gcn_out])   ← concatenate with initial features
end_gcn  (640 → out_dim)
```

**Why U-Net?** The encoder path captures global, long-range connectivity patterns (coarser graphs = broader context). The decoder path brings those patterns back to full resolution. Skip connections between encoder and decoder layers prevent the loss of fine-grained local detail that would otherwise be discarded during pooling. This combination gives the model access to both local and global brain topology simultaneously.

---

### 6. `GSRLayer` — Spectral Graph Super-Resolution (`layers.py`)

This is the core novelty of the architecture. It performs the actual resolution jump from the LR graph space (160 nodes) to the HR graph space (268 nodes) using **spectral graph theory**.

**Forward pass:**

1. Compute the eigendecomposition of the normalised LR adjacency: `A = U Λ U^T`
   (`torch.linalg.eigh` — efficient for real symmetric matrices)
2. Construct a "super-resolution" basis by stacking two identity matrices vertically: `s_d = [I; I]` giving a `(2·lr_dim × lr_dim)` matrix. This doubles the spectral basis, providing enough dimensions to map from LR to HR space.
3. Apply the learned weight matrix `W` (shape `hr_dim × 2·lr_dim`) to project into HR space: `f_d = |W · s_d · U^T · X|`
4. Enforce a valid adjacency: fill the diagonal with 1 (self-loops).
5. Produce the HR node feature matrix: `Z = |f_d · f_d^T|`, symmetrised and diagonal-filled.

The learned weight matrix `W` (initialised with Glorot uniform for numerical stability) is what the model trains to understand how LR spectral structure maps to HR spectral structure. The spectral approach is principled: it respects the graph's underlying geometry rather than treating the adjacency as a flat image.

---

### 7. `GraphConvolution` — HR Graph Refinement (`layers.py`)

Two stacked GCN layers (Kipf & Welling style) applied after the super-resolution step:

```
output = ReLU( A · X · W )
```

- `gc1`: `hr_dim → hidden_dim` with ReLU
- `gc2`: `hidden_dim → hr_dim` with ReLU

These layers refine the coarsely super-resolved HR adjacency. The GSRLayer produces an initial estimate of the HR graph, but it may still contain artifacts. The GCN layers smooth and propagate features over the estimated HR structure, allowing the model to correct local inconsistencies by looking at the neighbourhood structure of each node. Xavier uniform initialisation keeps activations well-scaled throughout training.

---

### 8. `Dense` — Learnable Linear Layer (`model.py`)

A simple `X · W` multiplication with a trainable weight matrix, initialised from a normal distribution (parameterised by `args.mean_dense` and `args.std_dense`). Used as the building block for the Discriminator. Unlike `nn.Linear`, it has no bias term — this keeps the discriminator's decision boundary centred at the origin, which can stabilise GAN training.

---

### 9. `Discriminator` — Adversarial Validator (`model.py`)

```
inputs (268×268)  →  Dense → ReLU → Dense → ReLU → Dense → Sigmoid → scalar ∈ (0,1)
```

A three-layer MLP that outputs a probability: "is this a real HR connectome or a generated one?" During training, the discriminator is trained to distinguish ground-truth HR adjacency matrices from those generated by `AGSRNet`. This adversarial signal pushes `AGSRNet` to produce outputs that are not just numerically close to the target, but also **structurally plausible** — matching the statistical properties of real brain graphs.

`torch.abs` on the output ensures the discriminator never outputs negative probabilities despite floating-point noise.

---

### 10. `gaussian_noise_layer` — Stochastic Regularisation (`model.py`)

Adds Gaussian noise (mean/std from `args`) to an adjacency matrix, then:
- Takes absolute values (adjacency must be non-negative)
- Symmetrises: `(Z + Z^T) / 2`
- Fills diagonal with 1 (self-loops)

Applied to the ground-truth HR adjacency during training before feeding it to the discriminator. This prevents the discriminator from memorising exact values in the training set, forcing it to learn structural properties rather than numerical fingerprints — a standard technique for stabilising GAN training.

---

## `AGSRNet` — Putting It All Together (`model.py`)

```python
AGSRNet(ks, args)
    ├── GraphUnet(ks, lr_dim, hr_dim)   # multi-scale LR feature extractor
    ├── GSRLayer(hr_dim)                # spectral upsampling to HR
    ├── GraphConvolution(hr_dim → hidden_dim)  # HR refinement layer 1
    └── GraphConvolution(hidden_dim → hr_dim)  # HR refinement layer 2
```

**Forward pass summary:**
1. Normalise the LR adjacency.
2. Build an identity matrix as initial node features (`I`, shape `lr_dim × lr_dim`).
3. Run `GraphUnet` to extract hierarchical features → `net_outs`.
4. Run `GSRLayer` on the normalised LR adjacency and `net_outs` → initial HR adjacency `outputs` and feature matrix `Z`.
5. Run two `GraphConvolution` layers using `Z` as features and `outputs` as the graph structure → `hidden2`.
6. Symmetrise and set self-loops: `(z + z^T) / 2`, `fill_diagonal(1)`.
7. Return `|z|` as the predicted HR adjacency.

The model returns four tensors to support multi-term loss computation during training: the final prediction, intermediate U-Net output, initial GCN output, and the GSRLayer adjacency.

---

## Summary Table

| Component | File | Role |
|---|---|---|
| `normalize_adj_torch` | `preprocessing.py` | Symmetric adjacency normalisation |
| `GCN` | `ops.py` | Basic graph convolution block |
| `GraphPool` | `ops.py` | Learnable top-k graph coarsening |
| `GraphUnpool` | `ops.py` | Restore pooled nodes to full size |
| `GraphUnet` | `ops.py` | Hierarchical encoder-decoder feature extractor |
| `GSRLayer` | `layers.py` | Spectral super-resolution (LR → HR) |
| `GraphConvolution` | `layers.py` | HR graph refinement (Kipf & Welling GCN) |
| `Dense` | `model.py` | Bias-free linear layer for discriminator |
| `Discriminator` | `model.py` | Adversarial realism checker |
| `gaussian_noise_layer` | `model.py` | Noise augmentation for GAN stability |
| `AGSRNet` | `model.py` | Full model combining all of the above |
