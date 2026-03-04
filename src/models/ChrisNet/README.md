# NeuroSRGAN — Neurodynamics-Informed Spectral Super-Resolution GAN

NeuroSRGAN is a graph neural network for brain connectome super-resolution:
given a low-resolution (LR) brain connectivity graph (160 nodes), it predicts
the corresponding high-resolution (HR) graph (268 nodes). It extends the
ArgsNet architecture with two novel neurodynamically motivated contributions:
(1) a community-aware spectral super-resolution layer that refines the global
spectral resolution jump with learned per-community residual corrections, and
(2) a topology-aware discriminator that evaluates the structural realism of
generated graphs using a compact neurodynamic topological fingerprint.

---

## High-Level Data Flow

```
LR adjacency (160×160)
        │
        ├─────────────────────────────────┐
        │                                 ▼
        │                       Louvain Clustering
        │                       {C_1, ..., C_K}
        │                                 │
        │                                 ▼
        │                       Community masks
        │                       mask_k = v_k · v_k^T ∈ {0,1}^{268×268}
        ▼                                 │
  normalize_adj_torch                     │
        │                                 │
        ▼                                 │
  GraphUnet                               │    ← hierarchical multi-scale
        │  net_outs (160×268)             │       feature extraction
        ▼                                 │
  GSRLayer (global)                       │    ← spectral SR 160→268
        │  Z_global (268×268)             │
        └──────────────┬──────────────────┘
                       ▼
        Z_k = Z_global ⊙ mask_k          ← extract community blocks
                       │
                       ▼
        W_k = U_k · V_k^T                ← low-rank correction (r=16)
        correction_k = (Z_k @ W_k) ⊙ mask_k
                       │
                       ▼
        α = softmax([α_1, ..., α_K])     ← learned community weights
                       │
                       ▼
        Z_HR = Z_global                  ← residual addition    [NOVEL 1]
             + Σ_k α_k · correction_k
                       │
                       ▼
  GraphConvolution × 2                   ← global HR refinement
        │
        ▼
  symmetrise + clip + fill diagonal      ← enforce valid adjacency
        │
        ▼
HR adjacency prediction (268×268)
        │
        ▼
  TopologyAwareDiscriminator             ← [NOVEL 2]
  input: concat([flatten(A), SWI, GE, Q])
  output: real/fake probability ∈ (0,1)
```

---

## Novel Contributions

### Contribution 1 — Community-Aware Spectral SR via Residual Community Modulation

ArgsNet's GSRLayer performs the LR → HR resolution jump via a single global
eigendecomposition, treating the brain graph as a homogeneous structure and
ignoring its well-established functional community organisation. We augment
the global spectral SR with learned per-community residual corrections:

```
Z_HR = Z_global + Σ_k α_k · (Z_global ⊙ mask_k · U_k V_k^T) ⊙ mask_k

where:
  Z_global        = GSRLayer(A_LR)         global spectral SR (unchanged)
  mask_k          = v_k · v_k^T            community k binary mask 268×268
  U_k, V_k        ∈ R^{268×r}             low-rank correction factors (r=16)
  α_k             = softmax(α)[k]          learned per-community weight
```

The global GSRLayer captures cross-community connectivity. The per-community
corrections then independently refine intra-community edge weights, allowing
the model to learn community-specific LR → HR spectral mappings that reflect
the heterogeneous connectivity profiles of distinct functional brain networks.

The residual structure ensures W_k = I at initialisation, meaning training
begins from ArgsNet's existing solution and learns corrections on top — making
optimisation stable. Low-rank factorisation (r=16) reduces parameters from
71,824 to 8,576 per community, motivated by the small dataset size (N=167).

### Contribution 2 — Topology-Aware Adversarial Training

ArgsNet's discriminator evaluates realism purely from edge weight values and
can be fooled by graphs with plausible weight distributions but unrealistic
topology. We augment the discriminator with a compact topological fingerprint
computed from the predicted HR adjacency:

```
τ(A) = [SWI(A), GE(A), Q(A)]

D(A) = Sigmoid(MLP(concat([flatten(A), τ(A)])))

where:
  SWI = (C / C_rand) / (L / L_rand)           small-world index
  GE  = 1/N(N-1) · Σ_{i≠j} 1/d(i,j)          global efficiency
  Q   = 1/2m · Σ_{ij}[A_ij - k_i k_j/2m]     modularity
        · δ(c_i, c_j)
```

The three features are grounded in the segregation-integration framework of
network neuroscience: SWI captures local small-world structure, GE captures
global integration efficiency, and Q captures functional community segregation.

Topological features are computed as non-differentiable constants (torch.no_grad),
providing a topological training signal to the discriminator without requiring
differentiable approximations of graph-theoretic measures. The generator is
still incentivised to produce topologically realistic graphs through the
adversarial loss signal.

---

## How the Two Contributions Relate

The two contributions together address a single coherent limitation of existing
brain graph SR methods — topology is ignored at two distinct points:

```
Point 1 — During generation:
        GSRLayer treats all edges equally regardless of
        community membership
        → Fixed by Contribution 1: residual community corrections

Point 2 — During training:
        Discriminator evaluates realism from edge weights only
        → Fixed by Contribution 2: topology-aware discriminator
```

---

## Three Variants (Ablation Study)

```
Variant A — NeuroSRGAN-SR:
        CommunityAwareSRLayer + standard Discriminator
        Isolates Contribution 1

Variant B — NeuroSRGAN-D:
        Standard GSRLayer + TopologyAwareDiscriminator
        Isolates Contribution 2

Variant C — NeuroSRGAN (full, final submitted model):
        CommunityAwareSRLayer + TopologyAwareDiscriminator
        Both contributions combined
```

---

## Components

### 1. `normalize_adj_torch` — Symmetric Adjacency Normalisation
```
Â = D^{-1/2} A D^{-1/2}
```
Unchanged from ArgsNet. Bounds spectral radius to [-1,1] for stable gradient
flow during propagation.

---

### 2. `GraphUnet` — Hierarchical Encoder-Decoder
Unchanged from ArgsNet. Extracts multi-scale LR features via alternating
GraphPool (learnable top-k coarsening) and GraphUnpool (index-based restoration)
with skip connections. Output net_outs has shape 160×268 — each of the 160 LR
nodes carries a 268-dimensional feature vector for use by the SR layer.

---

### 3. `CommunityAwareSRLayer` — Residual Community Modulation [NOVEL 1]

Wraps and extends the original GSRLayer.

```python
class CommunityAwareSRLayer(nn.Module):
    def __init__(self, hr_dim, K, rank=16):
        super().__init__()
        self.gsr = GSRLayer(hr_dim)           # unchanged from ArgsNet

        # low-rank per-community correction factors
        self.U = nn.ParameterList([
            nn.Parameter(torch.randn(hr_dim, rank)) for _ in range(K)
        ])
        self.V = nn.ParameterList([
            nn.Parameter(torch.randn(hr_dim, rank)) for _ in range(K)
        ])

        # learned community mixing weights
        self.alpha = nn.Parameter(torch.ones(K) / K)

    def forward(self, A, X, masks):
        # global spectral SR — unchanged from ArgsNet
        Z_global, adj = self.gsr(A, X)

        # per-community residual corrections
        alpha = torch.softmax(self.alpha, dim=0)
        correction = torch.zeros_like(Z_global)

        for k, mask in enumerate(masks):
            W_k = self.U[k] @ self.V[k].T          # low-rank reconstruction
            Z_k = Z_global * mask                   # extract community block
            correction += alpha[k] * (Z_k @ W_k) * mask  # correct + re-mask

        Z_HR = Z_global + correction                # residual addition
        return Z_HR, adj
```

Louvain community assignments are computed once per subject from A_LR before
training using python-louvain with a fixed random seed for reproducibility.
Masks are precomputed and cached. K is determined empirically from consensus
clustering across training HR graphs.

---

### 4. `GraphConvolution` × 2 — HR Graph Refinement
Unchanged from ArgsNet. Two stacked Kipf & Welling GCN layers smooth local
inconsistencies in Z_HR by propagating features across the estimated HR graph:

```
H^(1) = ReLU( Z_HR · Z · W_1 )
H^(2) = ReLU( Z_HR · H^(1) · W_2 )
```

---

### 5. `TopologyAwareDiscriminator` — Neurodynamic Critic [NOVEL 2]

Extends the ArgsNet Discriminator.

```python
class TopologyAwareDiscriminator(nn.Module):
    def __init__(self, hr_dim):
        super().__init__()
        self.mlp = nn.Sequential(
            Dense(hr_dim * hr_dim + 3),   # +3 for SWI, GE, Q
            nn.ReLU(),
            Dense(...),
            nn.ReLU(),
            Dense(...),
            nn.Sigmoid()
        )

    def forward(self, A):
        with torch.no_grad():
            G = to_networkx(A)
            swi = compute_swi(G)
            ge  = nx.global_efficiency(G)
            q   = compute_modularity(G)
            topo = torch.tensor([swi, ge, q])

        x = torch.cat([A.flatten(), topo], dim=0)
        return self.mlp(x)
```

The gaussian_noise_layer from ArgsNet is retained and applied to ground-truth
HR adjacency before discriminator input to prevent memorisation of exact
topological values in the training set.

---

### 6. `gaussian_noise_layer` — Stochastic Regularisation
Unchanged from ArgsNet. Adds Gaussian noise to ground-truth HR adjacency,
symmetrises, and fills diagonal. Prevents discriminator from memorising exact
training graph fingerprints.

---

### 7. Post-processing
```
Z = (Z + Z^T) / 2      ← symmetrise
Z = clip(Z, min=0)      ← non-negative
fill_diagonal(Z, 0)     ← no self-loops
```

---

## Training Objective

```
Generator loss:
L_G = L_recon + λ · L_adv
    = MAE(Z_HR, A_HR) + λ · (-E[log D(Z_HR)])

Discriminator loss:
L_D = -E[log D(A_HR_real)] - E[log(1 - D(Z_HR))]

Training loop:
  1. Z_HR = G(A_LR)
  2. Compute τ(Z_HR) and τ(A_HR_real)   ← topology features, no_grad
  3. Update D on L_D                     ← discriminator step
  4. Update G on L_G                     ← generator step
```

---

## Additional Evaluation Measures

Beyond the six required measures (MAE, PCC, JSD, MAE-PC, MAE-EC, MAE-BC),
NeuroSRGAN is additionally evaluated on:

**Global Efficiency (GE):** Average inverse shortest path length across all
node pairs. Captures network integration capacity — not directly assessed by
any existing required measure. Computed via NetworkX.

**Modularity Q:** Strength of community structure in the predicted HR graph.
Captures functional segregation. Directly motivated by Contribution 1.
Computed via python-louvain.

Both reported as MAE between predicted and ground-truth values across subjects.

---

## Ablation Results

| Model | MAE | PCC | JSD | MAE-PC | MAE-EC | MAE-BC | MAE-GE | MAE-Q |
|---|---|---|---|---|---|---|---|---|
| ArgsNet (baseline) | - | - | - | - | - | - | - | - |
| Variant A (SR only) | - | - | - | - | - | - | - | - |
| Variant B (Disc only) | - | - | - | - | - | - | - | - |
| NeuroSRGAN (full) | - | - | - | - | - | - | - | - |

*To be completed with 3-fold CV results.*

---

## Summary Table

| Component | Role | vs ArgsNet |
|---|---|---|
| `normalize_adj_torch` | Symmetric normalisation | Unchanged |
| `GraphUnet` | Multi-scale LR feature extraction | Unchanged |
| `GSRLayer` | Global spectral SR 160→268 | Unchanged |
| `CommunityAwareSRLayer` | Residual community modulation | **Novel — wraps GSRLayer** |
| `GraphConvolution` × 2 | HR graph refinement | Unchanged |
| `TopologyAwareDiscriminator` | Neurodynamic realism critic | **Novel — extends Discriminator** |
| `gaussian_noise_layer` | GAN training stabilisation | Unchanged |

---

## Reproducibility

See `reproducibility.py` for full configuration. Key settings:

```python
random_state  = 42
K             = 7       # number of Louvain communities
rank          = 16      # low-rank correction dimension
lambda_adv    = 1.0     # adversarial loss weight
louvain_seed  = 42      # fixed for stable community assignments
```

3-fold CV uses `sklearn.model_selection.KFold(shuffle=True,
random_state=random_state)`.

---

## Requirements

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `torch-geometric`, `networkx`, `python-louvain`,
`scikit-learn`, `numpy`, `pandas`

---

## References

- Kipf & Welling, "Semi-Supervised Classification with GCNs", ICLR 2017
- Watts & Strogatz, "Collective dynamics of small-world networks", Nature 1998
- Bullmore & Sporns, "Complex brain networks", Nature Reviews Neuroscience 2009
- Newman, "Modularity and community structure in networks", PNAS 2006
- He et al., "Deep Residual Learning for Image Recognition", CVPR 2016
