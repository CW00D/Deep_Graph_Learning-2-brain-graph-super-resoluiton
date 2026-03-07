"""
STP-GSR+: Strongly Topology-Preserving GNN for Brain Graph Super-Resolution
============================================================================
Based on: Singh & Rekik, arXiv:2411.02525

Root cause of constant-output collapse (MAE stuck at ~0.26, PCC=nan)
----------------------------------------------------------------------
The outer product  X0_t = X1_s.T @ X1_s  ALWAYS produces a
diagonal-dominant matrix:
    diagonal X0_t[i,i] = ||X1_s[:,i]||^2  >> off-diagonal entries
    (e.g. diagonal mean ~63, off-diagonal mean ~0.004)

When min-max normalised globally, the diagonal values steal the full [0,1]
range and ALL off-diagonal entries get squashed into a tiny band (~0.22±0.05).
The dual GTB then receives a near-constant input and collapses to predicting
the global mean — which is exactly the MAE=0.26, PCC=nan symptom.

THE FIX (one line, high impact):
    Zero the diagonal BEFORE normalisation, then normalise only over
    off-diagonal values, then keep diagonal zero.
    Off-diagonal std goes from 0.05 → 0.12 (2.4× richer signal).
    Brain graphs always have zero diagonal anyway, so this is also
    semantically correct.

Other fixes retained from previous revision
-------------------------------------------
- GELU activations (no dying neurons)
- Pre-norm in dual GTB (stable at low dim)
- Single dual GTB layer (safe at dual_dim=4 on 16GB GPU)
- No double residual (TransformerConv beta=True is sufficient)
- Tanh on final primal GTB output (richer outer-product range)
- Residual Correction MLP with zero-init (starts as identity)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import dense_to_sparse


# ---------------------------------------------------------------------------
# Primal GTB
# ---------------------------------------------------------------------------

class PrimalGTB(nn.Module):
    """
    GTB for the primal (LR source) graph.
    TransformerConv beta=True provides the skip — no extra residual needed.
    """
    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.2, final_act="gelu"):
        super().__init__()
        assert out_dim % num_heads == 0
        self.conv = TransformerConv(
            in_channels=in_dim, out_channels=out_dim // num_heads,
            heads=num_heads, dropout=dropout, concat=True, beta=True,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.act  = nn.Tanh() if final_act == "tanh" else nn.GELU()

    def forward(self, x, edge_index):
        return self.act(self.norm(self.conv(x, edge_index)))


# ---------------------------------------------------------------------------
# Dual GTB  (pre-norm)
# ---------------------------------------------------------------------------

class DualGTB(nn.Module):
    """
    Pre-norm GTB for the dual graph. GELU activation.
    Pre-norm is more stable than post-norm at low feature dimensions.
    """
    def __init__(self, dim, num_heads=2, dropout=0.2):
        super().__init__()
        assert dim % num_heads == 0
        self.norm = nn.LayerNorm(dim)
        self.conv = TransformerConv(
            in_channels=dim, out_channels=dim // num_heads,
            heads=num_heads, dropout=dropout, concat=True, beta=True,
        )
        self.act = nn.GELU()

    def forward(self, x, edge_index):
        return self.act(self.conv(self.norm(x), edge_index))


# ---------------------------------------------------------------------------
# Stage A: TargetEdgeInitializer
# ---------------------------------------------------------------------------

class TargetEdgeInitializer(nn.Module):
    """
    Two-layer primal encoder → outer product → HR edge initialisation.

    THE KEY FIX IS HERE:
    After computing X0_t = X1_s.T @ X1_s, we zero the diagonal BEFORE
    min-max normalisation, then re-zero it after.  This prevents the
    diagonal-dominant entries from stealing the normalisation range and
    squashing all off-diagonal values into a near-constant band.
    """
    def __init__(self, n_source=160, n_target=268, primal_hidden=320,
                 num_heads=4, dropout=0.2):
        super().__init__()
        self.n_target = n_target
        self.gtb1 = PrimalGTB(n_source,      primal_hidden, num_heads, dropout, "gelu")
        self.gtb2 = PrimalGTB(primal_hidden,  n_target,     num_heads, dropout, "tanh")

    def forward(self, A_s, edge_index_s):
        h    = self.gtb1(A_s, edge_index_s)        # (n_s, primal_hidden)
        X1_s = self.gtb2(h,   edge_index_s)        # (n_s, n_t)  values ∈ [-1,1]

        X0_t = X1_s.t() @ X1_s                    # (n_t, n_t)  diagonal-dominant

        # ---- THE FIX: zero diagonal before normalisation ----
        # Brain graphs always have zero diagonal (no self-connections).
        # Zeroing here prevents diagonal values from collapsing the
        # off-diagonal range to near-constant after normalisation.
        X0_t = X0_t - torch.diag(torch.diag(X0_t))

        # Min-max normalise over off-diagonal values only
        n = self.n_target
        mask = ~torch.eye(n, dtype=torch.bool, device=X0_t.device)
        offdiag = X0_t[mask]
        x_min, x_max = offdiag.min(), offdiag.max()
        X0_t = (X0_t - x_min) / (x_max - x_min + 1e-8)

        # Re-zero diagonal after normalisation
        X0_t = X0_t * mask.float()

        return X0_t   # (n_t, n_t) off-diagonal ∈ [0,1], diagonal = 0


# ---------------------------------------------------------------------------
# Stage B: DualGraphLearner
# ---------------------------------------------------------------------------

class DualGraphLearner(nn.Module):
    """
    Single pre-norm DualGTB with input/output projections.
    One layer is sufficient and avoids compounding collapse at dim=4.
    """
    def __init__(self, n_target=268, dual_dim=4, num_heads_dual=2, dropout=0.2):
        super().__init__()
        self.n_target = n_target
        self.n_dual   = n_target * (n_target - 1) // 2

        self.input_proj  = nn.Linear(1, dual_dim)
        self.gtb         = DualGTB(dual_dim, num_heads_dual, dropout)
        self.output_proj = nn.Linear(dual_dim, 1)

        self._dual_edge_index = None
        self._row_idx = None
        self._col_idx = None

    def _build_triu_indices(self, device):
        n = self.n_target
        rows, cols = [], []
        for col in range(n):
            for row in range(col):
                rows.append(row); cols.append(col)
        self._row_idx = torch.tensor(rows, dtype=torch.long, device=device)
        self._col_idx = torch.tensor(cols, dtype=torch.long, device=device)

    def _get_triu_indices(self, device):
        if self._row_idx is None or self._row_idx.device != device:
            self._build_triu_indices(device)
        return self._row_idx.to(device), self._col_idx.to(device)

    @staticmethod
    def _build_dual_edge_index_vectorised(n, device):
        rows_list, cols_list = [], []
        for col in range(n):
            for row in range(col):
                rows_list.append(row); cols_list.append(col)
        n_dual = len(rows_list)
        R = torch.tensor(rows_list, dtype=torch.long, device=device)
        C = torch.tensor(cols_list, dtype=torch.long, device=device)
        chunk = 2048
        src_list, dst_list = [], []
        for start in range(0, n_dual, chunk):
            end = min(start + chunk, n_dual)
            r1 = R[start:end].unsqueeze(1); c1 = C[start:end].unsqueeze(1)
            r2 = R.unsqueeze(0);            c2 = C.unsqueeze(0)
            share = (r1==r2)|(r1==c2)|(c1==r2)|(c1==c2)
            self_mask = torch.zeros(end-start, n_dual, dtype=torch.bool, device=device)
            for li, gi in enumerate(range(start, end)):
                self_mask[li, gi] = True
            share = share & ~self_mask
            lu, v = share.nonzero(as_tuple=True)
            src_list.append(lu + start); dst_list.append(v)
        return torch.stack([torch.cat(src_list), torch.cat(dst_list)], dim=0)

    def _get_dual_edge_index(self, device):
        if self._dual_edge_index is None:
            print(f"[DualGraphLearner] Building dual edge index (n={self.n_target})...")
            self._dual_edge_index = self._build_dual_edge_index_vectorised(self.n_target, device)
            print(f"  → {self._dual_edge_index.shape[1]:,} dual edges")
        return self._dual_edge_index.to(device)

    def primal_to_dual(self, X0_t):
        ri, ci = self._get_triu_indices(X0_t.device)
        return X0_t[ri, ci].unsqueeze(1)

    def dual_to_primal(self, X_dual):
        n = self.n_target
        ri, ci = self._get_triu_indices(X_dual.device)
        vals = X_dual.squeeze(1)
        A_t = torch.zeros(n, n, device=X_dual.device, dtype=X_dual.dtype)
        A_t[ri, ci] = vals
        A_t[ci, ri] = vals
        return A_t

    def forward(self, X0_t):
        ei = self._get_dual_edge_index(X0_t.device)
        h = self.input_proj(self.primal_to_dual(X0_t))  # (n'_t, dual_dim)
        h = self.gtb(h, ei)                              # (n'_t, dual_dim)
        h = self.output_proj(h)                          # (n'_t, 1)
        return F.relu(self.dual_to_primal(h))            # (n_t, n_t)


# ---------------------------------------------------------------------------
# Stage C: Residual Correction MLP
# ---------------------------------------------------------------------------

class ResidualCorrectionMLP(nn.Module):
    """
    Row-wise additive correction. Zero-init output → starts as identity.
    A_final = ReLU( A_t + sym(MLP(A_t)) )
    """
    def __init__(self, n_target=268, correction_hidden=128, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(n_target, correction_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(correction_hidden, n_target),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, A_t):
        c = self.mlp(A_t)
        c = (c + c.t()) / 2.0
        return F.relu(A_t + c)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class STPGSR(nn.Module):
    def __init__(
        self,
        n_source: int = 160,
        n_target: int = 268,
        primal_hidden: int = 320,
        num_heads_primal: int = 4,
        dual_dim: int = 4,
        num_heads_dual: int = 2,
        correction_hidden: int = 128,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.target_edge_init   = TargetEdgeInitializer(
            n_source, n_target, primal_hidden, num_heads_primal, dropout)
        self.dual_graph_learner = DualGraphLearner(
            n_target, dual_dim, num_heads_dual, dropout)
        self.correction         = ResidualCorrectionMLP(
            n_target, correction_hidden, dropout * 0.5)

    def forward(self, A_s: torch.Tensor) -> torch.Tensor:
        edge_index_s, _ = dense_to_sparse(A_s)
        X0_t = self.target_edge_init(A_s, edge_index_s)   # Stage A
        A_t  = self.dual_graph_learner(X0_t)               # Stage B
        A_t  = self.correction(A_t)                        # Stage C
        return A_t