"""
STP-GSR: Strongly Topology-Preserving GNN for Brain Graph Super-Resolution
===========================================================================
Implementation based on:
    Singh & Rekik, "Strongly Topology-preserving GNNs for Brain Graph
    Super-resolution", PRIME-MICCAI 2024. arXiv:2411.02525

Fixes over v1
-------------
1. DualGraphLearner hidden dim expanded: 1->16->1 instead of 1->1.
   The single-feature bottleneck had near-zero capacity causing collapsed output.

2. primal_to_dual / dual_to_primal replaced with vectorised torch ops.
   Python loops over 35778 elements were extremely slow and also broke
   autograd in subtle ways.

3. GraphNorm replaced with LayerNorm — InstanceNorm1d with a single sample
   has undefined behaviour and was causing NaN in PCC/JSD.

4. Learning rate lowered to 0.0005 in train_stpgsr.py — 0.005 caused the
   model to find a flat minimum within ~50 epochs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import dense_to_sparse


class GraphTransformerBlock(nn.Module):
    """
    Graph Transformer Block (GTB).
    Multi-head attention via TransformerConv + LayerNorm + ReLU + residual.
    """

    def __init__(self, in_dim, out_dim, num_heads=4, dropout=0.2):
        super().__init__()
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"
        self.conv = TransformerConv(
            in_channels=in_dim,
            out_channels=out_dim // num_heads,
            heads=num_heads,
            dropout=dropout,
            concat=True,
            beta=True,
        )
        self.norm = nn.LayerNorm(out_dim)
        self.act = nn.ReLU()
        self.res_proj = (
            nn.Linear(in_dim, out_dim, bias=False)
            if in_dim != out_dim else nn.Identity()
        )

    def forward(self, x, edge_index):
        out = self.conv(x, edge_index)
        out = self.norm(out + self.res_proj(x))
        return self.act(out)


class TargetEdgeInitializer(nn.Module):
    """
    Stage A: distil LR source graph info into initial HR edge features.

    X0_s = A_s  (n_s x n_s, adjacency rows as node features)
    X1_s = GTB(X0_s)        -> (n_s, n_t)
    X0_t = X1_s^T @ X1_s   -> (n_t, n_t), min-max normalised to [0,1]
    """

    def __init__(self, n_source=160, n_target=268, num_heads=4, dropout=0.2):
        super().__init__()
        self.gtb = GraphTransformerBlock(
            in_dim=n_source, out_dim=n_target,
            num_heads=num_heads, dropout=dropout,
        )

    def forward(self, A_s, edge_index_s):
        X1_s = self.gtb(A_s, edge_index_s)          # (n_s, n_t)
        X0_t = X1_s.t() @ X1_s                      # (n_t, n_t)
        x_min, x_max = X0_t.min(), X0_t.max()
        return (X0_t - x_min) / (x_max - x_min + 1e-8)


class DualGraphLearner(nn.Module):
    """
    Stage B: edge regression via primal-dual graph duality.

    Primal2Dual -> GTB (1->hidden->1) in dual space -> Dual2Primal.
    Dual adjacency is built once and cached using vectorised ops.
    """

    def __init__(self, n_target=268, hidden_dim=16, dropout=0.2):
        super().__init__()
        self.n_target = n_target
        self.n_dual = n_target * (n_target - 1) // 2

        self.gtb_in = GraphTransformerBlock(
            in_dim=1, out_dim=hidden_dim, num_heads=1, dropout=dropout)
        self.gtb_out = GraphTransformerBlock(
            in_dim=hidden_dim, out_dim=1, num_heads=1, dropout=dropout)

        self._dual_edge_index = None
        self._triu_row = None
        self._triu_col = None

    # --- index helpers ---

    def _build_triu_indices(self, device):
        """Column-major upper-tri indices matching MatrixVectorizer order."""
        rows, cols = [], []
        for c in range(self.n_target):
            for r in range(c):
                rows.append(r); cols.append(c)
        self._triu_row = torch.tensor(rows, dtype=torch.long, device=device)
        self._triu_col = torch.tensor(cols, dtype=torch.long, device=device)

    def _get_triu(self, device):
        if self._triu_row is None:
            self._build_triu_indices(device)
        return self._triu_row.to(device), self._triu_col.to(device)

    def _build_dual_edge_index(self, device):
        """
        Vectorised dual (line) graph construction.
        Two dual nodes are connected iff their primal edges share an endpoint.
        """
        print(f"  Building dual graph (n_dual={self.n_dual})...")
        R, C = self._get_triu(device)
        n_dual = R.shape[0]
        chunk = 2000
        src_list, dst_list = [], []
        for start in range(0, n_dual, chunk):
            end = min(start + chunk, n_dual)
            Ri = R[start:end].unsqueeze(1)   # (chunk, 1)
            Ci = C[start:end].unsqueeze(1)
            shared = (Ri == R) | (Ri == C) | (Ci == R) | (Ci == C)
            # remove self-loops
            for local_i, global_i in enumerate(range(start, end)):
                shared[local_i, global_i] = False
            si, sj = shared.nonzero(as_tuple=True)
            src_list.append(si + start)
            dst_list.append(sj)
        self._dual_edge_index = torch.stack(
            [torch.cat(src_list), torch.cat(dst_list)], dim=0)
        print(f"  Dual edge index shape: {self._dual_edge_index.shape}")

    def _get_dual_edge_index(self, device):
        if self._dual_edge_index is None:
            self._build_dual_edge_index(device)
        return self._dual_edge_index.to(device)

    # --- primal <-> dual ---

    def primal_to_dual(self, X0_t):
        row, col = self._get_triu(X0_t.device)
        return X0_t[row, col].unsqueeze(1)      # (n'_t, 1)

    def dual_to_primal(self, X_dual):
        n = self.n_target
        vals = X_dual.squeeze(1)
        row, col = self._get_triu(X_dual.device)
        A_t = torch.zeros(n, n, device=X_dual.device)
        A_t[row, col] = vals
        A_t[col, row] = vals
        return A_t

    def forward(self, X0_t):
        device = X0_t.device
        ei = self._get_dual_edge_index(device)
        X = self.primal_to_dual(X0_t)           # (n'_t, 1)
        X = self.gtb_in(X, ei)                  # (n'_t, hidden_dim)
        X = self.gtb_out(X, ei)                 # (n'_t, 1)
        return F.relu(self.dual_to_primal(X))   # (n_t, n_t), non-negative


class STPGSR(nn.Module):
    """
    Full STP-GSR: TargetEdgeInitializer (Stage A) + DualGraphLearner (Stage B).
    """

    def __init__(
        self,
        n_source=160,
        n_target=268,
        num_heads_primal=4,
        hidden_dim_dual=16,
        dropout=0.2,
    ):
        super().__init__()
        self.target_edge_init = TargetEdgeInitializer(
            n_source=n_source, n_target=n_target,
            num_heads=num_heads_primal, dropout=dropout,
        )
        self.dual_graph_learner = DualGraphLearner(
            n_target=n_target, hidden_dim=hidden_dim_dual, dropout=dropout,
        )

    def forward(self, A_s):
        """A_s: (n_s, n_s) -> A_t: (n_t, n_t)"""
        edge_index_s, _ = dense_to_sparse(A_s)
        X0_t = self.target_edge_init(A_s, edge_index_s)
        return self.dual_graph_learner(X0_t)