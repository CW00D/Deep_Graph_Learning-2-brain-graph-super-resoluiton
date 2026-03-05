"""
STP-GSR: Strongly Topology-Preserving GNN for Brain Graph Super-Resolution
===========================================================================
Implementation based on:
    Singh & Rekik, "Strongly Topology-preserving GNNs for Brain Graph
    Super-resolution", PRIME-MICCAI 2024. arXiv:2411.02525

Architecture summary
--------------------
The model operates in two stages:

  A) TargetEdgeInitializer
     - Takes LR source graph (160x160) as input
     - Runs a Graph Transformer Block (GTB) to produce enriched node embeddings
     - Uses outer product of node embeddings to initialise HR edge features (268x268)

  B) DualGraphLearner
     - Primal2Dual: flattens upper triangle of HR edge matrix -> dual node features
       (shape: [n_t*(n_t-1)/2, 1] = [35778, 1])
     - Constructs sparse dual adjacency (edges share a node in the HR primal graph)
     - Runs a second GTB in dual space to refine edge features
     - Dual2Primal: maps dual node features back to symmetric HR adjacency matrix

The whole pipeline is trained end-to-end with L1 loss.

Performance notes
-----------------
The dual edge index is built once per unique n_target using a vectorised
GPU broadcast and cached at module level — it is never rebuilt across
samples, epochs, or folds.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import dense_to_sparse

# ---------------------------------------------------------------------------
# Module-level cache: dual edge index is fixed for a given n_target and is
# shared across all DualGraphLearner instances with the same n_target.
# Built once with a vectorised GPU broadcast, then reused forever.
# ---------------------------------------------------------------------------
_DUAL_EDGE_INDEX_CACHE: dict[int, torch.Tensor] = {}


def _build_dual_edge_index(n_target: int, device: torch.device) -> torch.Tensor:
    """
    Vectorised construction of the dual (line) graph edge index for a
    complete undirected graph on n_target nodes.

    Two dual nodes i and j are connected iff their corresponding primal
    edges share an endpoint. Dual node k corresponds to the k-th entry
    of the row-major upper-triangular vectorisation of the n_target x
    n_target adjacency matrix (torch.triu_indices order).

    Built on CPU to avoid the large intermediate tensors on the GPU, then
    moved to the requested device.

    Returns
    -------
    edge_index : (2, E_dual)  long tensor on `device`
    """
    print(f"[DualGraphLearner] Building dual edge index for n_target={n_target} "
          f"(one-time cost)...")

    # Upper-triangle indices — shape (n_dual,) each
    rows, cols = torch.triu_indices(n_target, n_target, offset=1)  # CPU
    n_dual = rows.shape[0]  # n_target*(n_target-1)//2

    # Broadcast comparison: (n_dual, n_dual) boolean matrices
    # Two dual nodes i,j share an endpoint iff rows[i]==rows[j] or
    # rows[i]==cols[j] or cols[i]==rows[j] or cols[i]==cols[j]
    r = rows.unsqueeze(1).expand(n_dual, n_dual)   # (n_dual, n_dual)
    c = cols.unsqueeze(1).expand(n_dual, n_dual)
    r2 = rows.unsqueeze(0).expand(n_dual, n_dual)
    c2 = cols.unsqueeze(0).expand(n_dual, n_dual)

    shared = (r == r2) | (r == c2) | (c == r2) | (c == c2)
    shared.fill_diagonal_(False)  # no self-loops

    src, dst = shared.nonzero(as_tuple=True)
    edge_index = torch.stack([src, dst]).to(device)

    print(f"[DualGraphLearner]   -> dual nodes: {n_dual}, dual edges: {src.shape[0]}")
    return edge_index


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class GraphNorm(nn.Module):
    """
    Layer normalisation over node features.
    Works for arbitrary (N, F) inputs with no shape gymnastics.
    """
    def __init__(self, num_features: int):
        super().__init__()
        self.norm = nn.LayerNorm(num_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, F)
        return self.norm(x)


class GraphTransformerBlock(nn.Module):
    """
    Graph Transformer Block (GTB) as defined in STP-GSR.

    Multi-head graph transformer attention (TransformerConv) followed by
    GraphNorm and ReLU.

    Parameters
    ----------
    in_dim    : input node feature dimension
    out_dim   : output node feature dimension (must be divisible by num_heads)
    num_heads : number of attention heads
    dropout   : dropout on attention weights
    edge_dim  : edge feature dimension (None = no edge features)
    """
    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_heads: int = 4,
        dropout: float = 0.2,
        edge_dim: int = None,
    ):
        super().__init__()
        assert out_dim % num_heads == 0, \
            f"out_dim ({out_dim}) must be divisible by num_heads ({num_heads})"

        self.conv = TransformerConv(
            in_channels=in_dim,
            out_channels=out_dim // num_heads,
            heads=num_heads,
            dropout=dropout,
            edge_dim=edge_dim,
            concat=True,  # concatenate heads -> out_dim total
            beta=True,    # gated skip connection
        )
        self.norm = GraphNorm(out_dim)
        self.act = nn.ReLU()

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        x          : (N, in_dim)
        edge_index : (2, E)
        edge_attr  : (E, edge_dim) optional
        -> (N, out_dim)
        """
        x_out = self.conv(x, edge_index, edge_attr=edge_attr)
        x_out = self.norm(x_out)
        x_out = self.act(x_out)
        return x_out


# ---------------------------------------------------------------------------
# Stage A
# ---------------------------------------------------------------------------

class TargetEdgeInitializer(nn.Module):
    """
    Stage A of STP-GSR.

    Processes the LR source graph through a GTB to produce enriched node
    embeddings, then computes a scalar HR edge feature matrix via outer
    product + min-max normalisation.

      X0_s = A_s                        (n_s, n_s)  — adjacency as node features
      X1_s = GTB(X0_s, edge_index_s)    (n_s, n_t)
      X0_t = normalise(X1_s^T @ X1_s)  (n_t, n_t)
    """
    def __init__(
        self,
        n_source: int = 160,
        n_target: int = 268,
        hidden_dim: int = 268,
        num_heads: int = 4,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_source = n_source
        self.n_target = n_target

        self.gtb = GraphTransformerBlock(
            in_dim=n_source,
            out_dim=n_target,
            num_heads=num_heads,
            dropout=dropout,
        )

    def forward(
        self,
        A_s: torch.Tensor,
        edge_index_s: torch.Tensor,
    ) -> torch.Tensor:
        """
        A_s          : (n_s, n_s)  LR adjacency used as node features
        edge_index_s : (2, E_s)    LR edge index in COO format
        -> X0_t      : (n_t, n_t)  initial HR edge feature matrix in [0, 1]
        """
        X1_s = self.gtb(A_s, edge_index_s)          # (n_s, n_t)
        X0_t = X1_s.t() @ X1_s                       # (n_t, n_t)

        # Min-max normalisation to [0, 1]
        x_min = X0_t.min()
        x_max = X0_t.max()
        X0_t = (X0_t - x_min) / (x_max - x_min + 1e-8)

        return X0_t


# ---------------------------------------------------------------------------
# Stage B
# ---------------------------------------------------------------------------

class DualGraphLearner(nn.Module):
    """
    Stage B of STP-GSR.

    Lifts the HR edge feature matrix into the dual (line) graph, runs a GTB
    in dual space to refine edge features, then maps back to the primal.

      Primal2Dual : upper-tri(X0_t) -> X_dual  (n_dual, 1)
      GTB_dual    : X_dual -> X_dual_updated    (n_dual, 1)
      Dual2Primal : X_dual_updated -> A_t       (n_t, n_t)

    The dual adjacency (two dual nodes connected iff their primal edges share
    an endpoint) is topology-only — it does not depend on edge weights — so
    it is built once for a given n_target and cached globally.
    """
    def __init__(
        self,
        n_target: int = 268,
        num_heads: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_target = n_target
        self.n_dual = n_target * (n_target - 1) // 2

        self.gtb_dual = GraphTransformerBlock(
            in_dim=1,
            out_dim=1,
            num_heads=num_heads,
            dropout=dropout,
        )

    def _get_dual_edge_index(self, device: torch.device) -> torch.Tensor:
        """Return cached dual edge index, building it on first call."""
        n = self.n_target
        if n not in _DUAL_EDGE_INDEX_CACHE:
            _DUAL_EDGE_INDEX_CACHE[n] = _build_dual_edge_index(n, device)
        return _DUAL_EDGE_INDEX_CACHE[n].to(device)

    def forward(self, X0_t: torch.Tensor) -> torch.Tensor:
        """
        X0_t : (n_t, n_t)  initialised HR edge feature matrix
        -> A_t : (n_t, n_t)  predicted HR adjacency matrix
        """
        device = X0_t.device
        n = self.n_target

        # Primal -> Dual: extract upper triangle as dual node features
        rows, cols = torch.triu_indices(n, n, offset=1, device=device)
        X_dual = X0_t[rows, cols].unsqueeze(1)   # (n_dual, 1)

        # Get (or build) dual topology edge index
        dual_edge_index = self._get_dual_edge_index(device)

        # GTB in dual space
        X_dual_updated = self.gtb_dual(X_dual, dual_edge_index)  # (n_dual, 1)

        # Dual -> Primal: scatter back to symmetric adjacency matrix
        A_t = torch.zeros(n, n, device=device)
        vals = X_dual_updated.squeeze(1)          # (n_dual,)
        A_t[rows, cols] = vals
        A_t[cols, rows] = vals                    # enforce symmetry

        return F.relu(A_t)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class STPGSR(nn.Module):
    """
    Full STP-GSR model.

    Combines TargetEdgeInitializer (Stage A) and DualGraphLearner (Stage B)
    into an end-to-end trainable pipeline for brain graph super-resolution.

    Parameters
    ----------
    n_source         : nodes in LR graph (default 160)
    n_target         : nodes in HR graph (default 268)
    hidden_dim       : hidden dim in primal GTB (default 268)
    num_heads_primal : attention heads in primal GTB (default 4)
    num_heads_dual   : attention heads in dual GTB (default 1)
    dropout          : dropout probability (default 0.2)
    """
    def __init__(
        self,
        n_source: int = 160,
        n_target: int = 268,
        hidden_dim: int = 268,
        num_heads_primal: int = 4,
        num_heads_dual: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_source = n_source
        self.n_target = n_target

        self.target_edge_init = TargetEdgeInitializer(
            n_source=n_source,
            n_target=n_target,
            hidden_dim=hidden_dim,
            num_heads=num_heads_primal,
            dropout=dropout,
        )
        self.dual_graph_learner = DualGraphLearner(
            n_target=n_target,
            num_heads=num_heads_dual,
            dropout=dropout,
        )

    def forward(self, A_s: torch.Tensor) -> torch.Tensor:
        """
        A_s : (n_s, n_s)  LR adjacency matrix (single graph, not batched)
        -> A_t : (n_t, n_t)  predicted HR adjacency matrix
        """
        edge_index_s, _ = dense_to_sparse(A_s)
        X0_t = self.target_edge_init(A_s, edge_index_s)
        A_t = self.dual_graph_learner(X0_t)
        return A_t