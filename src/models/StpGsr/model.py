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
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import dense_to_sparse


class GraphNorm(nn.Module):
    """
    Instance-based graph normalisation as used in STP-GSR.
    Normalises each graph independently (per sample), which is more
    appropriate than BatchNorm when graphs vary in structure.
    """
    def __init__(self, num_features: int):
        super().__init__()
        self.norm = nn.InstanceNorm1d(num_features, affine=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, F) — add batch dim for InstanceNorm1d then remove
        return self.norm(x.unsqueeze(0)).squeeze(0)


class GraphTransformerBlock(nn.Module):
    """
    Graph Transformer Block (GTB) as defined in STP-GSR.

    Uses multi-head graph transformer attention (Shi et al. 2020 / Dwivedi &
    Bresson 2020) followed by GraphNorm and ReLU non-linearity.

    Parameters
    ----------
    in_dim : int
        Input node feature dimension.
    out_dim : int
        Output node feature dimension.
    num_heads : int
        Number of attention heads. out_dim must be divisible by num_heads.
    dropout : float
        Dropout probability on attention weights.
    edge_dim : int, optional
        Dimension of edge features. If None, no edge features are used.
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
        assert out_dim % num_heads == 0, "out_dim must be divisible by num_heads"

        self.conv = TransformerConv(
            in_channels=in_dim,
            out_channels=out_dim // num_heads,
            heads=num_heads,
            dropout=dropout,
            edge_dim=edge_dim,
            concat=True,   # concatenate heads -> out_dim total
            beta=True,     # use skip connection as in original paper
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
        Parameters
        ----------
        x          : (N, in_dim)  node feature matrix
        edge_index : (2, E)       COO edge index
        edge_attr  : (E, edge_dim) optional edge features

        Returns
        -------
        x_out : (N, out_dim)
        """
        x_out = self.conv(x, edge_index, edge_attr=edge_attr)
        x_out = self.norm(x_out)
        x_out = self.act(x_out)
        return x_out


class TargetEdgeInitializer(nn.Module):
    """
    Stage A of STP-GSR.

    Processes the LR source graph through a GTB to get enriched node
    embeddings, then computes a scalar edge feature matrix for the HR
    target graph via outer product + min-max normalisation.

    LR graph: n_s = 160 nodes  ->  input node features X0_s = A_s  (160x160)
    HR target edges: n_t = 268 nodes  ->  X0_t = X1_s^T @ X1_s  (268x268)

    The GTB maps 160-dim node features to hr_dim-dim embeddings so that the
    outer product produces a 268x268 matrix directly.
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

        # GTB: maps (n_s, n_s) -> (n_s, n_t)
        # in_dim = n_s because X0_s = A_s (adjacency row = node features)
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
        Parameters
        ----------
        A_s          : (n_s, n_s)  LR adjacency (used as node features)
        edge_index_s : (2, E_s)    LR edge index in COO format

        Returns
        -------
        X0_t : (n_t, n_t)  initial HR edge feature matrix
        """
        # X0_s = A_s; each row is the connectivity pattern of a node
        X0_s = A_s  # (n_s, n_s)

        # Update node features through GTB: (n_s, n_s) -> (n_s, n_t)
        X1_s = self.gtb(X0_s, edge_index_s)  # (n_s, n_t)

        # Outer product to get HR edge features: (n_t, n_t)
        X0_t = X1_s.t() @ X1_s  # (n_t, n_t)

        # Min-max normalisation to [0, 1]
        x_min = X0_t.min()
        x_max = X0_t.max()
        X0_t = (X0_t - x_min) / (x_max - x_min + 1e-8)

        return X0_t


class DualGraphLearner(nn.Module):
    """
    Stage B of STP-GSR.

    Constructs the dual (line) graph of the HR target graph, performs
    node-level learning in dual space (= edge-level learning in primal
    space), then maps back to produce the predicted HR adjacency.

    Primal2Dual: upper-tri of X0_t -> dual node features X'0_t  [n'_t, 1]
    GTB in dual space: X'0_t -> X'_t  [n'_t, 1]
    Dual2Primal: X'_t -> predicted A_t  [n_t, n_t]

    n'_t = n_t*(n_t-1)/2  (for n_t=268: 35778 dual nodes)

    The dual adjacency A'_t is constructed once and cached — two dual nodes
    are connected iff their corresponding HR primal edges share an endpoint.
    """

    def __init__(
        self,
        n_target: int = 268,
        num_heads: int = 1,   # paper uses single head in dual space
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_target = n_target
        self.n_dual = n_target * (n_target - 1) // 2  # 35778

        # GTB in dual space: scalar (1-dim) node features
        self.gtb_dual = GraphTransformerBlock(
            in_dim=1,
            out_dim=1,
            num_heads=num_heads,
            dropout=dropout,
        )

        # Cache for the dual edge index (constructed once on first forward pass)
        self._dual_edge_index: torch.Tensor = None

    @staticmethod
    def build_dual_edge_index(n_target: int, device: torch.device) -> torch.Tensor:
        """
        Construct the edge index of the dual (line) graph for a fully-connected
        undirected primal graph with n_target nodes.

        Two dual nodes (i,j) and (k,l) with i<j and k<l are connected iff they
        share a common endpoint: i==k or i==l or j==k or j==l.

        The dual node index for edge (i,j) with i<j is the position of (i,j) in
        the column-wise upper-triangular vectorisation (matching MatrixVectorizer).

        Returns
        -------
        edge_index : (2, E_dual)  COO edge index on `device`
        """
        # Build mapping: (i,j) -> dual node index  (column-major upper-tri)
        n = n_target
        edge_to_idx = {}
        idx = 0
        for col in range(n):
            for row in range(col):   # row < col (upper triangle, col-major)
                edge_to_idx[(row, col)] = idx
                idx += 1

        # For each pair of dual nodes that share an endpoint, add an edge
        src_list, dst_list = [], []
        for col1 in range(n):
            for row1 in range(col1):
                u = edge_to_idx[(row1, col1)]
                # All edges sharing endpoint row1 or col1
                for col2 in range(n):
                    for row2 in range(col2):
                        if (row2, col2) == (row1, col1):
                            continue
                        if row1 in (row2, col2) or col1 in (row2, col2):
                            v = edge_to_idx[(row2, col2)]
                            src_list.append(u)
                            dst_list.append(v)

        edge_index = torch.tensor(
            [src_list, dst_list], dtype=torch.long, device=device
        )
        return edge_index

    def _get_dual_edge_index(self, device: torch.device) -> torch.Tensor:
        """Build dual edge index on first call, then cache it."""
        if self._dual_edge_index is None:
            print(f"Building dual graph edge index for n_target={self.n_target}...")
            self._dual_edge_index = self.build_dual_edge_index(self.n_target, device)
            print(f"  Dual edge index shape: {self._dual_edge_index.shape}")
        return self._dual_edge_index.to(device)

    def primal_to_dual(self, X0_t: torch.Tensor) -> torch.Tensor:
        """
        Flatten upper triangle of X0_t (column-major) to get dual node features.

        Parameters
        ----------
        X0_t : (n_t, n_t)

        Returns
        -------
        X_dual : (n'_t, 1)
        """
        n = self.n_target
        # Extract upper triangle column by column (matching MatrixVectorizer)
        vals = []
        for col in range(n):
            for row in range(col):
                vals.append(X0_t[row, col])
        X_dual = torch.stack(vals).unsqueeze(1)  # (n'_t, 1)
        return X_dual

    def dual_to_primal(self, X_dual: torch.Tensor) -> torch.Tensor:
        """
        Map dual node features back to symmetric primal adjacency matrix.

        Parameters
        ----------
        X_dual : (n'_t, 1)

        Returns
        -------
        A_t : (n_t, n_t)  symmetric, zero diagonal, non-negative
        """
        n = self.n_target
        A_t = torch.zeros(n, n, device=X_dual.device)
        vals = X_dual.squeeze(1)  # (n'_t,)
        idx = 0
        for col in range(n):
            for row in range(col):
                A_t[row, col] = vals[idx]
                A_t[col, row] = vals[idx]  # enforce symmetry
                idx += 1
        return A_t

    def forward(self, X0_t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        X0_t : (n_t, n_t)  initialised HR edge feature matrix from TargetEdgeInitializer

        Returns
        -------
        A_t : (n_t, n_t)  predicted HR connectivity matrix
        """
        device = X0_t.device

        # Primal -> Dual
        X_dual = self.primal_to_dual(X0_t)  # (n'_t, 1)

        # Get (or build) dual graph edge index
        dual_edge_index = self._get_dual_edge_index(device)

        # GTB in dual space
        X_dual_updated = self.gtb_dual(X_dual, dual_edge_index)  # (n'_t, 1)

        # Dual -> Primal
        A_t = self.dual_to_primal(X_dual_updated)  # (n_t, n_t)

        # Enforce non-negativity (paper uses ReLU instead of Sigmoid)
        A_t = F.relu(A_t)

        return A_t


class STPGSR(nn.Module):
    """
    Full STP-GSR model.

    Combines TargetEdgeInitializer (Stage A) and DualGraphLearner (Stage B)
    into an end-to-end trainable framework for brain graph super-resolution.

    Parameters
    ----------
    n_source : int
        Number of nodes in LR graph (default 160).
    n_target : int
        Number of nodes in HR graph (default 268).
    hidden_dim : int
        Hidden dimension in GTBs (default 268, = n_target).
    num_heads_primal : int
        Attention heads in primal GTB (default 4).
    num_heads_dual : int
        Attention heads in dual GTB (default 1, as in paper).
    dropout : float
        Dropout probability (default 0.2).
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
        Parameters
        ----------
        A_s : (n_s, n_s)  LR adjacency matrix (single graph, not batched)

        Returns
        -------
        A_t : (n_t, n_t)  predicted HR adjacency matrix
        """
        # Build LR edge index from adjacency (threshold > 0 for sparse repr)
        edge_index_s, _ = dense_to_sparse(A_s)

        # Stage A: initialise HR edge features from LR graph
        X0_t = self.target_edge_init(A_s, edge_index_s)

        # Stage B: refine in dual space and recover HR adjacency
        A_t = self.dual_graph_learner(X0_t)

        return A_t