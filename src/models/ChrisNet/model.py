import torch
import torch.nn as nn
from .layers import *
from .ops import *
from .preprocessing import normalize_adj_torch
import torch.nn.functional as F
import networkx as nx
import numpy as np
from scipy.sparse.csgraph import shortest_path as sp_shortest_path


class ChrisNet(nn.Module):

    def __init__(self, ks, args):
        super(ChrisNet, self).__init__()

        self.lr_dim = args.lr_dim
        self.hr_dim = args.hr_dim
        self.hidden_dim = args.hidden_dim
        variant = getattr(args, 'variant', 'full')
        if variant in ('full', 'community_only'):
            self.layer = CommunityAwareSRLayer(self.hr_dim, k=7, rank=16)
        else:
            self.layer = GSRLayer(self.hr_dim)
        self.net = GraphUnet(ks, self.lr_dim, self.hr_dim)
        self.gc1 = GraphConvolution(
            self.hr_dim, self.hidden_dim, 0, act=F.relu)
        self.gc2 = GraphConvolution(
            self.hidden_dim, self.hr_dim, 0, act=F.relu)

    def forward(self, lr, lr_dim, hr_dim, masks=None):
        with torch.autograd.set_detect_anomaly(True):

            I = torch.eye(self.lr_dim, device=lr.device, dtype=torch.float32)
            A = normalize_adj_torch(lr)

            self.net_outs, self.start_gcn_outs = self.net(A, I)

            if isinstance(self.layer, CommunityAwareSRLayer):
                self.outputs, self.Z = self.layer(A, self.net_outs, masks)
            else:
                self.outputs, self.Z = self.layer(A, self.net_outs)

            self.hidden1 = self.gc1(self.Z, self.outputs)
            self.hidden2 = self.gc2(self.hidden1, self.outputs)
            z = self.hidden2

            z = (z + z.t()) / 2
            z = z.fill_diagonal_(1)

        return torch.abs(z), self.net_outs, self.start_gcn_outs, self.outputs


class Dense(nn.Module):
    def __init__(self, n1, n2, args):
        super(Dense, self).__init__()
        self.weights = torch.nn.Parameter(
            torch.FloatTensor(n1, n2), requires_grad=True)
        nn.init.normal_(self.weights, mean=args.mean_dense, std=args.std_dense)

    def forward(self, x):
        np.random.seed(1)
        torch.manual_seed(1)

        out = torch.mm(x, self.weights)
        return out


def to_networkx(A):
    """Convert a torch adjacency tensor to a weighted NetworkX graph, stripping padding."""
    A_core = A[26:294, 26:294]   # 320 → 268, remove zero-padded border
    return nx.from_numpy_array(A_core.detach().cpu().numpy())


def compute_topo_features(G):
    """Returns (swi, ge, q) using scipy for shortest paths (fast C implementation)."""
    A = nx.to_numpy_array(G)
    N = len(A)

    # All-pairs shortest paths via scipy (unweighted, ~50ms vs ~3s for networkx)
    dist = sp_shortest_path(A, directed=False, unweighted=True)

    # Global efficiency: mean of 1/d[i,j] for i≠j, infinities → 0
    with np.errstate(divide='ignore'):
        inv_dist = 1.0 / dist
    inv_dist[~np.isfinite(inv_dist)] = 0.0
    np.fill_diagonal(inv_dist, 0.0)
    ge = inv_dist.sum() / (N * (N - 1))

    # SWI: (C / C_rand) / (L / L_rand)
    finite = dist[np.isfinite(dist) & (dist > 0)]
    L = np.mean(finite) if len(finite) > 0 else 1.0
    C = nx.average_clustering(G)
    k_avg = np.mean([d for _, d in G.degree()])
    if k_avg < 1:
        swi = 1.0
    else:
        C_rand = k_avg / N
        L_rand = np.log(N) / np.log(k_avg)
        swi = (C / C_rand) / (L / L_rand) if (C_rand > 0 and L_rand > 0 and L > 0) else 1.0

    # Modularity Q via Label Propagation (faster than Louvain)
    G_simple = nx.Graph(G)
    G_simple.remove_edges_from(nx.selfloop_edges(G_simple))
    if G_simple.number_of_edges() == 0:
        q = 0.0
    else:
        communities = nx.community.label_propagation_communities(G_simple)
        q = nx.community.modularity(G_simple, communities)

    return swi, ge, q


class StandardDiscriminator(nn.Module):
    """ArgsNet-style discriminator: operates row-by-row on the hr_dim×hr_dim matrix."""
    def __init__(self, args):
        super(StandardDiscriminator, self).__init__()
        self.dense_1 = Dense(args.hr_dim, args.hr_dim, args)
        self.relu_1 = nn.ReLU(inplace=False)
        self.dense_2 = Dense(args.hr_dim, args.hr_dim, args)
        self.relu_2 = nn.ReLU(inplace=False)
        self.dense_3 = Dense(args.hr_dim, 1, args)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs):
        np.random.seed(1)
        torch.manual_seed(1)
        dc_den1 = self.relu_1(self.dense_1(inputs))
        dc_den2 = self.relu_2(self.dense_2(dc_den1))
        output = self.dense_3(dc_den2)
        output = self.sigmoid(output)
        return torch.abs(output)


class TopologyAwareDiscriminator(nn.Module):
    def __init__(self, args):
        super(TopologyAwareDiscriminator, self).__init__()
        self.dense_1 = Dense(args.hr_dim * args.hr_dim + 3, args.hr_dim, args)
        self.relu_1 = nn.ReLU(inplace=False)
        self.dense_2 = Dense(args.hr_dim, args.hr_dim, args)
        self.relu_2 = nn.ReLU(inplace=False)
        self.dense_3 = Dense(args.hr_dim, 1, args)
        self.sigmoid = nn.Sigmoid()

    def forward(self, inputs, topo=None):
        np.random.seed(1)
        torch.manual_seed(1)
        if topo is None:
            with torch.no_grad():
                G = to_networkx(inputs)
                swi, ge, q = compute_topo_features(G)
                topo = torch.tensor([swi, ge, q], dtype=torch.float32)

        x = torch.cat([inputs.flatten(), topo.to(inputs.device)]).unsqueeze(0)  # (1, hr_dim²+3)
        dc_den1 = self.relu_1(self.dense_1(x))
        dc_den2 = self.relu_2(self.dense_2(dc_den1))
        output = self.dense_3(dc_den2)
        output = self.sigmoid(output)
        return torch.abs(output)  # (1, 1)


def gaussian_noise_layer(input_layer, args):
    z = torch.empty_like(input_layer)
    noise = z.normal_(mean=args.mean_gaussian, std=args.std_gaussian)
    z = torch.abs(input_layer + noise)

    z = (z + z.t()) / 2
    z = z.fill_diagonal_(1)
    return z