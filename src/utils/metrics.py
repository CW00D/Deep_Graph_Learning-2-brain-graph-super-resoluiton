# GNN evaluation metric functions

# Third party imports
import networkx as nx
import numpy as np
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import mean_absolute_error
import torch

# Local imports
from src.matrix_vectorizer import MatrixVectorizer


def get_metrics(
    output_graphs_arr: list[tuple[torch.Tensor, torch.Tensor]],
    gt_centralities_cache: list[dict[str, list]] | None = None,
    final_metrics: bool=False
) -> dict[str, float]:
    """
    Compute evaluation metrics for predicted vs ground truth graphs.
    Metrics include:
        - MAE (flattened adjacency matrices)
        - Pearson correlation coefficient (PCC)
        - Jensen-Shannon distance
        - (Optional) centrality MAEs

    Params:
        output_graphs_arr: List of (prediction_batch, ground_truth_batch) pairs
            Each tensor should have shape (B, N, N)
        gt_centralities_cache:
            Precomputed centrality measures for ground truth graphs
            Required if final_metrics=True and centrality comparison is desired
        final_metrics: Whether to compute centrality-based metrics in addition
            to adjacency-based metrics
    Returns:
        metrics: Dictionary mapping metric names to scalar values
    """
    if final_metrics and gt_centralities_cache is None:
        raise ValueError(
            "gt_centralities_cache must be provided when final_metrics=True "
            "to avoid expensive recomputation of ground-truth centralities."
        )

    # Initialize lists to store MAEs for each centrality measure
    centrality_errors = {
        k: [] for k in ["bc", "ec", "pc", "glob_eff", "avg_clust"]
    }

    pred_vectors = []
    gt_vectors = []

    sample_idx = 0  # tracks position into gt_centralities_cache

    # Iterate over each test sample
    for pred_batch, gt_batch in output_graphs_arr:
        pred_batch = pred_batch.detach().cpu().numpy()
        gt_batch = gt_batch.detach().cpu().numpy()

        for b in range(pred_batch.shape[0]):
            pred_mat = pred_batch[b]
            gt_mat = gt_batch[b]

            pred_vectors.append(MatrixVectorizer.vectorize(pred_mat))
            gt_vectors.append(MatrixVectorizer.vectorize(gt_mat))

            if final_metrics:
                gt_cent = gt_centralities_cache[sample_idx]

                bc_err, ec_err, pc_err, ge_e, ac_e = _compute_centrality_errors(
                    pred_mat,
                    gt_mat,
                    gt_cent,
                )

                centrality_errors["bc"].append(bc_err)
                centrality_errors["ec"].append(ec_err)
                centrality_errors["pc"].append(pc_err)
                centrality_errors["glob_eff"].append(ge_e)
                centrality_errors["avg_clust"].append(ac_e)

            sample_idx += 1

    pred_1d = np.concatenate(pred_vectors)
    gt_1d = np.concatenate(gt_vectors)

    metrics = _compute_adjacency_metrics(pred_1d, gt_1d)

    if final_metrics:
        metrics.update({
            "mae_bc": np.mean(centrality_errors["bc"]),
            "mae_ec": np.mean(centrality_errors["ec"]),
            "mae_pc": np.mean(centrality_errors["pc"]),
            "mae_glob_eff": np.mean(centrality_errors["glob_eff"]),
            "mae_avg_clust": np.mean(centrality_errors["avg_clust"]),
        })

    return metrics


def precompute_gt_centralities(
    hr_data: np.ndarray
) -> list[dict[str, list]]:
    """
    Precompute centrality measures for all ground-truth graphs

    Params:
        hr_data: Array of shape (N, H, W) containing adjacency matrices
    Returns:
        gt_cache: List where each element contains:
            {
                "bc": betweenness centrality values,
                "ec": eigenvector centrality values,
                "pc": PageRank values
                "glob_eff": Measures network integration capacity
                "avg_clust": Measures local network modularity
            }
    """
    print("Computing cache...")
    gt_cache = []
    for mat in hr_data:
        g = nx.from_numpy_array(mat, edge_attr="weight")
        gt_cache.append({
            "bc": list(nx.betweenness_centrality(g, weight="weight").values()),
            "ec": list(nx.eigenvector_centrality(
                g,
                weight="weight",
                max_iter=1000
            ).values()),
            "pc": list(nx.pagerank(g, weight="weight").values()),
            "glob_eff": nx.global_efficiency(g),
            "avg_clust": nx.average_clustering(g, weight="weight")
        })
    return gt_cache


def _compute_centrality_errors(
    pred_mat: np.ndarray,
    gt_mat: np.ndarray,
    gt_cent: dict[str, list[float]] | None = None,
) -> tuple[float, float, float]:
    """
    Compute centrality-based mean absolute errors (MAEs) between a
    predicted graph and its corresponding ground-truth graph.
    The following node-level centrality measures are evaluated:
        - Betweenness centrality (BC)
        - Eigenvector centrality (EC)
        - PageRank centrality (PC)
        - Global Efficiency: Measures network integration capacity
        - Average Clustering Coefficient: Measures local network modularity
    If precomputed ground-truth centralities are provided via `gt_cent`,
    they are used directly. Otherwise, centralities for the ground-truth
    graph are computed on the fly.

    Params:
        pred_mat: Predicted adjacency matrix of shape (N, N)
            Must represent a weighted, undirected graph
        gt_mat: Ground-truth adjacency matrix of shape (N, N)
            Must represent a weighted, undirected graph
        gt_cent: Optional dictionary containing precomputed ground-truth
            centralities with keys:
                - "bc": List[float] (length N)
                - "ec": List[float] (length N)
                - "pc": List[float] (length N)
                - "glob_eff": List[float] (length N)
                - "avg_clust": List[float] (length N)
            If None, centralities will be computed from `gt_mat`
    Returns:
        Tuple containing:
            - mae_bc: Mean absolute error of betweenness centrality
            - mae_ec: Mean absolute error of eigenvector centrality
            - mae_pc: Mean absolute error of PageRank centrality
            - err_glob_eff: Absolute error of global efficiency
            - err_avg_clust: Absolute error of average clustering coefficient
    Raises:
        ValueError: If `pred_mat` and `gt_mat` have mismatched shapes
    """
    pred_graph = nx.from_numpy_array(pred_mat, edge_attr="weight")

    pred_bc = list(
        nx.betweenness_centrality(pred_graph, weight="weight").values()
    )
    pred_ec = list(
        nx.eigenvector_centrality(
            pred_graph,
            weight="weight",
            max_iter=1000
        ).values()
    )
    pred_pc = list(
        nx.pagerank(pred_graph, weight="weight").values()
    )

    pred_glob_eff = nx.global_efficiency(pred_graph)
    pred_avg_clust = nx.average_clustering(pred_graph, weight="weight")

    if gt_cent is not None:
        gt_bc = gt_cent["bc"]
        gt_ec = gt_cent["ec"]
        gt_pc = gt_cent["pc"]
        gt_glob_eff = gt_cent["glob_eff"]
        gt_avg_clust = gt_cent["avg_clust"]
    else:
        gt_graph = nx.from_numpy_array(gt_mat, edge_attr="weight")
        gt_bc = list(
            nx.betweenness_centrality(gt_graph, weight="weight").values()
        )
        gt_ec = list(
            nx.eigenvector_centrality(
                gt_graph,
                weight="weight",
                max_iter=1000
            ).values()
        )
        gt_pc = list(
            nx.pagerank(gt_graph, weight="weight").values()
        )
        gt_glob_eff = nx.global_efficiency(gt_graph)
        gt_avg_clust = nx.average_clustering(gt_graph, weight="weight")

    return (
        mean_absolute_error(pred_bc, gt_bc),
        mean_absolute_error(pred_ec, gt_ec),
        mean_absolute_error(pred_pc, gt_pc),
        abs(pred_glob_eff - gt_glob_eff),
        abs(pred_avg_clust - gt_avg_clust)
    )


def _compute_adjacency_metrics(
    pred_1d: np.ndarray,
    gt_1d: np.ndarray
) -> dict[str, float]:
    # Normalize - Jensen-Shannon assumes probabbility distributions
    eps = 1e-12 # Avoid div by 0
    pred_1d_norm = pred_1d / (pred_1d.sum() + eps)
    gt_1d_norm = gt_1d / (gt_1d.sum() + eps)

    # Pearson-R will throw an error in the rare case of 0 variance
    try:
        pcc = pearsonr(pred_1d, gt_1d)[0]
    except Exception:
        pcc = 0.0

    return {
        "mae": mean_absolute_error(pred_1d, gt_1d),
        "pcc": pcc,
        "js_distance": jensenshannon(pred_1d_norm, gt_1d_norm),
    }
