import community as louvain
from models.ChrisNet.preprocessing import pad_HR_adj
from models.ChrisNet.model import ChrisNet, StandardDiscriminator, TopologyAwareDiscriminator, gaussian_noise_layer
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
import networkx as nx
from MatrixVectorizer import MatrixVectorizer
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
import mlflow
from tqdm import tqdm
import time
import sys
import os
import random

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
from types import SimpleNamespace

# Add ArgsNet directory to path so we can import model & preprocessing
sys.path.append(os.path.join(os.path.dirname(__file__), "ArgsNet"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))


def set_seed(seed: int):
    # Python
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch (CPU)
    torch.manual_seed(seed)

    # PyTorch (GPU)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # Ensure deterministic behavior in CuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Make PyTorch fully deterministic (PyTorch >= 1.8)
    torch.use_deterministic_algorithms(True)


def check_for_negatives(df):
    """This function checks if any column contains negative values"""
    df = pd.read_csv("./data/hr_train.csv")
    has_negatives_arr = []
    for col in df.columns:
        has_negatives = (df[col] < 0).any()
        has_negatives_arr.append(has_negatives)

    if has_negatives.sum() == 0:
        print("Dataset has no negatives")


def check_for_nan(df):
    """This function checks if any column contains NaN values"""

    df = pd.read_csv("./data/hr_train.csv")
    has_nan_arr = []
    for col in df.columns:
        has_nan = (df[col] < 0).any()
        has_nan_arr.append(df[col].isna().sum())

    if has_nan.sum() == 0:
        print("Dataset has no NaN")


class BrainDataset(Dataset):
    def __init__(self, data, labels):
        self.data = data
        self.labels = labels

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        return self.data[index], self.labels[index]


def get_metrics(output_graphs_arr, gt_centralities_cache=None, final_metrics=False):
    # Initialize lists to store MAEs for each centrality measure
    mae_bc = []
    mae_ec = []
    mae_pc = []

    pred_1d_list = []
    gt_1d_list = []

    sample_idx = 0  # tracks position into gt_centralities_cache

    # Iterate over each test sample
    for (pred_mat, gt_mat) in output_graphs_arr:

        pred_mat = pred_mat.detach().cpu().numpy()
        gt_mat = gt_mat.detach().cpu().numpy()

        for b in range(pred_mat.shape[0]):
            gt_cent = gt_centralities_cache[sample_idx] if gt_centralities_cache is not None else None
            _compute_metricts_one_graph(pred_mat[b], gt_mat[b], mae_bc, mae_ec,
                                        mae_pc, pred_1d_list, gt_1d_list, gt_cent, final_metrics)
            sample_idx += 1

    if final_metrics:
        # Compute average MAEs
        avg_mae_bc = sum(mae_bc) / len(mae_bc)
        avg_mae_ec = sum(mae_ec) / len(mae_ec)
        avg_mae_pc = sum(mae_pc) / len(mae_pc)

        # Concatenate flattened matrices
        pred_1d = np.concatenate(pred_1d_list)
        gt_1d = np.concatenate(gt_1d_list)

        # Compute metrics
        mae = mean_absolute_error(pred_1d, gt_1d)
        pcc = pearsonr(pred_1d, gt_1d)[0]
        js_dis = jensenshannon(pred_1d, gt_1d)

        metrics = {
            "mae": mae,
            "pcc": pcc,
            "js_distance": js_dis,
            "mae_bc": avg_mae_bc,
            "mae_ec": avg_mae_ec,
            "mae_pc": avg_mae_pc,
        }

        print("MAE: ", mae)
        print("PCC: ", pcc)
        print("Jensen-Shannon Distance: ", js_dis)
        print("Average MAE betweenness centrality:", avg_mae_bc)
        print("Average MAE eigenvector centrality:", avg_mae_ec)
        print("Average MAE PageRank centrality:", avg_mae_pc)
    else:
        # Compute metrics
        pred_1d = np.concatenate(pred_1d_list)
        gt_1d = np.concatenate(gt_1d_list)

        mae = mean_absolute_error(pred_1d, gt_1d)
        pcc = pearsonr(pred_1d, gt_1d)[0]
        js_dis = jensenshannon(pred_1d, gt_1d)

        metrics = {
            "mae": mae,
            "pcc": pcc,
            "js_distance": js_dis,
        }

    return metrics


def precompute_gt_centralities(hr_data):
    print("Computing cache...")
    gt_cache = []
    for mat in hr_data:
        g = nx.from_numpy_array(mat, edge_attr="weight")
        gt_cache.append({
            "bc": list(nx.betweenness_centrality(g, weight="weight").values()),
            "ec": list(nx.eigenvector_centrality(g, weight="weight").values()),
            "pc": list(nx.pagerank(g, weight="weight").values()),
        })
    return gt_cache


def precompute_gt_topology(hr_data, padding):
    """Compute topology features for each GT HR matrix once before training."""
    from models.ChrisNet.model import to_networkx, compute_topo_features
    from models.ChrisNet.preprocessing import pad_HR_adj
    topos = []
    for i in tqdm(range(len(hr_data)), desc="Precomputing GT topology", leave=False):
        padded = torch.from_numpy(pad_HR_adj(hr_data[i], padding)).type(torch.FloatTensor)
        G = to_networkx(padded)
        swi, ge, q = compute_topo_features(G)
        topos.append(torch.tensor([swi, ge, q], dtype=torch.float32))
    return topos


def precompute_masks(A_lr, K, threshold_percentile=80, seed=42):
    """
    Given a single LR adjacency matrix (160×160),
    returns K binary masks of shape (268×268)
    """
    # Step 1: threshold and cluster LR graph
    A_thresh = A_lr.copy()
    threshold = np.percentile(A_thresh[A_thresh > 0], 
                            threshold_percentile)
    A_thresh[A_thresh < threshold] = 0
    
    G = nx.from_numpy_array(A_thresh)
    partition = louvain.best_partition(G, random_state=seed)
    # partition = {node_0: community_id, node_ 1: community_id, ...}
    # keys are LR node indices 0-159
    # values are community ids 0 to K-1 where k=6 as per k_discovery experiment

    # Step 2: map LR community assignments to HR node indices
    # This is the key approximation:
    # HR node i is assigned to the same community as the
    # LR node it is "closest to" in the spectral SR mapping
    # Simplest approximation: HR node i → LR node round(i * 160/268)
    hr_to_community = {}
    for hr_node in range(268):
        lr_node = round(hr_node * 159 / 267)   # map HR index → LR index
        hr_to_community[hr_node] = partition[lr_node]

    # Step 3: build binary masks
    masks = []
    for k in range(K):
        # membership vector: 1 if HR node belongs to community k
        v_k = torch.zeros(268)
        for hr_node, comm in hr_to_community.items():
            if comm == k:
                v_k[hr_node] = 1.0
        
        # outer product → binary mask
        mask_k = torch.outer(v_k, v_k)   # shape (268×268)
        masks.append(mask_k)

    padded_masks = []
    padding = 26
    for mask_k in masks:
        padded = torch.nn.functional.pad(mask_k, (padding, padding, padding, padding))  # (268→320)
        padded_masks.append(padded)
    return padded_masks


def _compute_metricts_one_graph(pred_mat, gt_mat, mae_bc, mae_ec, mae_pc, pred_1d_list, gt_1d_list, gt_cent=None, final_metrics=False):
    if final_metrics:
        pred_graph = nx.from_numpy_array(pred_mat, edge_attr="weight")
        pred_bc = nx.betweenness_centrality(pred_graph, weight="weight")
        pred_ec = nx.eigenvector_centrality(pred_graph, weight="weight")
        pred_pc = nx.pagerank(pred_graph, weight="weight")

        if gt_cent is not None:
            gt_bc_values = gt_cent["bc"]
            gt_ec_values = gt_cent["ec"]
            gt_pc_values = gt_cent["pc"]
        else:
            gt_graph = nx.from_numpy_array(gt_mat, edge_attr="weight")
            gt_bc_values = list(nx.betweenness_centrality(gt_graph, weight="weight").values())
            gt_ec_values = list(nx.eigenvector_centrality(gt_graph, weight="weight").values())
            gt_pc_values = list(nx.pagerank(gt_graph, weight="weight").values())

        pred_bc_values = list(pred_bc.values())
        pred_ec_values = list(pred_ec.values())
        pred_pc_values = list(pred_pc.values())

        mae_bc.append(mean_absolute_error(pred_bc_values, gt_bc_values))
        mae_ec.append(mean_absolute_error(pred_ec_values, gt_ec_values))
        mae_pc.append(mean_absolute_error(pred_pc_values, gt_pc_values))

    pred_1d_list.append(MatrixVectorizer.vectorize(pred_mat))
    gt_1d_list.append(MatrixVectorizer.vectorize(gt_mat))


def make_agsr_args():
    """Create args namespace for AGSR-Net with requested hyperparameters.

    variant options:
      "full"           - CommunityAwareSRLayer + TopologyAwareDiscriminator
      "community_only" - CommunityAwareSRLayer + StandardDiscriminator
      "topology_only"  - GSRLayer             + TopologyAwareDiscriminator
      "baseline"       - GSRLayer             + StandardDiscriminator (≈ ArgsNet)
    """
    return SimpleNamespace(
        variant="full",
        #variant="community_only",
        #variant="topology_only",
        #variant="baseline",
        lr=0.0001,
        epochs=200,
        lmbda=16,        # self-reconstruction loss weight
        lr_dim=160,
        hr_dim=320,       # 268 + 26*2 = 320
        padding=26,
        K=2,              # super-resolution factor
        hidden_dim=320,
        mean_dense=0.,
        std_dense=0.01,
        mean_gaussian=0.,
        std_gaussian=0.0
    )


def run_3_fold_cross_validation(lr, hr, random_state):
    kf = KFold(n_splits=3, shuffle=True, random_state=random_state)

    agsr_args = make_agsr_args()

    hyperparams = {
        "EPOCHS": agsr_args.epochs,
        "L_RATE": agsr_args.lr,
        "LMBDA": agsr_args.lmbda,
        "LR_DIM": agsr_args.lr_dim,
        "HR_DIM": agsr_args.hr_dim,
        "PADDING": agsr_args.padding,
        "K": agsr_args.K,
    }
    mlflow.set_experiment("DGBL-coursework")

    model_name = "AGSRNet"
    title = f"{model_name}_Lr-{hyperparams['L_RATE']}_lmbda-{hyperparams['LMBDA']}_K-{hyperparams['K']}"

    with mlflow.start_run(run_name=title) as run:
        for k, v in hyperparams.items():
            mlflow.log_param(k, v)
        mlflow.log_param("seed", random_state)

        fold_metrics_list = []
        output_mats_arr_all_folds = []
        val_indices_all_folds = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(lr)):

            print(f"\n===== Fold {fold} =====")
            X_train, X_val = lr[train_idx], lr[val_idx]
            Y_train, Y_val = hr[train_idx], hr[val_idx]

            # AGSR-Net operates on numpy arrays (per-sample), not batched tensors
            output_mats_arr = train_fold_chrisNet(
                X_train, Y_train, X_val, Y_val, agsr_args, fold, seed=random_state)

            output_mats_arr_all_folds.append(output_mats_arr)
            val_indices_all_folds.append(val_idx)

        GET_FINAL_METRICS = False
        if GET_FINAL_METRICS:
            print("Precomputing GT centralities for all HR samples...")
            all_gt_centralities = precompute_gt_centralities(hr)

        for fold, (output_mats_arr, val_idx) in enumerate(zip(output_mats_arr_all_folds, val_indices_all_folds)):
            if GET_FINAL_METRICS:
                fold_gt_cache = [all_gt_centralities[i] for i in val_idx]
            else:
                fold_gt_cache = None

            print(f"Calculating metrics of fold-{fold}")
            fold_metrics = get_metrics(output_mats_arr, gt_centralities_cache=fold_gt_cache,
                                       final_metrics=GET_FINAL_METRICS)
            fold_metrics_list.append(fold_metrics)
            for metric_name, value in fold_metrics.items():
                mlflow.log_metric(f"fold{fold}_{metric_name}", value)

        all_keys = fold_metrics_list[0].keys()
        for key in all_keys:
            values = np.array([m[key] for m in fold_metrics_list])
            mean_val = np.mean(values)
            std_val = np.std(values)
            mlflow.log_metric(f"mean_{key}", mean_val)
            mlflow.log_metric(f"std_{key}", std_val)
            print(f"CV {key}: {mean_val:.5f} ± {std_val:.5f}")


def train_fold_chrisNet(X_train, Y_train, X_val, Y_val, args, fold_id, seed=42):
    """
    Train AGSR-Net for one fold following the original training procedure.
    X_train, Y_train: numpy arrays of shape (N, 160, 160) and (N, 268, 268)
    """
    mse_loss_fn = nn.MSELoss()
    bce_loss_fn = nn.BCELoss()

    ks = [0.9, 0.7, 0.6, 0.5]
    model = ChrisNet(ks, args).to(DEVICE)
    use_topo_disc = getattr(args, 'variant', 'full') in ('full', 'topology_only')
    use_community = getattr(args, 'variant', 'full') in ('full', 'community_only')
    netD = (TopologyAwareDiscriminator(args) if use_topo_disc else StandardDiscriminator(args)).to(DEVICE)

    #optimizerG = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    #optimizerD = torch.optim.Adam(netD.parameters(), lr=args.lr, weight_decay=1e-4)

    optimizerG = torch.optim.Adam(model.parameters(), lr=args.lr)
    optimizerD = torch.optim.Adam(netD.parameters(), lr=args.lr)

    if use_community:
        print(f"  Precomputing train masks ({len(X_train)} subjects)...")
        train_masks = [precompute_masks(X_train[i], K=7) for i in tqdm(range(len(X_train)), leave=False)]
        print(f"  Precomputing val masks ({len(X_val)} subjects)...")
        val_masks   = [precompute_masks(X_val[i],   K=7) for i in tqdm(range(len(X_val)), leave=False)]
    else:
        train_masks = [None] * len(X_train)
        val_masks   = [None] * len(X_val)

    if use_topo_disc:
        print(f"  Precomputing GT topology ({len(Y_train)} train subjects)...")
        train_gt_topos = precompute_gt_topology(Y_train, args.padding)
    else:
        train_gt_topos = [None] * len(Y_train)

    best_val_pcc = -1.0
    best_model_state = None
    patience_counter = 0
    PATIENCE = 30

    for epoch in range(args.epochs):
        t0 = time.time()
        with torch.autograd.set_detect_anomaly(True):
            epoch_loss = []
            epoch_error = []

            # Shuffle training data each epoch
            indices = np.arange(len(X_train))
            np.random.shuffle(indices)

            for idx in tqdm(indices, desc=f"Fold {fold_id} Epoch {epoch+1}/{args.epochs}", leave=False):
                lr_np = X_train[idx]
                hr_np = Y_train[idx]

                optimizerD.zero_grad()
                optimizerG.zero_grad()

                padded_hr_np = pad_HR_adj(hr_np, args.padding)
                lr_t = torch.from_numpy(lr_np).float().to(DEVICE)
                padded_hr = torch.from_numpy(padded_hr_np).float().to(DEVICE)

                eig_val_hr, U_hr = torch.linalg.eigh(padded_hr)

                masks_d = [m.to(DEVICE) for m in train_masks[idx]] if use_community else None
                model_outputs, net_outs, start_gcn_outs, layer_outs = model(
                    lr_t, args.lr_dim, args.hr_dim, masks_d)

                gsr_weights = model.layer.gsr.weights if use_community else model.layer.weights
                mse_loss = (args.lmbda * mse_loss_fn(net_outs, start_gcn_outs)
                            + mse_loss_fn(gsr_weights, U_hr)
                            + mse_loss_fn(model_outputs, padded_hr))

                error = mse_loss_fn(model_outputs, padded_hr)

                # Discriminator step
                real_data = model_outputs.detach()
                fake_data = gaussian_noise_layer(padded_hr, args)
                gt_topo = train_gt_topos[idx]

                if use_topo_disc:
                    d_real = netD(real_data)
                    d_fake = netD(fake_data, topo=gt_topo)
                    ones_t  = torch.ones(1, 1, device=DEVICE)
                    zeros_t = torch.zeros(1, 1, device=DEVICE)
                else:
                    d_real = netD(real_data)
                    d_fake = netD(fake_data)
                    ones_t  = torch.ones(args.hr_dim, 1, device=DEVICE)
                    zeros_t = torch.zeros(args.hr_dim, 1, device=DEVICE)

                dc_loss_real = bce_loss_fn(d_real, ones_t)
                dc_loss_fake = bce_loss_fn(d_fake, zeros_t)
                dc_loss = dc_loss_real + dc_loss_fake

                dc_loss.backward()
                optimizerD.step()

                # Generator step
                if use_topo_disc:
                    d_fake = netD(gaussian_noise_layer(padded_hr, args), topo=gt_topo)
                else:
                    d_fake = netD(gaussian_noise_layer(padded_hr, args))
                gen_loss = bce_loss_fn(d_fake, ones_t)
                generator_loss = gen_loss + mse_loss
                generator_loss.backward()
                optimizerG.step()

                epoch_loss.append(generator_loss.item())
                epoch_error.append(error.item())

            avg_loss = np.mean(epoch_loss)
            avg_error = np.mean(epoch_error)

            # --- Per-epoch train metrics ---
            model.eval()
            train_mats_arr = []
            with torch.no_grad():
                for t_idx in range(len(X_train)):
                    lr_np_t = X_train[t_idx]
                    hr_np_t = Y_train[t_idx]
                    lr_t_t = torch.from_numpy(lr_np_t).float().to(DEVICE)
                    padded_hr_t = torch.from_numpy(pad_HR_adj(hr_np_t, args.padding)).float().to(DEVICE)
                    masks_t = [m.to(DEVICE) for m in train_masks[t_idx]] if use_community else None
                    preds_t, _, _, _ = model(lr_t_t, args.lr_dim, args.hr_dim, masks_t)
                    train_mats_arr.append((preds_t.unsqueeze(0), padded_hr_t.unsqueeze(0)))

            train_metrics = get_metrics(train_mats_arr, final_metrics=False)
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(f"fold_{fold_id}_train_{metric_name}", value, step=epoch + 1)

            # --- Per-epoch val metrics ---
            val_mats_arr_epoch = []
            with torch.no_grad():
                for v_idx in range(len(X_val)):
                    lr_np_v = X_val[v_idx]
                    hr_np_v = Y_val[v_idx]
                    lr_t_v = torch.from_numpy(lr_np_v).float().to(DEVICE)
                    padded_hr_v = torch.from_numpy(pad_HR_adj(hr_np_v, args.padding)).float().to(DEVICE)
                    masks_v = [m.to(DEVICE) for m in val_masks[v_idx]] if use_community else None
                    preds_v, _, _, _ = model(lr_t_v, args.lr_dim, args.hr_dim, masks_v)
                    val_mats_arr_epoch.append((preds_v.unsqueeze(0), padded_hr_v.unsqueeze(0)))

            val_metrics = get_metrics(val_mats_arr_epoch, final_metrics=False)
            for metric_name, value in val_metrics.items():
                mlflow.log_metric(f"fold_{fold_id}_val_{metric_name}", value, step=epoch + 1)

            model.train()

            avg_train = avg_error
            avg_val = val_metrics['mae']

            print(f"Epoch {epoch + 1}/{args.epochs} [{time.time()-t0:.1f}s]: train_L1={avg_train:.5f} val_L1={avg_val:.5f}")
            print(
                f"  Train - MAE={train_metrics['mae']:.5f} PCC={train_metrics['pcc']:.5f} JS={train_metrics['js_distance']:.5f}")
            print(
                f"  Val   - MAE={val_metrics['mae']:.5f} PCC={val_metrics['pcc']:.5f} JS={val_metrics['js_distance']:.5f}")
            mlflow.log_metric(f"fold_{fold_id}_train_loss", avg_train, step=epoch + 1)
            mlflow.log_metric(f"fold_{fold_id}_val_loss", avg_val, step=epoch + 1)

            # Early stopping on val PCC
            if val_metrics['pcc'] > best_val_pcc:
                best_val_pcc = val_metrics['pcc']
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    print(f"  Early stopping at epoch {epoch + 1} (best val PCC={best_val_pcc:.5f})")
                    break

    # Restore best model weights
    if best_model_state is not None:
        model.load_state_dict({k: v.to(DEVICE) for k, v in best_model_state.items()})

    # Validation: collect predictions
    model.eval()
    val_mats_arr = []
    with torch.no_grad():
        for idx in range(len(X_val)):
            lr_np = X_val[idx]
            hr_np = Y_val[idx]

            lr_t = torch.from_numpy(lr_np).float().to(DEVICE)
            padded_hr_np = pad_HR_adj(hr_np, args.padding)
            padded_hr = torch.from_numpy(padded_hr_np).float().to(DEVICE)

            masks_f = [m.to(DEVICE) for m in val_masks[idx]] if use_community else None
            preds, _, _, _ = model(lr_t, args.lr_dim, args.hr_dim, masks_f)

            # Store as (pred, gt) with batch dim=1 for get_metrics compatibility
            val_mats_arr.append((preds.unsqueeze(0), padded_hr.unsqueeze(0)))

    return val_mats_arr


def load_data():
    df_hr_train = pd.read_csv("./data/hr_train.csv")
    df_lr_train = pd.read_csv("./data/lr_train.csv")
    print(df_hr_train.shape)
    print(df_lr_train.shape)

    hr_train_vec = df_hr_train.to_numpy()
    n_samples = hr_train_vec.shape[0]
    hr_train = np.zeros((n_samples, 268, 268), dtype=np.float32)
    for i in range(n_samples):
        hr_train[i] = MatrixVectorizer.anti_vectorize(hr_train_vec[i], 268, False)

    lr_train_vec = df_lr_train.to_numpy()
    n_samples = lr_train_vec.shape[0]
    lr_train = np.zeros((n_samples, 160, 160), dtype=np.float32)
    for i in range(n_samples):
        lr_train[i] = MatrixVectorizer.anti_vectorize(lr_train_vec[i], 160, False)

    print(hr_train.shape)
    print(lr_train.shape)

    return lr_train, hr_train


def load_test_data():
    df_lr_test = pd.read_csv("./data/lr_test.csv")
    print("LR test shape:", df_lr_test.shape)

    lr_test_vec = df_lr_test.to_numpy()
    n_samples = lr_test_vec.shape[0]
    lr_test = np.zeros((n_samples, 160, 160), dtype=np.float32)
    for i in range(n_samples):
        lr_test[i] = MatrixVectorizer.anti_vectorize(lr_test_vec[i], 160, False)

    print("LR test matrices shape:", lr_test.shape)
    return lr_test


def train_full_and_predict(lr_train, hr_train, lr_test, seed=42, submission_every=10):
    """Train AGSR-Net on full training data, and generate test submissions every `submission_every` epochs."""
    set_seed(seed)
    agsr_args = make_agsr_args()

    mse_loss_fn = nn.MSELoss()
    bce_loss_fn = nn.BCELoss()

    ks = [0.9, 0.7, 0.6, 0.5]
    model = ChrisNet(ks, agsr_args).to(DEVICE)
    netD = TopologyAwareDiscriminator(agsr_args).to(DEVICE)

    optimizerG = torch.optim.Adam(model.parameters(), lr=agsr_args.lr)
    optimizerD = torch.optim.Adam(netD.parameters(), lr=agsr_args.lr)

    print(f"  Precomputing train masks ({len(lr_train)} subjects)...")
    all_masks = [precompute_masks(lr_train[i], K=7) for i in tqdm(range(len(lr_train)), leave=False)]

    print(f"  Precomputing GT topology ({len(hr_train)} subjects)...")
    all_gt_topos = precompute_gt_topology(hr_train, agsr_args.padding)

    print(f"  Precomputing test masks ({len(lr_test)} subjects)...")
    test_masks = [precompute_masks(lr_test[i], K=7) for i in tqdm(range(len(lr_test)), leave=False)]

    padding = agsr_args.padding
    n_test = len(lr_test)

    for epoch in range(agsr_args.epochs):
        t0 = time.time()
        with torch.autograd.set_detect_anomaly(True):
            indices = np.arange(len(lr_train))
            np.random.shuffle(indices)

            epoch_loss = []
            for idx in tqdm(indices, desc=f"Full train Epoch {epoch+1}/{agsr_args.epochs}", leave=False):
                lr_np = lr_train[idx]
                hr_np = hr_train[idx]

                optimizerD.zero_grad()
                optimizerG.zero_grad()

                padded_hr_np = pad_HR_adj(hr_np, agsr_args.padding)
                lr_t = torch.from_numpy(lr_np).float().to(DEVICE)
                padded_hr = torch.from_numpy(padded_hr_np).float().to(DEVICE)

                eig_val_hr, U_hr = torch.linalg.eigh(padded_hr)

                masks_d = [m.to(DEVICE) for m in all_masks[idx]]
                model_outputs, net_outs, start_gcn_outs, layer_outs = model(
                    lr_t, agsr_args.lr_dim, agsr_args.hr_dim, masks_d
                )

                mse_loss = (
                    agsr_args.lmbda * mse_loss_fn(net_outs, start_gcn_outs)
                    + mse_loss_fn(model.layer.gsr.weights, U_hr)
                    + mse_loss_fn(model_outputs, padded_hr)
                )

                real_data = model_outputs.detach()
                fake_data = gaussian_noise_layer(padded_hr, agsr_args)
                gt_topo = all_gt_topos[idx]

                d_real = netD(real_data)
                d_fake = netD(fake_data, topo=gt_topo)

                dc_loss_real = bce_loss_fn(d_real, torch.ones(1, 1, device=DEVICE))
                dc_loss_fake = bce_loss_fn(d_fake, torch.zeros(1, 1, device=DEVICE))
                dc_loss = dc_loss_real + dc_loss_fake

                dc_loss.backward()
                optimizerD.step()

                d_fake = netD(gaussian_noise_layer(padded_hr, agsr_args), topo=gt_topo)
                gen_loss = bce_loss_fn(d_fake, torch.ones(1, 1, device=DEVICE))
                generator_loss = gen_loss + mse_loss
                generator_loss.backward()
                optimizerG.step()

                epoch_loss.append(generator_loss.item())

            print(
                f"[Full train] Epoch {epoch + 1}/{agsr_args.epochs} "
                f"[{time.time()-t0:.1f}s] loss={np.mean(epoch_loss):.5f}"
            )

        # ---- Generate submission every N epochs ----
        if (epoch + 1) % submission_every == 0:
            print(f"\n===== Generating submission at epoch {epoch + 1} =====")
            model.eval()

            hr_predictions = np.zeros((n_test, 268, 268), dtype=np.float32)

            with torch.no_grad():
                for i in tqdm(range(n_test), desc=f"Predicting test set at epoch {epoch+1}", leave=False):
                    lr_t = torch.from_numpy(lr_test[i]).float().to(DEVICE)
                    preds, _, _, _ = model(
                        lr_t,
                        agsr_args.lr_dim,
                        agsr_args.hr_dim,
                        [m.to(DEVICE) for m in test_masks[i]]
                    )
                    pred_np = preds.detach().cpu().numpy()

                    # Extract center 268x268 from padded 320x320
                    hr_predictions[i] = pred_np[
                        padding:padding + 268,
                        padding:padding + 268
                    ]

            submission_path = f"./submission_epoch_{epoch + 1}.csv"
            generate_submission(hr_predictions, output_path=submission_path)

            # Optional: save checkpoint too
            torch.save(model.state_dict(), f"./chrisnet_epoch_{epoch + 1}.pth")
            print(f"Model checkpoint saved to ./chrisnet_epoch_{epoch + 1}.pth")

            model.train()

    # Final prediction after all epochs
    model.eval()
    hr_predictions = np.zeros((n_test, 268, 268), dtype=np.float32)

    with torch.no_grad():
        for i in range(n_test):
            lr_t = torch.from_numpy(lr_test[i]).float().to(DEVICE)
            preds, _, _, _ = model(
                lr_t,
                agsr_args.lr_dim,
                agsr_args.hr_dim,
                [m.to(DEVICE) for m in test_masks[i]]
            )
            pred_np = preds.detach().cpu().numpy()

            # Extract center 268x268 from padded 320x320
            hr_predictions[i] = pred_np[
                padding:padding + 268,
                padding:padding + 268
            ]

    return hr_predictions

def generate_submission(hr_predictions, output_path="./submission.csv"):
    """
    hr_predictions: numpy array of shape (n_samples, 268, 268)
    Vectorizes each matrix, flattens all, and writes submission CSV.
    """
    n_samples = hr_predictions.shape[0]
    n_roi = 268
    vec_len = n_roi * (n_roi - 1) // 2  # 35778

    # Vectorize each predicted matrix
    pred_vecs = np.zeros((n_samples, vec_len), dtype=np.float64)
    for i in range(n_samples):
        pred_vecs[i] = MatrixVectorizer.vectorize(hr_predictions[i])

    # Flatten to 1D
    melted = pred_vecs.flatten()
    print(f"Submission array length: {len(melted)} (expected {n_samples * vec_len})")

    # Create submission DataFrame
    submission = pd.DataFrame({
        "ID": np.arange(1, len(melted) + 1),
        "Predicted": melted,
    })
    submission.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")


if __name__ == "__main__":
    SEED = 42
    set_seed(SEED)
    lr_train, hr_train = load_data()
    run_3_fold_cross_validation(lr_train, hr_train, random_state=SEED)

    # --- Generate test submissions during training ---
    print("\n===== Generating Test Submission =====")
    lr_test = load_test_data()
    set_seed(SEED)
    hr_predictions = train_full_and_predict(
        lr_train,
        hr_train,
        lr_test,
        seed=SEED,
        submission_every=10
    )
    generate_submission(hr_predictions, output_path="./submission_final.csv")