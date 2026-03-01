# THIS IS THE BASED TRAINING SCRIPT, CREATE A NEW ONE FOR EACH MODEL USING THIS ONE AS THE BASE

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


import os
import random

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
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


def _compute_metricts_one_graph(pred_mat, gt_mat, mae_bc, mae_ec, mae_pc, pred_1d_list, gt_1d_list, gt_cent=None, final_metrics=False):
    if final_metrics:
        pred_graph = nx.from_numpy_array(pred_mat, edge_attr="weight")
        # Compute centrality measures for prediction
        pred_bc = nx.betweenness_centrality(pred_graph, weight="weight")
        pred_ec = nx.eigenvector_centrality(pred_graph, weight="weight")
        pred_pc = nx.pagerank(pred_graph, weight="weight")

        # Use precomputed GT centralities if available
        if gt_cent is not None:
            gt_bc_values = gt_cent["bc"]
            gt_ec_values = gt_cent["ec"]
            gt_pc_values = gt_cent["pc"]
        else:
            gt_graph = nx.from_numpy_array(gt_mat, edge_attr="weight")
            gt_bc_values = list(nx.betweenness_centrality(gt_graph, weight="weight").values())
            gt_ec_values = list(nx.eigenvector_centrality(gt_graph, weight="weight").values())
            gt_pc_values = list(nx.pagerank(gt_graph, weight="weight").values())

        # Convert centrality dictionaries to lists
        pred_bc_values = list(pred_bc.values())
        pred_ec_values = list(pred_ec.values())
        pred_pc_values = list(pred_pc.values())

        # Compute MAEs
        mae_bc.append(mean_absolute_error(pred_bc_values, gt_bc_values))
        mae_ec.append(mean_absolute_error(pred_ec_values, gt_ec_values))
        mae_pc.append(mean_absolute_error(pred_pc_values, gt_pc_values))

    # Vectorize matrices
    pred_1d_list.append(MatrixVectorizer.vectorize(pred_mat))
    gt_1d_list.append(MatrixVectorizer.vectorize(gt_mat))


def run_3_fold_cross_validation(lr, hr, random_state):
    kf = KFold(n_splits=3, shuffle=True, random_state=random_state)

    hyperparams = {
        "EPOCHS": 4,
        "BATCH_SIZE": 16,
        "L_RATE": 1e-3,
        "WEIGHT_DECAY": 0
    }
    mlflow.set_experiment("DGBL-coursework")

    model_name = DummyModel.__name__  # substitute with your model class
    title = f"{model_name}_bs-{hyperparams['BATCH_SIZE']}_Lr-{hyperparams['L_RATE']}_Wd-{hyperparams['WEIGHT_DECAY']}"

    with mlflow.start_run(run_name=title) as run:
        mlflow.log_param("batch_size", hyperparams["BATCH_SIZE"])
        mlflow.log_param("epochs", hyperparams["EPOCHS"])
        mlflow.log_param("learning_rate", hyperparams["L_RATE"])
        mlflow.log_param("weight_decay", hyperparams["WEIGHT_DECAY"])
        mlflow.log_param("seed", random_state)

        fold_metrics_list = []
        output_mats_arr_all_folds = []
        val_indices_all_folds = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(lr)):

            print(f"\n===== Fold {fold} =====")
            # split the data
            X_train, X_val = lr[train_idx], lr[val_idx]
            Y_train, Y_val = hr[train_idx], hr[val_idx]

            # initialize model per fold
            model = DummyModel().to(DEVICE)  # substitute with your model

            train_dataset = BrainDataset(X_train, Y_train)
            val_dataset = BrainDataset(X_val, Y_val)

            # train model and collect metrics
            output_mats_arr = train_fold(
                model, train_dataset, val_dataset, hyperparams, fold, seed=random_state)

            output_mats_arr_all_folds.append(output_mats_arr)
            val_indices_all_folds.append(val_idx)

        GET_FINAL_METRICS = False
        # Precompute GT centralities for all HR samples once
        if (GET_FINAL_METRICS):
            print("Precomputing GT centralities for all HR samples...")
            all_gt_centralities = precompute_gt_centralities(hr)

        for fold, (output_mats_arr, val_idx) in enumerate(zip(output_mats_arr_all_folds, val_indices_all_folds)):
            # Build per-fold GT centrality cache in validation order
            if (GET_FINAL_METRICS):
                fold_gt_cache = [all_gt_centralities[i] for i in val_idx]
            else:
                fold_gt_cache = None

            print(f"Calculating metrics of fold-{fold}")
            fold_metrics = get_metrics(output_mats_arr, gt_centralities_cache=fold_gt_cache,
                                       final_metrics=GET_FINAL_METRICS)
            fold_metrics_list.append(fold_metrics)
            for metric_name, value in fold_metrics.items():
                # Log per-fold metrics
                mlflow.log_metric(f"fold{fold}_{metric_name}", value)

        # Compute and log mean +- std across folds
        all_keys = fold_metrics_list[0].keys()
        for key in all_keys:
            values = np.array([m[key] for m in fold_metrics_list])
            mean_val = np.mean(values)
            std_val = np.std(values)
            mlflow.log_metric(f"mean_{key}", mean_val)
            mlflow.log_metric(f"std_{key}", std_val)
            print(f"CV {key}: {mean_val:.5f} ± {std_val:.5f}")


def train_fold(model, train_dataset, val_dataset, hyperparams, fold_id, seed=42):

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_dataset, batch_size=hyperparams["BATCH_SIZE"],
                              shuffle=True, generator=g, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=hyperparams["BATCH_SIZE"], shuffle=False, pin_memory=True)

    # optimizer
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=hyperparams["L_RATE"])
    loss_fn = nn.L1Loss()

    for epoch in range(hyperparams["EPOCHS"]):

        # train
        model.train()
        train_loss_running = 0.0
        train_mats_arr = []
        for x_train, y_train in tqdm(train_loader, desc=f"Train epoch {epoch + 1}"):

            x_train = x_train.to(DEVICE)
            y_train = y_train.to(DEVICE)
            optimizer.zero_grad()

            output_graph = model(x_train)

            train_loss = loss_fn(output_graph, y_train)

            train_loss.backward()

            optimizer.step()
            train_loss_running += train_loss.item()
            train_mats_arr.append((output_graph.detach(), y_train.detach()))

        avg_train = train_loss_running / len(train_loader)

        # log train metrics (mae, pcc, js_distance)
        train_metrics = get_metrics(train_mats_arr, final_metrics=False)
        for metric_name, value in train_metrics.items():
            mlflow.log_metric(f"fold_{fold_id}_train_{metric_name}", value, step=epoch + 1)

        # val
        model.eval()
        val_loss_running = 0.0
        val_mats_arr = []
        with torch.no_grad():
            for x_val, y_val in tqdm(val_loader, desc=f"Val epoch {epoch + 1}"):
                x_val = x_val.to(DEVICE)
                y_val = y_val.to(DEVICE)
                output_mats = model(x_val)
                val_loss = loss_fn(output_mats, y_val)
                val_loss_running += val_loss.item()

                val_mats_arr.append((output_mats, y_val))

        avg_val = val_loss_running / len(val_loader)

        # log val metrics (mae, pcc, js_distance)
        val_metrics = get_metrics(val_mats_arr, final_metrics=False)
        for metric_name, value in val_metrics.items():
            mlflow.log_metric(f"fold_{fold_id}_val_{metric_name}", value, step=epoch + 1)

        print(f"Epoch {epoch + 1}: train_L1={avg_train:.5f} val_L1={avg_val:.5f}")
        print(
            f"  Train - MAE={train_metrics['mae']:.5f} PCC={train_metrics['pcc']:.5f} JS={train_metrics['js_distance']:.5f}")
        print(
            f"  Val   - MAE={val_metrics['mae']:.5f} PCC={val_metrics['pcc']:.5f} JS={val_metrics['js_distance']:.5f}")
        mlflow.log_metric(f"fold_{fold_id}_train_loss", avg_train, step=epoch + 1)
        mlflow.log_metric(f"fold_{fold_id}_val_loss", avg_val, step=epoch + 1)

    return val_mats_arr


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor(1.0))

    def forward(self, x):
        B = x.shape[0]

        x = torch.nn.functional.interpolate(
            x.unsqueeze(1),
            size=(268, 268),
            mode="bilinear",
            align_corners=False
        ).squeeze(1)

        x = self.alpha * x
        x = (x + x.transpose(1, 2)) / 2
        return torch.relu(x)


def load_data():
    df_hr_train = pd.read_csv("./data/hr_train.csv")
    df_lr_train = pd.read_csv("./data/lr_train.csv")
    print(df_hr_train.shape)
    print(df_lr_train.shape)

    # Basic checks to ensure data follows coursework details
    # check_for_nan(df_hr_train)
    # check_for_negatives(df_hr_train)
    # check_for_nan(df_lr_train)
    # check_for_negatives(df_lr_train)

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


if __name__ == "__main__":
    SEED = 42
    set_seed(SEED)
    lr_train, hr_train = load_data()
    run_3_fold_cross_validation(lr_train, hr_train, random_state=SEED)