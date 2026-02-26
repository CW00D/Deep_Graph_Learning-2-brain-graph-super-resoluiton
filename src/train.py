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


def _compute_metricts_one_graph(pred_mat, gt_mat, mae_bc, mae_ec, mae_pc, pred_1d_list, gt_1d_list):
    pred_graph = nx.from_numpy_array(pred_mat, edge_attr="weight")
    gt_graph = nx.from_numpy_array(gt_mat, edge_attr="weight")

    # Compute centrality measures
    pred_bc = nx.betweenness_centrality(pred_graph, weight="weight")
    pred_ec = nx.eigenvector_centrality(pred_graph, weight="weight")
    pred_pc = nx.pagerank(pred_graph, weight="weight")

    gt_bc = nx.betweenness_centrality(gt_graph, weight="weight")
    gt_ec = nx.eigenvector_centrality(gt_graph, weight="weight")
    gt_pc = nx.pagerank(gt_graph, weight="weight")

    # Convert centrality dictionaries to lists
    pred_bc_values = list(pred_bc.values())
    pred_ec_values = list(pred_ec.values())
    pred_pc_values = list(pred_pc.values())

    gt_bc_values = list(gt_bc.values())
    gt_ec_values = list(gt_ec.values())
    gt_pc_values = list(gt_pc.values())

    # Compute MAEs
    mae_bc.append(mean_absolute_error(pred_bc_values, gt_bc_values))
    mae_ec.append(mean_absolute_error(pred_ec_values, gt_ec_values))
    mae_pc.append(mean_absolute_error(pred_pc_values, gt_pc_values))

    # Vectorize matrices
    pred_1d_list.append(MatrixVectorizer.vectorize(pred_mat))
    gt_1d_list.append(MatrixVectorizer.vectorize(gt_mat))


def get_final_metrics(output_graphs_arr):
    # Initialize lists to store MAEs for each centrality measure
    mae_bc = []
    mae_ec = []
    mae_pc = []

    pred_1d_list = []
    gt_1d_list = []

    # Iterate over each test sample
    for (pred_mat, gt_mat) in output_graphs_arr:

        pred_mat = pred_mat.detach().cpu().numpy()
        gt_mat = gt_mat.detach().cpu().numpy()

        # this is needed because we use batching
        if pred_mat.ndim == 3:
            for b in range(pred_mat.shape[0]):
                _compute_metricts_one_graph(pred_mat[b], gt_mat[b], mae_bc, mae_ec, mae_pc, pred_1d_list, gt_1d_list)
        else:
            _compute_metricts_one_graph(pred_mat, gt_mat, mae_bc, mae_ec, mae_pc, pred_1d_list, gt_1d_list)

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

    print("MAE: ", mae)
    print("PCC: ", pcc)
    print("Jensen-Shannon Distance: ", js_dis)
    print("Average MAE betweenness centrality:", avg_mae_bc)
    print("Average MAE eigenvector centrality:", avg_mae_ec)
    print("Average MAE PageRank centrality:", avg_mae_pc)


def run_3_fold_cross_validation(lr, hr, random_state):
    kf = KFold(n_splits=3, shuffle=True, random_state=random_state)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(lr)):
        print(f"\n===== Fold {fold} =====")
        # split the data
        X_train, X_val = lr[train_idx], lr[val_idx]
        Y_train, Y_val = hr[train_idx], hr[val_idx]

        print()

        # initialize model

        train_dataset = BrainDataset(X_train, Y_train)
        val_dataset = BrainDataset(X_val, Y_val)

        model = DummyModel().to(DEVICE)

        # train model
        train_fold(model, train_dataset, val_dataset, seed=random_state)

        # collect metrics


def train_fold(model, train_dataset, val_dataset, seed=42):

    EPOCHS = 2
    BATCH_SIZE = 16
    L_RATE = 1e-3

    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, generator=g, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, pin_memory=True)

    # optimizer
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=L_RATE)
    loss_fn = nn.L1Loss()

    for epoch in range(EPOCHS):

        # train
        model.train()
        train_loss_running = 0.0
        for x_train, y_train in tqdm(train_loader, desc=f"Train epoch {epoch + 1}"):

            x_train = x_train.to(DEVICE)
            y_train = y_train.to(DEVICE)
            optimizer.zero_grad()

            output_graph = model(x_train)

            train_loss = loss_fn(output_graph, y_train)

            train_loss.backward()

            optimizer.step()
            train_loss_running += train_loss.item()

        avg_train = train_loss_running / len(train_loader)

        # val
        model.eval()
        val_loss_running = 0.0
        output_mats_arr = []
        with torch.no_grad():
            for x_val, y_val in tqdm(val_loader, desc=f"Val epoch {epoch + 1}"):
                x_val = x_val.to(DEVICE)
                y_val = y_val.to(DEVICE)
                output_mats = model(x_val)
                val_loss = loss_fn(output_mats, y_val)
                val_loss_running += val_loss.item()

                if epoch == EPOCHS - 1:
                    output_mats_arr.append((output_mats, y_val))

            if epoch == EPOCHS - 1:
                # We are in the final epoch and we should collect metrics
                get_final_metrics(output_mats_arr)

        avg_val = val_loss_running / len(val_loader)

        print(f"Epoch {epoch + 1}: train_L1={avg_train:.5f} val_L1={avg_val:.5f}")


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