"""
train_stpgsr.py
===============
Training, 3-fold cross-validation, and test prediction for STP-GSR.

Usage
-----
    python -m src.training.train_stpgsr

This will:
  1. Run 3-fold CV on the 167 training samples and log metrics to MLflow
  2. Retrain on the full training set
  3. Generate submission.csv for Kaggle

Key design decisions
--------------------
  - Inductive: model sees only training-fold graphs, never validation or test
  - 3-fold CV via KFold(shuffle=True, random_state=SEED)
  - Gradient accumulation over `batch_accumulation` steps (simulates batch=16)
  - Predictions clipped to [0, 1] per spec §3.1 Note 4
  - Submission format: ID (1..N), Predicted (flattened upper-tri HR predictions)
"""

import random
import time
from types import SimpleNamespace

import mlflow
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold
import torch
import torch.nn as nn

from src.matrix_vectorizer import MatrixVectorizer
from src.models.StpGsr.model import STPGSR


# ---------------------------------------------------------------------------
# Device
# ---------------------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------

def make_args() -> SimpleNamespace:
    return SimpleNamespace(
        n_source=160,
        n_target=268,
        hidden_dim=268,
        num_heads_primal=4,
        num_heads_dual=1,
        dropout=0.2,
        epochs=60,
        lr=0.005,
        weight_decay=0.0,
        batch_accumulation=16,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def precompute_gt_centralities(hr_data: np.ndarray) -> list:
    """Pre-compute centrality dicts for all HR ground-truth graphs."""
    print("Precomputing GT centralities...")
    cache = []
    for mat in hr_data:
        g = nx.from_numpy_array(mat, edge_attr="weight")
        cache.append({
            "bc": list(nx.betweenness_centrality(g, weight="weight").values()),
            "ec": list(nx.eigenvector_centrality(g, weight="weight", max_iter=1000).values()),
            "pc": list(nx.pagerank(g, weight="weight").values()),
        })
    return cache


def get_metrics(
    output_graphs_arr: list,
    gt_centralities_cache: list = None,
    final_metrics: bool = False,
) -> dict:
    """
    Compute MAE, PCC, JSD and (optionally) centrality MAEs.

    output_graphs_arr : list of (pred_tensor, gt_tensor) each (1, N, N)
    """
    mae_bc, mae_ec, mae_pc = [], [], []
    pred_1d_list, gt_1d_list = [], []
    sample_idx = 0

    for pred_mat, gt_mat in output_graphs_arr:
        pred_np = pred_mat.detach().cpu().numpy()
        gt_np = gt_mat.detach().cpu().numpy()

        for b in range(pred_np.shape[0]):
            p, g = pred_np[b], gt_np[b]
            pred_1d_list.append(MatrixVectorizer.vectorize(p))
            gt_1d_list.append(MatrixVectorizer.vectorize(g))

            if final_metrics and gt_centralities_cache is not None:
                gt_c = gt_centralities_cache[sample_idx]
                pred_g = nx.from_numpy_array(p, edge_attr="weight")
                pred_bc = list(nx.betweenness_centrality(pred_g, weight="weight").values())
                pred_ec = list(nx.eigenvector_centrality(pred_g, weight="weight", max_iter=1000).values())
                pred_pc = list(nx.pagerank(pred_g, weight="weight").values())
                mae_bc.append(mean_absolute_error(pred_bc, gt_c["bc"]))
                mae_ec.append(mean_absolute_error(pred_ec, gt_c["ec"]))
                mae_pc.append(mean_absolute_error(pred_pc, gt_c["pc"]))

            sample_idx += 1

    pred_1d = np.concatenate(pred_1d_list)
    gt_1d = np.concatenate(gt_1d_list)

    eps = 1e-12
    pred_norm = pred_1d / (pred_1d.sum() + eps)
    gt_norm = gt_1d / (gt_1d.sum() + eps)

    try:
        pcc = float(pearsonr(pred_1d, gt_1d)[0])
    except Exception:
        pcc = 0.0

    metrics = {
        "mae": float(mean_absolute_error(pred_1d, gt_1d)),
        "pcc": pcc,
        "js_distance": float(jensenshannon(pred_norm, gt_norm)),
    }

    if final_metrics and gt_centralities_cache is not None:
        metrics.update({
            "mae_bc": float(np.mean(mae_bc)),
            "mae_ec": float(np.mean(mae_ec)),
            "mae_pc": float(np.mean(mae_pc)),
        })

    return metrics


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(
    hr_path: str = "./data/hr_train.csv",
    lr_path: str = "./data/lr_train.csv",
) -> tuple:
    df_hr = pd.read_csv(hr_path)
    df_lr = pd.read_csv(lr_path)
    print(f"HR train shape: {df_hr.shape}, LR train shape: {df_lr.shape}")

    hr_vec = df_hr.to_numpy()
    lr_vec = df_lr.to_numpy()
    n = hr_vec.shape[0]

    hr_train = np.zeros((n, 268, 268), dtype=np.float32)
    lr_train = np.zeros((n, 160, 160), dtype=np.float32)

    for i in range(n):
        hr_train[i] = MatrixVectorizer.anti_vectorize(hr_vec[i], 268, False)
        lr_train[i] = MatrixVectorizer.anti_vectorize(lr_vec[i], 160, False)

    print(f"LR matrices: {lr_train.shape}, HR matrices: {hr_train.shape}")
    return lr_train, hr_train


def load_test_data(lr_test_path: str = "./data/lr_test.csv") -> np.ndarray:
    df_lr = pd.read_csv(lr_test_path)
    print(f"LR test shape: {df_lr.shape}")
    lr_vec = df_lr.to_numpy()
    n = lr_vec.shape[0]
    lr_test = np.zeros((n, 160, 160), dtype=np.float32)
    for i in range(n):
        lr_test[i] = MatrixVectorizer.anti_vectorize(lr_vec[i], 160, False)
    print(f"LR test matrices: {lr_test.shape}")
    return lr_test


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _build_model(args: SimpleNamespace) -> nn.Module:
    return STPGSR(
        n_source=args.n_source,
        n_target=args.n_target,
        hidden_dim=args.hidden_dim,
        num_heads_primal=args.num_heads_primal,
        num_heads_dual=args.num_heads_dual,
        dropout=args.dropout,
    ).to(DEVICE)


def _run_epoch(
    model: nn.Module,
    indices: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    optimizer: torch.optim.Optimizer,
    loss_fn: nn.Module,
    batch_accumulation: int,
    train: bool = True,
) -> float:
    """Run one epoch over samples in `indices`. Returns mean loss."""
    if train:
        model.train()
    else:
        model.eval()

    n = len(indices)
    epoch_loss = 0.0
    optimizer.zero_grad()
    acc_count = 0

    ctx = torch.enable_grad() if train else torch.no_grad()
    with ctx:
        for step, idx in enumerate(indices):
            lr_t = torch.from_numpy(X[idx]).float().to(DEVICE)
            hr_t = torch.from_numpy(Y[idx]).float().to(DEVICE)

            pred = model(lr_t)
            loss = loss_fn(pred, hr_t) / batch_accumulation
            epoch_loss += loss.item() * batch_accumulation

            if train:
                loss.backward()
                acc_count += 1
                if acc_count == batch_accumulation or step == n - 1:
                    optimizer.step()
                    optimizer.zero_grad()
                    acc_count = 0

    return epoch_loss / n


# ---------------------------------------------------------------------------
# Single-fold training
# ---------------------------------------------------------------------------

def train_fold_stpgsr(
    X_train: np.ndarray,
    Y_train: np.ndarray,
    X_val: np.ndarray,
    Y_val: np.ndarray,
    args: SimpleNamespace,
    fold_id: int,
    seed: int = 42,
) -> list:
    """
    Train STP-GSR for one CV fold.

    Returns
    -------
    val_mats_arr : list of (pred_tensor, gt_tensor), each (1, 268, 268)
    """
    set_seed(seed)

    model = _build_model(args)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.L1Loss()
    n_train = len(X_train)

    for epoch in range(args.epochs):
        indices = np.random.permutation(n_train)
        avg_loss = _run_epoch(
            model, indices, X_train, Y_train,
            optimizer, loss_fn, args.batch_accumulation, train=True,
        )

        log_this_epoch = (epoch + 1) % 10 == 0 or epoch == args.epochs - 1

        if log_this_epoch:
            model.eval()
            val_mats = []
            with torch.no_grad():
                for i in range(len(X_val)):
                    lr_t = torch.from_numpy(X_val[i]).float().to(DEVICE)
                    hr_t = torch.from_numpy(Y_val[i]).float().to(DEVICE)
                    pred = model(lr_t).clamp(0.0, 1.0)
                    val_mats.append((pred.unsqueeze(0), hr_t.unsqueeze(0)))

            val_metrics = get_metrics(val_mats, final_metrics=False)
            print(
                f"[Fold {fold_id}] Epoch {epoch+1:3d}/{args.epochs}"
                f"  train_L1={avg_loss:.5f}"
                f"  val_MAE={val_metrics['mae']:.5f}"
                f"  val_PCC={val_metrics['pcc']:.5f}"
                f"  val_JSD={val_metrics['js_distance']:.5f}"
            )
            mlflow.log_metric(f"fold{fold_id}_train_loss", avg_loss, step=epoch + 1)
            mlflow.log_metric(f"fold{fold_id}_val_mae", val_metrics["mae"], step=epoch + 1)
            mlflow.log_metric(f"fold{fold_id}_val_pcc", val_metrics["pcc"], step=epoch + 1)
        else:
            print(f"[Fold {fold_id}] Epoch {epoch+1:3d}/{args.epochs}  train_L1={avg_loss:.5f}")

    # Final validation predictions
    model.eval()
    val_mats_arr = []
    with torch.no_grad():
        for i in range(len(X_val)):
            lr_t = torch.from_numpy(X_val[i]).float().to(DEVICE)
            hr_t = torch.from_numpy(Y_val[i]).float().to(DEVICE)
            pred = model(lr_t).clamp(0.0, 1.0)
            val_mats_arr.append((pred.unsqueeze(0), hr_t.unsqueeze(0)))

    return val_mats_arr


# ---------------------------------------------------------------------------
# 3-fold cross-validation
# ---------------------------------------------------------------------------

def run_3_fold_cross_validation(
    lr: np.ndarray,
    hr: np.ndarray,
    random_state: int = 42,
    get_final_metrics: bool = False,
) -> None:
    args = make_args()
    kf = KFold(n_splits=3, shuffle=True, random_state=random_state)

    mlflow.set_experiment("DGBL-coursework")
    run_name = (
        f"STPGSR_lr{args.lr}_ep{args.epochs}"
        f"_heads{args.num_heads_primal}-{args.num_heads_dual}"
    )

    gt_centralities = precompute_gt_centralities(hr) if get_final_metrics else None

    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({
            "model": "STP-GSR",
            "n_source": args.n_source,
            "n_target": args.n_target,
            "hidden_dim": args.hidden_dim,
            "num_heads_primal": args.num_heads_primal,
            "num_heads_dual": args.num_heads_dual,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "lr": args.lr,
            "batch_accumulation": args.batch_accumulation,
            "seed": random_state,
        })

        fold_metrics_list = []
        val_mats_all = []
        val_idx_all = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(lr)):
            print(f"\n{'='*60}")
            print(f"FOLD {fold + 1} / 3")
            print(f"{'='*60}")

            t0 = time.time()
            val_mats = train_fold_stpgsr(
                X_train=lr[train_idx],
                Y_train=hr[train_idx],
                X_val=lr[val_idx],
                Y_val=hr[val_idx],
                args=args,
                fold_id=fold + 1,
                seed=random_state,
            )
            elapsed = time.time() - t0
            print(f"Fold {fold+1} training time: {elapsed:.1f}s")
            mlflow.log_metric(f"fold{fold+1}_train_time_s", elapsed)

            val_mats_all.append(val_mats)
            val_idx_all.append(val_idx)

        # Metrics and fold CSVs
        for fold, (val_mats, val_idx) in enumerate(zip(val_mats_all, val_idx_all)):
            fold_gt = (
                [gt_centralities[i] for i in val_idx]
                if get_final_metrics else None
            )
            print(f"\nMetrics for fold {fold + 1}...")
            fold_metrics = get_metrics(
                val_mats,
                gt_centralities_cache=fold_gt,
                final_metrics=get_final_metrics,
            )
            fold_metrics_list.append(fold_metrics)

            for k, v in fold_metrics.items():
                mlflow.log_metric(f"fold{fold+1}_{k}", v)
            print(f"Fold {fold+1}: {fold_metrics}")

            _save_fold_csv(val_mats, fold_num=fold + 1)

        # Summary
        print(f"\n{'='*60}\nCROSS-VALIDATION SUMMARY\n{'='*60}")
        for key in fold_metrics_list[0]:
            values = np.array([m[key] for m in fold_metrics_list])
            mean_v, std_v = float(np.mean(values)), float(np.std(values))
            mlflow.log_metric(f"mean_{key}", mean_v)
            mlflow.log_metric(f"std_{key}", std_v)
            print(f"  {key:20s}: {mean_v:.5f} ± {std_v:.5f}")


def _save_fold_csv(val_mats: list, fold_num: int) -> None:
    pred_vecs = []
    for pred_t, _ in val_mats:
        pred_np = pred_t.detach().cpu().numpy()
        for b in range(pred_np.shape[0]):
            pred_vecs.append(MatrixVectorizer.vectorize(pred_np[b]))

    melted = np.array(pred_vecs).flatten()
    df = pd.DataFrame({"ID": np.arange(1, len(melted) + 1), "Predicted": melted})
    out_path = f"predictions_fold_{fold_num}.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path}  (shape: {df.shape})")


# ---------------------------------------------------------------------------
# Full training + test prediction
# ---------------------------------------------------------------------------

def train_full_and_predict(
    lr_train: np.ndarray,
    hr_train: np.ndarray,
    lr_test: np.ndarray,
    seed: int = 42,
) -> np.ndarray:
    set_seed(seed)
    args = make_args()

    model = _build_model(args)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    loss_fn = nn.L1Loss()
    n_train = len(lr_train)

    print(f"\nTraining on full dataset ({n_train} samples) for {args.epochs} epochs...")
    for epoch in range(args.epochs):
        indices = np.random.permutation(n_train)
        avg_loss = _run_epoch(
            model, indices, lr_train, hr_train,
            optimizer, loss_fn, args.batch_accumulation, train=True,
        )
        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            print(f"  Epoch {epoch+1:3d}/{args.epochs}  loss={avg_loss:.5f}")

    # Predict on test set
    model.eval()
    n_test = len(lr_test)
    hr_predictions = np.zeros((n_test, 268, 268), dtype=np.float32)

    print(f"\nPredicting HR for {n_test} test samples...")
    with torch.no_grad():
        for i in range(n_test):
            lr_t = torch.from_numpy(lr_test[i]).float().to(DEVICE)
            hr_predictions[i] = model(lr_t).clamp(0.0, 1.0).cpu().numpy()

    return hr_predictions


def generate_submission(
    hr_predictions: np.ndarray,
    output_path: str = "./submission.csv",
) -> None:
    n = hr_predictions.shape[0]
    vec_len = 268 * 267 // 2  # 35778

    pred_vecs = np.zeros((n, vec_len), dtype=np.float64)
    for i in range(n):
        pred_vecs[i] = MatrixVectorizer.vectorize(hr_predictions[i])

    melted = pred_vecs.flatten()
    print(f"Submission length: {len(melted)}  (expected {n * vec_len})")

    df = pd.DataFrame({"ID": np.arange(1, len(melted) + 1), "Predicted": melted})
    df.to_csv(output_path, index=False)
    print(f"Submission saved to {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SEED = 42
    set_seed(SEED)

    lr_train, hr_train = load_data()

    run_3_fold_cross_validation(lr_train, hr_train, random_state=SEED, get_final_metrics=False)

    print(f"\n{'='*60}\nGENERATING KAGGLE SUBMISSION\n{'='*60}")
    lr_test = load_test_data()
    set_seed(SEED)
    hr_preds = train_full_and_predict(lr_train, hr_train, lr_test, seed=SEED)
    generate_submission(hr_preds, output_path="./submission.csv")