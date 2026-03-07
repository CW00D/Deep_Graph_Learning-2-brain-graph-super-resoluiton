"""
train_stpgsr.py  (STP-GSR+ version)
=====================================
Training, 3-fold CV, and test prediction for STP-GSR+.

Changes from the original
--------------------------
1. Hyperparameters updated for the wider/deeper model.
2. CosineAnnealingLR scheduler (prevents loss plateau at fixed LR).
3. Gradient clipping (max_norm=1.0) — stabilises dual-GTB gradients.
4. Dual edge index pre-built before training starts (avoids first-pass pause).
5. Correct gradient-accumulation handling for partial final batches.
6. Validation clamping done only at eval time, not during loss computation.
"""

import time
from types import SimpleNamespace

import mlflow
import networkx as nx
import numpy as np
import pandas as pd
import random
from scipy.stats import pearsonr
from scipy.spatial.distance import jensenshannon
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

def make_stpgsr_args() -> SimpleNamespace:
    return SimpleNamespace(
        # ---- Architecture (must match model.py defaults) ----
        n_source=160,
        n_target=268,
        primal_hidden=320,       # IMPROVEMENT 1: wider Stage A
        num_heads_primal=4,
        dual_dim=4,             # IMPROVEMENT 2: wider Stage B (was 1)
        num_heads_dual=2,        # IMPROVEMENT 2: 2 heads  (was 1)
        correction_hidden=128,   # IMPROVEMENT 3: correction MLP
        dropout=0.2,
        # ---- Training ----
        epochs=100,              # cosine schedule benefits from more epochs
        lr=0.005,
        weight_decay=1e-5,
        batch_accumulation=16,
        grad_clip=1.0,
        scheduler_eta_min=1e-5,
    )


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def precompute_gt_centralities(hr_data: np.ndarray) -> list:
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
    mae_bc, mae_ec, mae_pc = [], [], []
    pred_1d_list, gt_1d_list = [], []
    sample_idx = 0

    for (pred_mat, gt_mat) in output_graphs_arr:
        pred_np = pred_mat.detach().cpu().numpy()
        gt_np   = gt_mat.detach().cpu().numpy()
        for b in range(pred_np.shape[0]):
            p, g = pred_np[b], gt_np[b]
            pred_1d_list.append(MatrixVectorizer.vectorize(p))
            gt_1d_list.append(MatrixVectorizer.vectorize(g))
            if final_metrics and gt_centralities_cache is not None:
                gt_c = gt_centralities_cache[sample_idx]
                pg = nx.from_numpy_array(p, edge_attr="weight")
                mae_bc.append(mean_absolute_error(
                    list(nx.betweenness_centrality(pg, weight="weight").values()),
                    gt_c["bc"]))
                mae_ec.append(mean_absolute_error(
                    list(nx.eigenvector_centrality(pg, weight="weight", max_iter=1000).values()),
                    gt_c["ec"]))
                mae_pc.append(mean_absolute_error(
                    list(nx.pagerank(pg, weight="weight").values()),
                    gt_c["pc"]))
            sample_idx += 1

    pred_1d = np.concatenate(pred_1d_list)
    gt_1d   = np.concatenate(gt_1d_list)
    eps = 1e-12
    pred_norm = pred_1d / (pred_1d.sum() + eps)
    gt_norm   = gt_1d   / (gt_1d.sum()   + eps)

    try:    pcc = pearsonr(pred_1d, gt_1d)[0]
    except: pcc = 0.0

    metrics = {
        "mae":         mean_absolute_error(pred_1d, gt_1d),
        "pcc":         float(pcc),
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
    print(f"LR: {lr_train.shape}  HR: {hr_train.shape}")
    return lr_train, hr_train


def load_test_data(lr_test_path: str = "./data/lr_test.csv") -> np.ndarray:
    df_lr = pd.read_csv(lr_test_path)
    lr_vec = df_lr.to_numpy()
    n = lr_vec.shape[0]
    lr_test = np.zeros((n, 160, 160), dtype=np.float32)
    for i in range(n):
        lr_test[i] = MatrixVectorizer.anti_vectorize(lr_vec[i], 160, False)
    print(f"LR test: {lr_test.shape}")
    return lr_test


# ---------------------------------------------------------------------------
# Model factory with pre-warmed dual index
# ---------------------------------------------------------------------------

def build_model(args: SimpleNamespace) -> STPGSR:
    """Instantiate STPGSR+ and pre-build the dual edge index."""
    model = STPGSR(
        n_source=args.n_source,
        n_target=args.n_target,
        primal_hidden=args.primal_hidden,
        num_heads_primal=args.num_heads_primal,
        dual_dim=args.dual_dim,
        num_heads_dual=args.num_heads_dual,
        correction_hidden=args.correction_hidden,
        dropout=args.dropout,
    ).to(DEVICE)
    # Pre-build dual edge index before training (avoids first-pass hang)
    model.dual_graph_learner._get_dual_edge_index(DEVICE)
    return model


# ---------------------------------------------------------------------------
# Single-fold training
# ---------------------------------------------------------------------------

def train_fold_stpgsr(
    X_train: np.ndarray, Y_train: np.ndarray,
    X_val:   np.ndarray, Y_val:   np.ndarray,
    args: SimpleNamespace,
    fold_id: int,
    seed: int = 42,
) -> list:
    set_seed(seed)
    model = build_model(args)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.scheduler_eta_min
    )
    loss_fn = nn.L1Loss()
    n_train = len(X_train)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        indices = np.random.permutation(n_train)
        optimizer.zero_grad()
        acc_count = 0

        for step, idx in enumerate(indices):
            lr_t = torch.from_numpy(X_train[idx]).float().to(DEVICE)
            hr_t = torch.from_numpy(Y_train[idx]).float().to(DEVICE)
            pred = model(lr_t)
            loss = loss_fn(pred, hr_t) / args.batch_accumulation
            loss.backward()
            epoch_loss += loss.item() * args.batch_accumulation
            acc_count += 1
            if acc_count == args.batch_accumulation or step == n_train - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()
                optimizer.zero_grad()
                acc_count = 0

        scheduler.step()
        avg_loss   = epoch_loss / n_train
        current_lr = scheduler.get_last_lr()[0]

        if (epoch + 1) % 10 == 0 or epoch == args.epochs - 1:
            model.eval()
            val_mats = []
            with torch.no_grad():
                for i in range(len(X_val)):
                    lr_t = torch.from_numpy(X_val[i]).float().to(DEVICE)
                    hr_t = torch.from_numpy(Y_val[i]).float().to(DEVICE)
                    pred = model(lr_t).clamp(0.0, 1.0)
                    val_mats.append((pred.unsqueeze(0), hr_t.unsqueeze(0)))
            vm = get_metrics(val_mats, final_metrics=False)
            print(
                f"[Fold {fold_id}] Ep {epoch+1:3d}/{args.epochs}"
                f"  L1={avg_loss:.5f}  lr={current_lr:.2e}"
                f"  MAE={vm['mae']:.5f}  PCC={vm['pcc']:.4f}  JSD={vm['js_distance']:.4f}"
            )
            mlflow.log_metric(f"fold_{fold_id}_train_loss", avg_loss,    step=epoch+1)
            mlflow.log_metric(f"fold_{fold_id}_val_mae",    vm["mae"],   step=epoch+1)
            mlflow.log_metric(f"fold_{fold_id}_val_pcc",    vm["pcc"],   step=epoch+1)
        else:
            print(f"[Fold {fold_id}] Ep {epoch+1:3d}/{args.epochs}  L1={avg_loss:.5f}  lr={current_lr:.2e}")

    # Final val predictions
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
    lr: np.ndarray, hr: np.ndarray,
    random_state: int = 42,
    get_final_metrics: bool = True,
) -> None:
    args = make_stpgsr_args()
    kf   = KFold(n_splits=3, shuffle=True, random_state=random_state)

    mlflow.set_experiment("DGBL-coursework")
    title = f"STPGSRplus_epochs{args.epochs}_dualDim{args.dual_dim}_phid{args.primal_hidden}"

    all_gt_centralities = precompute_gt_centralities(hr) if get_final_metrics else None

    with mlflow.start_run(run_name=title):
        mlflow.log_params(vars(args))
        mlflow.log_param("seed", random_state)

        fold_metrics_list     = []
        val_mats_all_folds    = []
        val_indices_all_folds = []

        for fold, (train_idx, val_idx) in enumerate(kf.split(lr)):
            print(f"\n{'='*60}\nFOLD {fold+1}/3\n{'='*60}")
            t0 = time.time()
            val_mats = train_fold_stpgsr(
                X_train=lr[train_idx], Y_train=hr[train_idx],
                X_val=lr[val_idx],     Y_val=hr[val_idx],
                args=args, fold_id=fold, seed=random_state,
            )
            elapsed = time.time() - t0
            print(f"Fold {fold+1} time: {elapsed:.1f}s")
            mlflow.log_metric(f"fold_{fold}_train_time_s", elapsed)
            val_mats_all_folds.append(val_mats)
            val_indices_all_folds.append(val_idx)

        for fold, (val_mats, val_idx) in enumerate(
            zip(val_mats_all_folds, val_indices_all_folds)
        ):
            fold_gt_cache = (
                [all_gt_centralities[i] for i in val_idx] if get_final_metrics else None
            )
            print(f"\nMetrics for fold {fold+1}...")
            fold_metrics = get_metrics(val_mats, fold_gt_cache, get_final_metrics)
            fold_metrics_list.append(fold_metrics)
            for k, v in fold_metrics.items():
                mlflow.log_metric(f"fold{fold}_{k}", v)
            print(f"  {fold_metrics}")
            _save_fold_csv(val_mats, fold_num=fold+1)

        print(f"\n{'='*60}\nCV SUMMARY\n{'='*60}")
        for key in fold_metrics_list[0]:
            vals = np.array([m[key] for m in fold_metrics_list])
            mlflow.log_metric(f"mean_{key}", np.mean(vals))
            mlflow.log_metric(f"std_{key}",  np.std(vals))
            print(f"  {key:20s}: {np.mean(vals):.5f} ± {np.std(vals):.5f}")


def _save_fold_csv(val_mats: list, fold_num: int) -> None:
    pred_vecs = []
    for (pred_t, _) in val_mats:
        pred_np = pred_t.detach().cpu().numpy()
        for b in range(pred_np.shape[0]):
            pred_vecs.append(MatrixVectorizer.vectorize(pred_np[b]))
    melted = np.array(pred_vecs).flatten()
    pd.DataFrame({"ID": np.arange(1, len(melted)+1), "Predicted": melted}).to_csv(
        f"predictions_fold_{fold_num}.csv", index=False
    )
    print(f"Saved predictions_fold_{fold_num}.csv")


# ---------------------------------------------------------------------------
# Full training + Kaggle submission
# ---------------------------------------------------------------------------

def train_full_and_predict(
    lr_train: np.ndarray, hr_train: np.ndarray,
    lr_test:  np.ndarray, seed: int = 42,
) -> np.ndarray:
    set_seed(seed)
    args  = make_stpgsr_args()
    model = build_model(args)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.scheduler_eta_min
    )
    loss_fn = nn.L1Loss()
    n_train = len(lr_train)

    print(f"\nFull training ({n_train} samples, {args.epochs} epochs)...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        indices = np.random.permutation(n_train)
        optimizer.zero_grad()
        acc_count = 0
        for step, idx in enumerate(indices):
            lr_t = torch.from_numpy(lr_train[idx]).float().to(DEVICE)
            hr_t = torch.from_numpy(hr_train[idx]).float().to(DEVICE)
            pred = model(lr_t)
            loss = loss_fn(pred, hr_t) / args.batch_accumulation
            loss.backward()
            epoch_loss += loss.item() * args.batch_accumulation
            acc_count += 1
            if acc_count == args.batch_accumulation or step == n_train - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step(); optimizer.zero_grad(); acc_count = 0
        scheduler.step()
        if (epoch+1) % 10 == 0 or epoch == args.epochs - 1:
            print(f"  Ep {epoch+1:3d}/{args.epochs}  loss={epoch_loss/n_train:.5f}"
                  f"  lr={scheduler.get_last_lr()[0]:.2e}")

    model.eval()
    n_test = len(lr_test)
    hr_predictions = np.zeros((n_test, 268, 268), dtype=np.float32)
    print(f"\nPredicting {n_test} test samples...")
    with torch.no_grad():
        for i in range(n_test):
            lr_t = torch.from_numpy(lr_test[i]).float().to(DEVICE)
            hr_predictions[i] = model(lr_t).clamp(0.0, 1.0).cpu().numpy()
    return hr_predictions


def generate_submission(hr_predictions: np.ndarray, output_path: str = "./submission.csv") -> None:
    n       = hr_predictions.shape[0]
    vec_len = 268 * 267 // 2
    pred_vecs = np.zeros((n, vec_len), dtype=np.float64)
    for i in range(n):
        pred_vecs[i] = MatrixVectorizer.vectorize(hr_predictions[i])
    melted = pred_vecs.flatten()
    pd.DataFrame({"ID": np.arange(1, len(melted)+1), "Predicted": melted}).to_csv(
        output_path, index=False
    )
    print(f"Submission saved → {output_path}  ({len(melted):,} rows)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    SEED = 42
    set_seed(SEED)

    lr_train, hr_train = load_data()

    run_3_fold_cross_validation(lr_train, hr_train, random_state=SEED, get_final_metrics=False)

    print("\n" + "="*60 + "\nGENERATING KAGGLE SUBMISSION\n" + "="*60)
    lr_test = load_test_data()
    set_seed(SEED)
    hr_preds = train_full_and_predict(lr_train, hr_train, lr_test, seed=SEED)
    generate_submission(hr_preds, "./submission.csv")