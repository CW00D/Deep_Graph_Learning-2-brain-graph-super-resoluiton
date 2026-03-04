# THIS IS A TEMPLATE TRAINING SCRIPT

# Standard Python library imports
from typing import List, Tuple, Dict, Type

# Third party imports
import mlflow
import numpy as np
from sklearn.model_selection import KFold
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# Local imports
from src.utils.core_utils import get_device
from src.datasets import BrainDataset
from src.utils.metrics import get_metrics, precompute_gt_centralities


DEVICE, PIN_MEMORY = get_device()


def run_3_fold_cross_validation(
    model_cls: Type[torch.nn.Module],
    lr_data: np.ndarray,
    hr_data: np.ndarray,
    random_state: int = 42,
    get_final_metrics: bool = True,
    log_to_mlflow: bool = True
) -> None:
    """
    Perform 3-fold cross-validation training and evaluation.

    Params:
        model_cls: PyTorch model class (not instance)
        lr_data: Low-resolution inputs, shape (N, H_in, W_in)
        hr_data: High-resolution targets, shape (N, H_out, W_out)
        random_state: Seed for reproducibility and KFold splitting
        get_final_metrics: If True, compute centrality-based metrics using
            precomputed GT
        log_to_mlflow: Whether or not to trigger mlflow logging
    Returns:
        None
    """
    hyperparams = {
        "EPOCHS": 4,
        "BATCH_SIZE": 16,
        "L_RATE": 1e-3,
        "WEIGHT_DECAY": 0
    }

    learning_rate = hyperparams["L_RATE"]
    batch_size = hyperparams["BATCH_SIZE"]
    weight_decay = hyperparams["WEIGHT_DECAY"]

    if get_final_metrics:
        print("Precomputing GT centralities for all HR samples...")
        all_gt_centralities = precompute_gt_centralities(hr_data)
    else:
        all_gt_centralities = None

    # Set up mlflow
    if log_to_mlflow:
        mlflow.set_experiment("DGBL-coursework")
        name = model_cls.__name__     
        title = f"{name}_bs-{batch_size}_Lr-{learning_rate}_Wd-{weight_decay}"
        mlflow.start_run(run_name=title)
        mlflow.log_params({
            "batch_size": batch_size,
            "epochs": hyperparams["EPOCHS"],
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "seed": random_state
        })

    kf = KFold(n_splits=3, shuffle=True, random_state=random_state)
    fold_metrics_list = []
    output_mats_all_folds = []
    val_indices_all_folds = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(lr_data)):
        print(f"\n===== Fold {fold} =====")
        # split the data
        X_train, X_val = lr_data[train_idx], lr_data[val_idx]
        Y_train, Y_val = hr_data[train_idx], hr_data[val_idx]

        # initialize model per fold
        model = model_cls().to(DEVICE)

        train_dataset = BrainDataset(X_train, Y_train)
        val_dataset = BrainDataset(X_val, Y_val)

        # train model and collect metrics
        output_mats_arr = train_fold(
            model,
            train_dataset,
            val_dataset,
            hyperparams,
            fold,
            seed=random_state
        )

        output_mats_all_folds.append(output_mats_arr)
        val_indices_all_folds.append(val_idx)
    
    for fold, (output_mats_arr, val_idx) in enumerate(
        zip(output_mats_all_folds, val_indices_all_folds)
    ):
        if get_final_metrics:
            fold_gt_cache = [all_gt_centralities[i] for i in val_idx]
        else:
            fold_gt_cache = None

        print(f"Calculating metrics for fold-{fold}")
        fold_metrics = get_metrics(
            output_mats_arr,
            gt_centralities_cache=fold_gt_cache,
            final_metrics=get_final_metrics
        )
        fold_metrics_list.append(fold_metrics)

        if log_to_mlflow:
            # Log per-fold metrics
            for metric_name, value in fold_metrics.items():
                mlflow.log_metric(f"fold{fold}_{metric_name}", value)

    # Aggregate mean ± std metrics across folds
    if log_to_mlflow:
        for key in fold_metrics_list[0].keys():
            values = np.array([m[key] for m in fold_metrics_list])
            mean_val, std_val = np.mean(values), np.std(values)
            mlflow.log_metric(f"mean_{key}", mean_val)
            mlflow.log_metric(f"std_{key}", std_val)
            print(f"CV {key}: {mean_val:.5f} ± {std_val:.5f}")
        mlflow.end_run()


def train_fold(
    model: torch.nn.Module,
    train_dataset: Dataset,
    val_dataset: Dataset,
    hyperparams: Dict[str, float],
    fold_id: int,
    seed: int = 42,
    log_to_mlflow : bool = True
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """
    Train a model for one cross-validation fold.

    Params:
        model: PyTorch model to train
        train_dataset: Training dataset
        val_dataset: Validation dataset
        hyperparams: Dictionary containing:
            - EPOCHS
            - BATCH_SIZE
            - L_RATE
            - WEIGHT_DECAY
        fold_id: Current fold index
        seed: Random seed for DataLoader generator
        log_to_mlflow: Whether or not to trigger mlflow logging
    Returns:
        val_mats_arr: List of (prediction_batch, ground_truth_batch)
            from the final validation epoch
    """
    g = torch.Generator()
    g.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=hyperparams["BATCH_SIZE"],
        shuffle=True,
        generator=g,
        pin_memory=PIN_MEMORY
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=hyperparams["BATCH_SIZE"],
        shuffle=False,
        pin_memory=PIN_MEMORY
    )

    optimizer = torch.optim.AdamW(
        params=model.parameters(),
        lr=hyperparams["L_RATE"],
        weight_decay=hyperparams["WEIGHT_DECAY"] # This was originally excluded
    )
    loss_fn = torch.nn.L1Loss()

    for epoch in range(hyperparams["EPOCHS"]):
        # train
        model.train()
        train_loss_running = 0.0
        train_mats_arr = []
        for x_train, y_train in tqdm(
            train_loader, desc=f"Train epoch {epoch + 1}"
        ):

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
        if log_to_mlflow:
            for metric_name, value in train_metrics.items():
                mlflow.log_metric(
                    f"fold_{fold_id}_train_{metric_name}",
                    value,
                    step=epoch + 1
                )

        # validation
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
        if log_to_mlflow:
            for metric_name, value in val_metrics.items():
                mlflow.log_metric(
                    f"fold_{fold_id}_val_{metric_name}",
                    value,
                    step=epoch + 1
                )

        print(
            f"Epoch {epoch + 1}: train_L1={avg_train:.5f} val_L1={avg_val:.5f}"
        )
        print(f"Train metrics: {train_metrics}")
        print(f"Validation metrics: {val_metrics}")
        if log_to_mlflow:
            mlflow.log_metric(
                f"fold_{fold_id}_train_loss",
                avg_train,
                step=epoch + 1
            )
            mlflow.log_metric(
                f"fold_{fold_id}_val_loss",
                avg_val,
                step=epoch + 1
            )

    return val_mats_arr
