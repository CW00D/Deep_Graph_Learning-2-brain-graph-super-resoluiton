import numpy as np
import torch
from torch.utils.data import DataLoader

from src.datasets import BrainDataset
from src.models.dummy_model import DummyModel
from src.training.train import train_fold, run_3_fold_cross_validation, DEVICE
from src.utils.core_utils import get_device
from src.utils.metrics import get_metrics

DEVICE, PIN_MEMORY = get_device()

# ------------------------
# Helpers
# ------------------------

def make_dummy_data(n_samples=6, lr_dim=160, hr_dim=268):
    """Generate small dummy LR/HR datasets for testing."""
    lr = torch.rand((n_samples, lr_dim, lr_dim))
    hr = torch.rand((n_samples, hr_dim, hr_dim))
    return lr, hr

# ------------------------
# train_fold tests
# ------------------------

def test_train_fold_runs_and_returns_correct_type():
    lr, hr = make_dummy_data(n_samples=4, lr_dim=16, hr_dim=16)
    dataset = BrainDataset(lr, hr)
    model = DummyModel(target_size=16).to(DEVICE)
    hyperparams = {
        "EPOCHS": 1,
        "BATCH_SIZE": 2,
        "L_RATE": 1e-3,
        "WEIGHT_DECAY": 0
    }

    val_mats = train_fold(
        model,
        train_dataset=dataset,
        val_dataset=dataset,
        hyperparams=hyperparams,
        fold_id=0,
        seed=42,
        log_to_mlflow=False
    )

    # Validate return type
    assert isinstance(val_mats, list)
    assert all(isinstance(tup, tuple) and len(tup) == 2 for tup in val_mats)
    # Validate shapes
    for pred, gt in val_mats:
        assert pred.shape == gt.shape

# ------------------------
# run_3_fold_cross_validation tests
# ------------------------

def test_run_3_fold_cross_validation_runs(monkeypatch):
    """Smoke test: ensure the 3-fold CV loop executes without error."""
    lr, hr = make_dummy_data(n_samples=6, lr_dim=16, hr_dim=16)
    
    # Monkeypatch train_fold to avoid real training
    from src.training import train as train_module
    def fake_train_fold(
            model,
            train_dataset,
            val_dataset,
            hyperparams,
            fold_id,
            seed=42
        ):
        val_loader = DataLoader(
            val_dataset,
            batch_size=hyperparams["BATCH_SIZE"],
            pin_memory=PIN_MEMORY
        )
        return [(x, y) for x, y in val_loader]  # just return input/output
    
    monkeypatch.setattr(train_module, "train_fold", fake_train_fold)

    # Run CV with DummyModel
    run_3_fold_cross_validation(
        DummyModel,
        lr,
        hr,
        random_state=42,
        get_final_metrics=False,
        log_to_mlflow=False
    )

    # If it reaches here, the test passes
    assert True

# ------------------------
# Integration test with final_metrics
# ------------------------

def test_train_fold_with_final_metrics_centralities():
    """
    Check that train_fold can run with precomputed centralities (no crash)
    """
    lr, hr = make_dummy_data(n_samples=4, lr_dim=16, hr_dim=16)
    dataset = BrainDataset(lr, hr)
    model = DummyModel(target_size=16).to(DEVICE)
    hyperparams = {
        "EPOCHS": 1,
        "BATCH_SIZE": 2,
        "L_RATE": 1e-3,
        "WEIGHT_DECAY": 0
    }

    # Precompute dummy centralities
    dummy_centralities = [
        {"bc": [0]*16, "ec": [0]*16, "pc": [0]*16} for _ in range(len(hr))
    ]

    val_mats = train_fold(
        model,
        train_dataset=dataset,
        val_dataset=dataset,
        hyperparams=hyperparams,
        fold_id=0,
        seed=42,
        log_to_mlflow=False
    )

    # Compute metrics with centralities
    metrics_res = get_metrics(
        val_mats,
        gt_centralities_cache=dummy_centralities,
        final_metrics=True
    )
    assert isinstance(metrics_res, dict)
    for k, v in metrics_res.items():
        assert isinstance(v, (float, np.floating))
