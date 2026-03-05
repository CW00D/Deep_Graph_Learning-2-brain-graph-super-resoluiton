import numpy as np
import os
import scipy.io
import torch

# Local imports
from src.datasets import BrainDataset
from src.models.agsrnet.config import AGSRArgs
from src.utils.core_utils import get_device

DEVICE, PIN_MEMORY = get_device()

path = 'drive/My Drive/BRAIN_DATASET'
roi_str = 'ROI_FC.mat'


def pad_HR_adj(label, split):

    label = np.pad(label, ((split, split), (split, split)), mode="constant")
    np.fill_diagonal(label, 1)
    return label


def normalize_adj_torch(mx):
    rowsum = mx.sum(1)
    r_inv_sqrt = torch.pow(rowsum, -0.5).flatten()
    r_inv_sqrt[torch.isinf(r_inv_sqrt)] = 0.
    r_mat_inv_sqrt = torch.diag(r_inv_sqrt)
    mx = torch.matmul(mx, r_mat_inv_sqrt)
    mx = torch.transpose(mx, 0, 1)
    mx = torch.matmul(mx, r_mat_inv_sqrt)
    return mx


def unpad(data, split):

    idx_0 = data.shape[0] - split
    idx_1 = data.shape[1] - split
    train = data[split:idx_0, split:idx_1]
    return train


def extract_data(subject, session_str, parcellation_str, subjects_roi):
    folder_path = os.path.join(
        path, str(subject), session_str, parcellation_str)
    roi_data = scipy.io.loadmat(os.path.join(folder_path, roi_str))
    roi = roi_data['r']

    # Replacing NaN values
    col_mean = np.nanmean(roi, axis=0)
    inds = np.where(np.isnan(roi))
    roi[inds] = 1

    # Taking the absolute values of the matrix
    roi = np.absolute(roi, dtype=np.float32)

    if parcellation_str == 'shen_268':
        roi = np.reshape(roi, (1, 268, 268))
    else:
        roi = np.reshape(roi, (1, 160, 160))

    if subject == 25629:
        subjects_roi = roi
    else:
        subjects_roi = np.concatenate((subjects_roi, roi), axis=0)

    return subjects_roi


def load_data(start_value, end_value):

    subjects_label = np.zeros((1, 268, 268))
    subjects_adj = np.zeros((1, 160, 160))

    for subject in range(start_value, end_value):
        subject_path = os.path.join(path, str(subject))

        if 'session_1' in os.listdir(subject_path):

            subjects_label = extract_data(
                subject, 'session_1', 'shen_268', subjects_label)
            subjects_adj = extract_data(
                subject, 'session_1', 'Dosenbach_160', subjects_adj)

    return subjects_adj, subjects_label


def data():
    subjects_adj, subjects_labels = load_data(25629, 25830)
    test_adj_1, test_labels_1 = load_data(25831, 25863)
    test_adj_2, test_labels_2 = load_data(30701, 30757)
    test_adj = np.concatenate((test_adj_1, test_adj_2), axis=0)
    test_labels = np.concatenate((test_labels_1, test_labels_2), axis=0)
    return subjects_adj, subjects_labels, test_adj, test_labels


def prepare_tensors(
        lr_np: np.ndarray | torch.Tensor,
        hr_np: np.ndarray | torch.Tensor,
        args: AGSRArgs
    ) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Convert numpy LR and HR arrays to PyTorch tensors on the correct device
        (if not already) and pad the HR tensor

    Params:
        lr_np: Low-resolution input array of shape (LR_dim, LR_dim)
        hr_np: High-resolution target array of shape (center_dim, center_dim)
        args: AGSRArgs containing padding and device info
    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            lr_t: LR tensor, shape (LR_dim, LR_dim), float32, on DEVICE
            padded_hr: Padded HR tensor, shape (HR_dim, HR_dim), float32,
                on DEVICE
    """
    if isinstance(lr_np, np.ndarray):
        lr_t = torch.tensor(lr_np, dtype=torch.float32, device=DEVICE)
    else:
        lr_t = lr_np

    if isinstance(hr_np, torch.Tensor):
        hr_np = hr_np.cpu().numpy()

    padded_hr = torch.tensor(
        pad_HR_adj(hr_np, args.padding),
        dtype=torch.float32,
        device=DEVICE
    )

    return lr_t, padded_hr


def prepare_agsr_inputs(
    dataset: BrainDataset,
    args: AGSRArgs
) -> BrainDataset:
    """
    Prepare a BrainDataset for AGSRNet inference

    Params:
        dataset: Dataset containing LR-HR adjacency matrix pairs
        args: Model configuration containing lr_dim, hr_dim, and padding

    Returns:
        BrainDataset: Dataset with tensors prepared for AGSRNet inference
    """
    prepared_data = []

    for lr_np, hr_np in dataset:
        lr_t, padded_hr = prepare_tensors(lr_np, hr_np, args)

        prepared_data.append((lr_t.squeeze(0), padded_hr.squeeze(0)))

    inputs, targets = zip(*prepared_data)    

    return BrainDataset(torch.stack(inputs), torch.stack(targets))
