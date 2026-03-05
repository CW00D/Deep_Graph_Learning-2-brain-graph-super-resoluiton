# Utilities for submitting model results

import numpy as np
import pandas as pd
from pathlib import Path

# Local imports
from src.matrix_vectorizer import MatrixVectorizer


def generate_submission(hr_predictions, output_path="./submission.csv"):
    """
    hr_predictions: numpy array of shape (n_samples, 268, 268)
    Vectorizes each matrix, flattens all, and writes submission CSV.

    Params:
        hr_predictions: numpy array of shape (n_samples, n_roi, n_roi)
        output_path: path to save the CSV
    Returns:
        None
    """
    hr_predictions = np.asarray(hr_predictions) # Make sure it is an array
    n_samples, n_roi, n_roi2 = hr_predictions.shape
    if n_roi != n_roi2:
        raise ValueError("Matrices must be square")
    vec_len = n_roi * (n_roi - 1) // 2  # 35778

    pred_vecs = np.stack(
        [MatrixVectorizer.vectorize(mat) for mat in hr_predictions]
    )

    # Flatten to 1D
    flattened = pred_vecs.ravel()
    expected_len = n_samples * vec_len
    if len(flattened) != expected_len:
        raise ValueError(f"Flattened array length {len(flattened)} != expected {expected_len}")
    print(f"Submission array length: {len(flattened)}")

    # Create submission DataFrame
    submission_df = pd.DataFrame({
        "ID": np.arange(1, len(flattened) + 1),
        "Predicted": flattened,
    })

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)  # ensure dir exists
    submission_df.to_csv(output_file, index=False)
    print(f"Submission saved to {output_file.resolve()}")
