"""在同一批目标上比较本周编码器和已有基线。"""

import json

import numpy as np
import pandas as pd
import torch

from data import ROOT, WEEK08_CHECKS
from week07.evaluation import predict_raw, regression_metrics
from week08.attention_model import SingleHeadAttention


def compare_validation(encoder, validation, mean, std, best_epoch):
    y_true = validation["y"]
    indices = validation["target_index"]
    week07 = ROOT / "week07" / "results"
    metadata = json.loads((week07 / "lstm_best_metadata.json").read_text(encoding="utf-8"))
    np.testing.assert_allclose([mean, std], [metadata["ot_train_mean"], metadata["ot_train_std_ddof0"]],
                               rtol=0, atol=1e-10)
    predictions = pd.read_csv(week07 / "predictions.csv")

    def matched_predictions(name):
        rows = predictions[(predictions["model"] == name) & (predictions["split"] == "validation")]
        rows = rows.sort_values("target_index")
        np.testing.assert_array_equal(indices, rows["target_index"].to_numpy())
        np.testing.assert_array_equal(validation["target_time"].to_numpy(), pd.to_datetime(rows["target_time"]).to_numpy())
        np.testing.assert_allclose(y_true, rows["y_true"].to_numpy(), rtol=0, atol=1e-10)
        return rows["y_pred"].to_numpy()

    previous_ref = json.loads(WEEK08_CHECKS.read_text(encoding="utf-8"))
    single = SingleHeadAttention()
    single.load_state_dict(torch.load(WEEK08_CHECKS.with_name("attention_best.pt"),
                                     map_location="cpu", weights_only=True))
    recent = matched_predictions("last_value")
    np.testing.assert_allclose(recent, validation["X"][:, -1], rtol=0, atol=1e-10)
    lstm = matched_predictions(metadata["model"])
    single_predictions = predict_raw(single, validation, mean, std)
    old_scores = next(row for row in previous_ref["metrics"] if row["model"] == "single_head_attention")
    current_scores = regression_metrics(y_true, single_predictions)
    np.testing.assert_allclose([current_scores["mae"], current_scores["rmse"]],
                               [old_scores["mae"], old_scores["rmse"]], rtol=0, atol=1e-5)

    specs = (
        ("last_value", recent, "week07/results/predictions.csv"),
        ("week07_lstm", lstm, f"week07/results/predictions.csv, epoch {metadata['best_epoch']}"),
        ("week08_single_head", single_predictions, f"week08/results/attention_best.pt, epoch {previous_ref['best_epoch']}"),
        ("week10_encoder", predict_raw(encoder, validation, mean, std), f"week10/results/encoder_best.pt, epoch {best_epoch}"),
    )
    return [{"model": name, "n_samples": len(y_true), **regression_metrics(y_true, prediction), "source": source}
            for name, prediction, source in specs]
