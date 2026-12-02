"""实践六入口：训练一层编码器，或载入最佳模型预测同一窗口。"""

import argparse

import numpy as np
import torch

from data import load_experiment_data, train_loader
from evaluation import compare_validation
from models import OilEncoder
from reporting import RESULTS, write_json
from training import train_encoder
from week07.evaluation import full_mse


CHECKPOINT = RESULTS / "encoder_best.pt"


@torch.no_grad()
def inspect_window(model, inputs, mean, std):
    model.eval()
    prediction, tensors = model(inputs, return_details=True)
    shapes = {name: list(tensor.shape) for name, tensor in tensors.items()}
    shapes.update(input=list(inputs.shape), prediction=list(prediction.shape))
    for name in ("X", "M", "H", "F", "E"):
        assert shapes[name] == [1, 24, 16], f"{name}: {shapes[name]}"
    assert shapes["last"] == [1, 16] and shapes["prediction"] == [1, 1]
    scaled = prediction.item()
    return {"shapes": shapes, "prediction_scaled": scaled, "prediction_raw": scaled * std + mean}


def load_best(mean, std):
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    np.testing.assert_allclose([mean, std], [checkpoint["train_mean"], checkpoint["train_std"]], rtol=0, atol=1e-10)
    model = OilEncoder()
    model.load_state_dict(checkpoint["model_state"])
    return model.eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predict", action="store_true", help="只载入已有最佳模型，预测示例窗口")
    args = parser.parse_args()
    torch.set_num_threads(2)
    groups, mean, std, window = load_experiment_data()
    train, val = groups["train"], groups["validation"]
    row = window["row"]
    sample = val["x_tensor"][row:row + 1]

    if args.predict:
        model, checkpoint = load_best(mean, std)
        print("Best epoch:", checkpoint["best_epoch"], "target:", window["target_time"], "actual:", window["actual_ot"])
        print(inspect_window(model, sample, mean, std))
        return

    torch.manual_seed(42)
    model = OilEncoder()  # 两个头分别初始化，不复制对照实验的权重。
    initial = inspect_window(model, sample, mean, std)
    print("Before training, window shapes:", initial, flush=True)
    history, epoch, mse, gradients = train_encoder(model, train_loader(train, seed=42, batch_size=128), train, val)
    RESULTS.mkdir(exist_ok=True)
    torch.save({"model_state": model.state_dict(), "best_epoch": epoch, "val_mse": mse,
                "train_mean": mean, "train_std": std, "window_size": 24}, CHECKPOINT)
    restored, checkpoint = load_best(mean, std)
    np.testing.assert_allclose(full_mse(restored, val), checkpoint["val_mse"], rtol=0, atol=1e-7)
    final = inspect_window(restored, sample, mean, std)
    metrics = compare_validation(restored, val, mean, std, epoch)
    write_json("encoder_history.json", history)
    write_json("encoder_results.json", {"window": window, "train_n_samples": len(train["y"]),
               "validation_n_samples": len(val["y"]), "train_mean": mean, "train_std": std,
               "best_epoch": epoch, "best_validation_mse": mse, "first_batch_gradient_norms": gradients,
               "before_training": initial, "restored_model": final, "validation_metrics": metrics})
    print(f"Restored epoch {epoch}, standardized validation MSE={mse:.9f}")
    print("Restored model window:", final)
    for item in metrics:
        print(f"{item['model']}: n={item['n_samples']}, MAE={item['mae']:.6f}, RMSE={item['rmse']:.6f}")


if __name__ == "__main__":
    main()
