"""实践四和五：在同一个窗口上比较注意力头、检查因果遮罩。"""

import torch

from data import ROOT, load_experiment_data
from models import AttentionHead, TwoHeadAttention
from reporting import plot_head_weights, write_json
from week08.attention_model import SingleHeadAttention


def last_row_differences(details):
    return {
        "max_weight_difference": (details["A1"][0, 23] - details["A2"][0, 23]).abs().max().item(),
        "max_readout_difference": (details["Z1"][0, 23] - details["Z2"][0, 23]).abs().max().item(),
    }


def compare_heads(mapped, attention):
    attention.head2.load_state_dict(attention.head1.state_dict())
    _, same = attention(mapped, return_details=True)
    identical = last_row_differences(same)
    assert all(value == 0 for value in identical.values())

    # 只替换第二头，第一头、输出投影和输入保持不变。
    attention.head2 = AttentionHead().eval()
    output, independent = attention(mapped, return_details=True)
    torch.testing.assert_close(independent["A1"], same["A1"], rtol=0, atol=0)
    torch.testing.assert_close(independent["Z1"], same["Z1"], rtol=0, atol=0)
    shapes = {name: list(independent[name].shape) for name in ("A1", "A2", "Z1", "Z2", "concat")}
    shapes.update(input=list(mapped.shape), projected_output=list(output.shape))
    assert shapes == {"input": [1, 24, 16], "A1": [1, 24, 24], "A2": [1, 24, 24],
                      "Z1": [1, 24, 8], "Z2": [1, 24, 8], "concat": [1, 24, 16],
                      "projected_output": [1, 24, 16]}
    return {"copied": identical, "independent": last_row_differences(independent), "shapes": shapes}, same, independent


def compare_masks(embedding, attention, original):
    modified = original.clone()
    modified[0, 17, 0] += 1
    mapped_a, mapped_b = embedding(original), embedding(modified)
    report = {}
    for enabled in (False, True):
        output_a, details = attention(mapped_a, use_causal_mask=enabled, return_details=True)
        output_b = attention(mapped_b, use_causal_mask=enabled)
        row = details["A1"][0, 5]
        report["on" if enabled else "off"] = {
            "hour18_weight": row[17].item(),
            "max_future_weight": row[6:].max().item(),
            "row_sum": row.sum().item(),
            "hour6_output_max_difference": (output_a[0, 5] - output_b[0, 5]).abs().max().item(),
        }
        for name in ("A1", "A2"):
            torch.testing.assert_close(details[name].sum(dim=-1), torch.ones_like(details[name][..., 0]))
            if enabled:
                assert torch.count_nonzero(details[name].triu(1)) == 0
        if enabled:
            torch.testing.assert_close(output_a[0, 5], output_b[0, 5], rtol=0, atol=1e-7)
    return report


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    groups, _, std, window = load_experiment_data()
    row = window["row"]
    original = groups["validation"]["x_tensor"][row:row + 1]
    trained = SingleHeadAttention().eval()
    checkpoint = ROOT / "week08" / "results" / "attention_best.pt"
    trained.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    attention = TwoHeadAttention().eval()
    head_report, same, independent = compare_heads(trained.embedding(original), attention)
    mask_report = compare_masks(trained.embedding, attention, original)

    write_json("attention_checks.json", {"window": window, "seed": 42, "heads": head_report,
               "mask": {"query_hour": 6, "modified_hour": 18,
                        "standardized_ot_increase": 1.0, "raw_ot_increase": std, **mask_report}})
    plot_head_weights({"Copied parameters": same, "Independent initialization": independent}, window["target_time"])
    print("Target:", window["target_time"])
    print("Heads:", head_report)
    print("Mask:", mask_report)


if __name__ == "__main__":
    main()
