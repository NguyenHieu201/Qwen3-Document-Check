import io
import pandas as pd


def parse_csv_string(csv_string: str) -> pd.DataFrame:
    """Parse a fenced CSV string (```csv ... ```) into a DataFrame."""
    lines = csv_string.strip().splitlines()
    # Drop opening fence line (```csv, ```, etc.)
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    # Drop closing fence line (``` or ```csv, etc.)
    if lines and lines[-1].startswith("```"):
        lines = lines[:-1]
    clean_text = "\n".join(lines).strip().replace("\ncsv```", "")
    return pd.read_csv(io.StringIO(clean_text))
    # return pd.read_csv(io.StringIO("\n".join(lines).strip()))
    # return "\n".join(lines).strip().replace("\ncsv```", "")


def _to_key_list(df: pd.DataFrame) -> list:
    """Return a list of (measure_id, criterion_value_numeric) tuples, normalised."""
    keys = []
    for _, row in df.iterrows():
        mid = str(row.get("measure_id", "")).strip()
        cvn = str(row.get("criterion_value_numeric", "")).strip()
        keys.append((mid, cvn))
    return keys


def compute_metrics(expected_output: pd.DataFrame, predicted_output: pd.DataFrame):
    """
    Precision = TP / total predictions
    Recall    = TP / total ground truths

    A prediction matches a ground truth when both
      - measure_id               are identical, and
      - criterion_value_numeric  are identical.

    Duplicate keys are handled as a multiset: each ground-truth row can
    only absorb one matching prediction.
    """
    gt_keys  = _to_key_list(expected_output)
    pred_keys = _to_key_list(predicted_output)

    # Use a mutable counter so each GT row is consumed at most once
    from collections import Counter
    gt_counter = Counter(gt_keys)

    tp = 0
    for key in pred_keys:
        if gt_counter.get(key, 0) > 0:
            tp += 1
            gt_counter[key] -= 1

    total_pred = len(pred_keys)
    total_gt   = len(gt_keys)

    precision = tp / total_pred if total_pred > 0 else 0.0
    recall    = tp / total_gt   if total_gt   > 0 else 0.0

    return precision, recall


if __name__ == "__main__":
    # output_test_csv_path = "/content/Qwen3-Document-Check/test_output.csv"
    output_test_csv_
    df = pd.read_csv(output_test_csv_path)

    result_metrics = {
        "precision": [],
        "recall": []
    }

    for idx, row in df.iterrows():
        print(f"-----{idx}-----")
        # print(parse_csv_string(row["expected_output"]))
        expected_df  = parse_csv_string(row["expected_output"])
        predicted_df = parse_csv_string(row["predicted_output"])
        precision, recall = compute_metrics(
            expected_df, predicted_df
        )
        
        # f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        # print(f"Precision : {precision:.4f}")
        # print(f"Recall    : {recall:.4f}")
        # print(f"F1        : {f1:.4f}")
        
        result_metrics["precision"].append(precision)
        result_metrics["recall"].append(recall)
    result_df = pd.DataFrame(result_metrics)
    print(result_df.precision.mean())
    print(result_df.recall.mean())
    result_df.to_csv("metric.csv", index=False)