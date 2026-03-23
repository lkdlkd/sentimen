import argparse
import csv
import json
from pathlib import Path

import sentiment_svm as svm_engine


VALID_LABELS = ("negative", "neutral", "positive")


def _resolve_input_csv(base_dir: Path, input_path: str | None) -> Path:
    if input_path:
        candidate = Path(input_path)
        if not candidate.is_absolute():
            candidate = base_dir / candidate
        if not candidate.exists():
            raise FileNotFoundError(f"Input CSV not found: {candidate}")
        return candidate

    candidates = [
        base_dir / "label_dataset_final_tvu_v3.csv",
        base_dir / "labeled_dataset_final_tvu_v3.csv",
    ]
    for c in candidates:
        if c.exists():
            return c

    raise FileNotFoundError(
        "Cannot find dataset file. Expected one of: "
        "label_dataset_final_tvu_v3.csv or labeled_dataset_final_tvu_v3.csv"
    )


def _safe_label(value: str) -> str:
    if not value:
        return ""
    return value.strip().lower()


def _prepare_model(use_phobert: bool) -> str:
    """Load model stack. Default to fast SVM-only mode for large batch evaluation."""
    if use_phobert:
        svm_engine.load_svm_model()
        return "PhoBERT + SVM"

    svm_engine._load_svm()
    svm_engine._phobert_available = False
    svm_engine._phobert = None
    svm_engine._tokenizer = None
    return "SVM-only"


def evaluate_dataset_labels(input_csv: Path, output_dir: Path, use_phobert: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)

    engine_mode = _prepare_model(use_phobert=use_phobert)

    all_rows = []
    predicted_groups = {k: [] for k in VALID_LABELS}
    mismatch_rows = []

    original_counts = {k: 0 for k in VALID_LABELS}
    predicted_counts = {k: 0 for k in VALID_LABELS}
    confusion = {k: {kk: 0 for kk in VALID_LABELS} for k in VALID_LABELS}

    total = 0
    compared = 0
    same_count = 0

    with input_csv.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            text = (row.get("text") or "").strip()
            original_label = _safe_label(row.get("label") or "")
            if not text:
                continue

            total += 1
            pred = svm_engine.predict_sentiment(text)
            predicted_label = pred.get("label", "neutral")
            confidence = float(pred.get("score", 0.0))
            scores = pred.get("scores", {})
            score_diff = float(scores.get("positive", 0.0)) - float(scores.get("negative", 0.0))

            predicted_counts[predicted_label] += 1
            if original_label in VALID_LABELS:
                original_counts[original_label] += 1
                confusion[original_label][predicted_label] += 1
                compared += 1

            is_different = original_label in VALID_LABELS and (original_label != predicted_label)
            if original_label in VALID_LABELS and not is_different:
                same_count += 1

            out_row = {
                "text": text,
                "original_label": original_label,
                "predicted_label": predicted_label,
                "confidence": round(confidence, 4),
                "score": round(score_diff, 4),
                "is_different": bool(is_different),
            }
            all_rows.append(out_row)
            predicted_groups[predicted_label].append(out_row)

            if is_different:
                mismatch_rows.append(out_row)

    diff_count = compared - same_count
    match_rate = round((same_count / compared) * 100, 2) if compared else 0.0

    summary = {
        "input_file": str(input_csv),
        "output_dir": str(output_dir),
        "total_text_rows": total,
        "total_compared": compared,
        "same_label": same_count,
        "different_label": diff_count,
        "match_rate_percent": match_rate,
        "engine_mode": engine_mode,
        "original_counts": original_counts,
        "predicted_counts": predicted_counts,
        "confusion_matrix": confusion,
        "output_files": {
            "all_predictions": str(output_dir / "all_predictions.csv"),
            "predicted_negative": str(output_dir / "predicted_negative.csv"),
            "predicted_neutral": str(output_dir / "predicted_neutral.csv"),
            "predicted_positive": str(output_dir / "predicted_positive.csv"),
            "label_differences": str(output_dir / "label_differences.csv"),
            "comparison_report_json": str(output_dir / "comparison_report.json"),
            "comparison_report_md": str(output_dir / "comparison_report.md"),
        },
    }

    fields = ["text", "original_label", "predicted_label", "confidence", "score", "is_different"]

    def _write_csv(path: Path, rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as wf:
            writer = csv.DictWriter(wf, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    _write_csv(output_dir / "all_predictions.csv", all_rows)
    _write_csv(output_dir / "predicted_negative.csv", predicted_groups["negative"])
    _write_csv(output_dir / "predicted_neutral.csv", predicted_groups["neutral"])
    _write_csv(output_dir / "predicted_positive.csv", predicted_groups["positive"])
    _write_csv(output_dir / "label_differences.csv", mismatch_rows)

    (output_dir / "comparison_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report_md = [
        "# Label Comparison Report",
        "",
        f"- Input file: `{input_csv}`",
        f"- Total text rows: **{total}**",
        f"- Compared rows: **{compared}**",
        f"- Same labels: **{same_count}**",
        f"- Different labels: **{diff_count}**",
        f"- Match rate: **{match_rate}%**",
        "",
        "## Original Label Counts",
    ]
    for lb in VALID_LABELS:
        report_md.append(f"- {lb}: {original_counts[lb]}")

    report_md.append("")
    report_md.append("## Predicted Label Counts")
    for lb in VALID_LABELS:
        report_md.append(f"- {lb}: {predicted_counts[lb]}")

    report_md.append("")
    report_md.append("## Confusion Matrix (Original -> Predicted)")
    report_md.append("")
    report_md.append("| Original \\ Predicted | negative | neutral | positive |")
    report_md.append("|---|---:|---:|---:|")
    for ori in VALID_LABELS:
        row = confusion[ori]
        report_md.append(f"| {ori} | {row['negative']} | {row['neutral']} | {row['positive']} |")

    (output_dir / "comparison_report.md").write_text("\n".join(report_md), encoding="utf-8")

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run sentiment model on labeled CSV and compare with original labels."
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV. If omitted, auto-detects label_dataset/labeled_dataset file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="docs",
        help="Output folder for reports and split files (default: docs).",
    )
    parser.add_argument(
        "--with-phobert",
        action="store_true",
        help="Use PhoBERT + SVM (slower). Default is fast SVM-only mode.",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    input_csv = _resolve_input_csv(base_dir, args.input)
    output_dir = Path(args.output)
    if not output_dir.is_absolute():
        output_dir = base_dir / output_dir

    summary = evaluate_dataset_labels(
        input_csv=input_csv,
        output_dir=output_dir,
        use_phobert=args.with_phobert,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
