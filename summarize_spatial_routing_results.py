import argparse
import csv
from pathlib import Path
from typing import Dict, List


METRIC_COLUMNS = [
    "target_response_ratio",
    "leakage_ratio",
    "upper_face_ratio",
    "lower_face_ratio",
    "brow_ratio",
    "eye_ratio",
    "nose_ratio",
    "mouth_ratio",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize spatial-routing visualization metrics.")
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--output_md", type=str, default=None)
    return parser.parse_args()


def read_metric_rows(input_dir: Path) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for metrics_path in sorted(input_dir.rglob("localization_metrics.csv")):
        case_name = metrics_path.parent.name
        with metrics_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                row = dict(row)
                row["case"] = case_name
                rows.append(row)
    return rows


def to_float(row: Dict[str, str], key: str) -> float:
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return 0.0


def write_combined_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    if not rows:
        return
    ordered_fields = ["case", "model", "use_spatial_gate", "active_regions"] + METRIC_COLUMNS
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ordered_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: List[Dict[str, str]]) -> None:
    grouped: Dict[str, Dict[str, Dict[str, str]]] = {}
    for row in rows:
        grouped.setdefault(row["case"], {})[row["model"]] = row

    lines = [
        "# Spatial Routing Summary",
        "",
        "| Case | Active Regions | Baseline Target Higher | Stage1 Target Higher | Target Gain Higher | Baseline Leakage Lower | Stage1 Leakage Lower | Leakage Drop Higher |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case_name in sorted(grouped):
        baseline = grouped[case_name].get("baseline")
        stage1 = grouped[case_name].get("stage1")
        if not baseline or not stage1:
            continue
        baseline_target = to_float(baseline, "target_response_ratio")
        stage1_target = to_float(stage1, "target_response_ratio")
        baseline_leakage = to_float(baseline, "leakage_ratio")
        stage1_leakage = to_float(stage1, "leakage_ratio")
        lines.append(
            "| {case} | {regions} | {bt:.4f} | {st:.4f} | {gain:.4f} | {bl:.4f} | {sl:.4f} | {drop:.4f} |".format(
                case=case_name,
                regions=stage1.get("active_regions", ""),
                bt=baseline_target,
                st=stage1_target,
                gain=stage1_target - baseline_target,
                bl=baseline_leakage,
                sl=stage1_leakage,
                drop=baseline_leakage - stage1_leakage,
            )
        )

    lines.extend(
        [
            "",
            "Positive target gain means Stage1 concentrates more AU response in the anatomically expected region.",
            "Positive leakage drop means Stage1 reduces response in the anatomically unrelated region.",
            "",
            "## Full Metrics",
            "",
            "| Case | Model | Target Higher | Leakage Lower | Upper Face | Lower Face | Brow | Eye | Nose | Mouth |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        lines.append(
            "| {case} | {model} | {target:.4f} | {leakage:.4f} | {upper:.4f} | {lower:.4f} | {brow:.4f} | {eye:.4f} | {nose:.4f} | {mouth:.4f} |".format(
                case=row["case"],
                model=row["model"],
                target=to_float(row, "target_response_ratio"),
                leakage=to_float(row, "leakage_ratio"),
                upper=to_float(row, "upper_face_ratio"),
                lower=to_float(row, "lower_face_ratio"),
                brow=to_float(row, "brow_ratio"),
                eye=to_float(row, "eye_ratio"),
                nose=to_float(row, "nose_ratio"),
                mouth=to_float(row, "mouth_ratio"),
            )
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir).expanduser().resolve()
    rows = read_metric_rows(input_dir)
    if not rows:
        raise FileNotFoundError(f"No localization_metrics.csv files found under: {input_dir}")

    output_csv = Path(args.output_csv).expanduser().resolve() if args.output_csv else input_dir / "spatial_routing_summary.csv"
    output_md = Path(args.output_md).expanduser().resolve() if args.output_md else input_dir / "spatial_routing_summary.md"
    write_combined_csv(output_csv, rows)
    write_markdown(output_md, rows)
    print(f"Wrote: {output_csv}")
    print(f"Wrote: {output_md}")


if __name__ == "__main__":
    main()
