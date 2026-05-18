import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize ArcFace cosine results across multiple evaluation runs.")
    parser.add_argument("--baseline_dir", type=str, required=True)
    parser.add_argument("--stage1_dir", type=str, required=True)
    parser.add_argument("--stage2_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    return parser.parse_args()


def load_summary(path: Path) -> Dict:
    summary_path = path / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")
    return json.loads(summary_path.read_text(encoding="utf-8"))


def format_delta(current: float, baseline: float) -> str:
    delta = current - baseline
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.4f}"


def build_rows(summaries: Dict[str, Dict]) -> List[Dict[str, str]]:
    baseline = summaries["baseline"]
    rows: List[Dict[str, str]] = []
    for mode in ["individual", "combination"]:
        baseline_value = baseline[mode]["arcface_cosine_mean"]
        for exp_name in ["baseline", "stage1", "stage2"]:
            current_value = summaries[exp_name][mode]["arcface_cosine_mean"]
            rows.append(
                {
                    "mode": mode,
                    "experiment": exp_name,
                    "arcface_cosine_mean": f"{current_value:.6f}",
                    "delta_vs_baseline": format_delta(current_value, baseline_value),
                }
            )
    return rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["mode", "experiment", "arcface_cosine_mean", "delta_vs_baseline"],
        )
        writer.writeheader()
        writer.writerows(rows)


def write_markdown(path: Path, rows: List[Dict[str, str]], summaries: Dict[str, Dict]) -> None:
    lines = [
        "# ArcFace Cosine Comparison",
        "",
        "Higher is better.",
        "",
        "| Mode | Experiment | ArcFace Cosine Mean | Delta vs Baseline |",
        "| --- | --- | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['mode']} | {row['experiment']} | {row['arcface_cosine_mean']} | {row['delta_vs_baseline']} |"
        )

    lines.extend(
        [
            "",
            "## Sources",
            "",
            f"- baseline: `{summaries['baseline']['checkpoint_dir']}`",
            f"- stage1: `{summaries['stage1']['checkpoint_dir']}`",
            f"- stage2: `{summaries['stage2']['checkpoint_dir']}`",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    summaries = {
        "baseline": load_summary(Path(args.baseline_dir).expanduser().resolve()),
        "stage1": load_summary(Path(args.stage1_dir).expanduser().resolve()),
        "stage2": load_summary(Path(args.stage2_dir).expanduser().resolve()),
    }

    rows = build_rows(summaries)
    write_csv(output_dir / "arcface_comparison.csv", rows)
    write_markdown(output_dir / "arcface_comparison.md", rows, summaries)
    print(json.dumps(rows, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
