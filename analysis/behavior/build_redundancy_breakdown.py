#!/usr/bin/env python3
"""Build prior-layer/sibling repetition tables from raw judge annotations.

The six behavior-analysis runs store one ``mr_repetition.jsonl`` judgment per
trajectory. This script keeps the latest valid judgment for each key, takes the
intersection of trajectory keys across all six models (the canonical paired
63-trajectory cohort), and writes:

* ``plots/sec_3/behaviour_redundancy_modes.csv``: mutually exclusive aggregate
  counts and rates for prior-layer-only, sibling-only, both, and any redundancy;
* ``plots/sec_3/behaviour_redundancy_by_layer.csv``: combined redundancy counts
  and rates at each zero-based internal scaffold layer; and
* ``plots/sec_3/behaviour_redundancy_modes.tex``: a compact wraptable using the
  aggregate CSV values.

Controls are excluded from every denominator. ``redundant_prior`` means a
direction repeats earlier-layer work; ``redundant_sibling`` means it repeats a
direction proposed in the same layer; ``redundant_both`` is kept separate so
the first two columns remain mutually exclusive. Combined redundancy is the
union of all three verdicts.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from .summarize_pathologies import REDUNDANT, latest_valid
except ImportError:  # Support direct execution from the repository root.
    from summarize_pathologies import REDUNDANT, latest_valid


REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = Path(__file__).resolve().parent / "outputs"
PLOT_DIR = REPO_ROOT / "plots" / "sec_3"


@dataclass(frozen=True)
class ModelRun:
    name: str
    slug: str
    directory: str


MODELS = (
    ModelRun(
        "Qwen3.5-9B",
        "qwen35_9b",
        "pathologies_sol_medium_mr_only_tcsbench_qwen35_9b_scaffold_64",
    ),
    ModelRun(
        "Qwen3.5-122B-A10B",
        "qwen35_122b_a10b",
        "pathologies_sol_medium_mr_only_tcsbench_qwen35_122b_a10b_scaffold_64",
    ),
    ModelRun(
        "DeepSeek V4 Flash",
        "deepseek_v4_flash",
        "pathologies_sol_medium_mr_only_tcsbench_deepseek_v4_flash_scaffold_64",
    ),
    ModelRun(
        "Inkling Small",
        "inkling_small",
        "pathologies_sol_medium_mr_only_tcsbench_inkling_small_scaffold_64",
    ),
    ModelRun(
        "GLM-5.3-Flash",
        "glm53_flash",
        "pathologies_sol_medium_mr_only_tcsbench_glm53_flash_scaffold_63",
    ),
    ModelRun(
        "LOrE-MidT-9B",
        "lore_midt_9b",
        "pathologies_sol_medium_mr_only_tcsbench_lore_midt_9b_64",
    ),
)

TABLE_NAMES = {
    "Qwen3.5-9B": "Qwen-9B",
    "Qwen3.5-122B-A10B": "Qwen-122B",
    "DeepSeek V4 Flash": "DeepSeek",
    "Inkling Small": "Inkling",
    "GLM-5.3-Flash": "GLM",
    "LOrE-MidT-9B": r"\textbf{LOrE-MidT-9B}",
}


def trajectory_key(row: dict[str, Any]) -> tuple[str, int]:
    return row["problem_id"], int(row["sample_idx"])


def direction_layer(label: str) -> int:
    """Recover the zero-based layer from labels such as ``3a`` or ``3#1``."""
    label = str(label)
    return int(label[:-1]) if label[-1:].isalpha() else int(label.split("#")[0])


def load_runs(outputs_dir: Path = OUTPUTS) -> tuple[dict[str, list[dict[str, Any]]], set[tuple[str, int]]]:
    runs = {
        model.slug: latest_valid(outputs_dir / model.directory / "mr_repetition.jsonl")
        for model in MODELS
    }
    common_keys = set.intersection(
        *({trajectory_key(row) for row in rows} for rows in runs.values())
    )
    if len(common_keys) != 63:
        raise ValueError(f"expected 63 common trajectories, found {len(common_keys)}")
    return runs, common_keys


def flatten_directions(
    rows: list[dict[str, Any]], common_keys: set[tuple[str, int]]
) -> list[dict[str, Any]]:
    directions = []
    for row in rows:
        if trajectory_key(row) not in common_keys:
            continue
        for item in row["judgment"]["directions"]:
            if item["verdict"] == "control":
                continue
            directions.append({**item, "layer": direction_layer(item["label"])})
    return directions


def write_outputs(outputs_dir: Path = OUTPUTS, plot_dir: Path = PLOT_DIR) -> None:
    runs, common_keys = load_runs(outputs_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)
    mode_rows = []
    layer_rows = []
    for model in MODELS:
        directions = flatten_directions(runs[model.slug], common_keys)
        denominator = len(directions)
        counts = {
            verdict: sum(row["verdict"] == verdict for row in directions)
            for verdict in (
                "redundant_prior",
                "redundant_sibling",
                "redundant_both",
            )
        }
        any_count = sum(row["verdict"] in REDUNDANT for row in directions)
        mode_rows.append(
            {
                "model": model.name,
                "slug": model.slug,
                "noncontrol_directions": denominator,
                "prior_only_count": counts["redundant_prior"],
                "prior_only_percent": 100 * counts["redundant_prior"] / denominator,
                "sibling_only_count": counts["redundant_sibling"],
                "sibling_only_percent": 100
                * counts["redundant_sibling"]
                / denominator,
                "both_count": counts["redundant_both"],
                "both_percent": 100 * counts["redundant_both"] / denominator,
                "any_count": any_count,
                "any_percent": 100 * any_count / denominator,
            }
        )
        for layer in sorted({row["layer"] for row in directions}):
            layer_directions = [row for row in directions if row["layer"] == layer]
            redundant = sum(row["verdict"] in REDUNDANT for row in layer_directions)
            layer_rows.append(
                {
                    "model": model.name,
                    "slug": model.slug,
                    "layer_index": layer,
                    "display_layer": layer + 1,
                    "redundant_count": redundant,
                    "noncontrol_directions": len(layer_directions),
                    "redundancy_percent": 100 * redundant / len(layer_directions),
                }
            )

    mode_path = plot_dir / "behaviour_redundancy_modes.csv"
    with mode_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=mode_rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(mode_rows)

    layer_path = plot_dir / "behaviour_redundancy_by_layer.csv"
    with layer_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=layer_rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(layer_rows)

    tex_path = plot_dir / "behaviour_redundancy_modes.tex"
    lines = [
        r"\begin{wraptable}{r}{0.55\textwidth}",
        r"\centering",
        r"\footnotesize",
        r"\vspace{-0.3cm}",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{l | c c c c}",
        r"\toprule",
        r"& \textbf{Prior layer} & \textbf{Sibling} & \textbf{Both} & \textbf{Any} \\",
        r"\midrule",
    ]
    for index, row in enumerate(mode_rows):
        if index == len(mode_rows) - 1:
            lines.append(r"\midrule")
        name = TABLE_NAMES[row["model"]]
        lines.append(
            f"{name} & {row['prior_only_percent']:.1f} & "
            f"{row['sibling_only_percent']:.1f} & {row['both_percent']:.1f} & "
            f"{row['any_percent']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\caption{\footnotesize{\textbf{Direction redundancy (\%).} Prior-layer and sibling columns are mutually exclusive; Both repeats both earlier-layer and same-layer work. Any is their union. Rates use non-control directions from the paired 63-trajectory cohort.}}",
            r"\label{tab:direction_redundancy_modes}",
            r"\vspace{-0.4cm}",
            r"\end{wraptable}",
            "",
        ]
    )
    tex_path.write_text("\n".join(lines))
    print(f"wrote {mode_path}")
    print(f"wrote {layer_path}")
    print(f"wrote {tex_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS)
    parser.add_argument("--plot-dir", type=Path, default=PLOT_DIR)
    args = parser.parse_args()
    write_outputs(outputs_dir=args.outputs_dir, plot_dir=args.plot_dir)


if __name__ == "__main__":
    main()
