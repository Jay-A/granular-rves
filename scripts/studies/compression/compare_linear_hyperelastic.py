from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml
import numpy as np


ROOT = Path(__file__).resolve().parents[3]

LINEAR_CONFIG = ROOT / "examples" / "example.yaml"
HYPERELASTIC_CONFIG = ( ROOT / "examples" / "nonlinearsprint"
    / "01_neo_hookean_cylinder_compression.yaml"
)

STUDY_DIR = ROOT / "output" / "studies" / "linear_vs_neo_hookean_compression"

YOUNGS_MODULUS = 65000.0        # guess: 65GPa
POISSON_RATIO = 0.17            # guess, both for quartz sand

STRAIN_INCREMENT = 0.0075
FINAL_STRAIN = 0.35

COMPRESSION_LEVELS = np.arange(
    STRAIN_INCREMENT,
    FINAL_STRAIN,
    STRAIN_INCREMENT,
).tolist()

if not COMPRESSION_LEVELS or not np.isclose(
    COMPRESSION_LEVELS[-1], FINAL_STRAIN
):
    COMPRESSION_LEVELS.append(FINAL_STRAIN)

MODELS = {
    "linear": LINEAR_CONFIG,
    "neo_hookean": HYPERELASTIC_CONFIG,
}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream)


def write_config(config: dict, path: Path) -> None:
    with path.open("w", encoding="utf-8") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)


def find_reaction_history(output_dir: Path) -> Path:
    """Find the reaction-history CSV by its expected column names."""
    for path in output_dir.rglob("*.csv"):
        with path.open("r", encoding="utf-8", newline="") as stream:
            reader = csv.DictReader(stream)
            if {"name", "step", "time", "reaction"}.issubset(
                reader.fieldnames or []
            ):
                return path

    raise FileNotFoundError(
        f"No reaction-history CSV found under {output_dir}"
    )


def read_top_reaction(output_dir: Path) -> float:
    reaction_file = find_reaction_history(output_dir)

    with reaction_file.open("r", encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        top_rows = [
            row for row in rows
            if row["name"] == "top_force"
        ]

    if not top_rows:
        raise ValueError(
            f"No top_force entries found in {reaction_file}"
        )

    # Use the converged record (largest step).
    converged = max(top_rows, key=lambda row: int(row["step"]))
    return float(converged["reaction"])


def run_case(
    model: str,
    template_path: Path,
    compression: float,
    temporary_config_dir: Path,
) -> dict:
    config = load_config(template_path)

    # Use identical material parameters for both formulations.
    constitutive = config["mechanics"]["constitutive"]
    material_parameters = next(iter(constitutive.values()))
    material_parameters["youngs_modulus"] = YOUNGS_MODULUS
    material_parameters["poisson_ratio"] = POISSON_RATIO

    # Cylinder height is 1.0, so displacement = -compression.
    config["loading"]["value"] = -compression

    run_name = f"{model}_{compression:.3f}"
    run_output = STUDY_DIR / run_name

    # Remove only this run's previous output, if present.
    if run_output.exists():
        shutil.rmtree(run_output)

    config["output"]["directory"] = str(run_output)
    config["output"]["reaction_history"] = True

    temporary_config = temporary_config_dir / f"{run_name}.yaml"
    write_config(config, temporary_config)

    print(
        f"\nRunning {model}: "
        f"compression={compression:.3%}"
    )

    subprocess.run(
        [
            sys.executable,
            "-m",
            "granular_rves",
            str(temporary_config),
        ],
        cwd=ROOT,
        check=True,
    )

    top_reaction = read_top_reaction(run_output)

    print(f"  Top reaction: {top_reaction:.8e} N")

    return {
        "compression": compression,
        "model": model,
        "top_force_signed": top_reaction,
        "top_force_magnitude": abs(top_reaction),
        "output_directory": str(run_output.relative_to(ROOT)),
    }


def main() -> None:
    if not LINEAR_CONFIG.is_file():
        raise FileNotFoundError(LINEAR_CONFIG)

    if not HYPERELASTIC_CONFIG.is_file():
        raise FileNotFoundError(HYPERELASTIC_CONFIG)

    if STUDY_DIR.exists():
        response = input(
            f"Study directory already exists:\n"
            f"  {STUDY_DIR}\n"
            "Delete it and start a fresh study? [y/N]: "
        ).strip().lower()

        if response != "y":
            print("Study cancelled. Existing results were preserved.")
            return

        shutil.rmtree(STUDY_DIR)

    STUDY_DIR.mkdir(parents=True)

    run_results = []

    with tempfile.TemporaryDirectory(
        prefix="compression_study_",
        dir=ROOT,
    ) as temporary_dir:
        temporary_config_dir = Path(temporary_dir)

        for compression in COMPRESSION_LEVELS:
            for model, template_path in MODELS.items():
                result = run_case(
                    model=model,
                    template_path=template_path,
                    compression=compression,
                    temporary_config_dir=temporary_config_dir,
                )
                run_results.append(result)

                # Save progress after every successful run.
                with (STUDY_DIR / "runs.csv").open(
                    "w", encoding="utf-8", newline=""
                ) as stream:
                    writer = csv.DictWriter(
                        stream,
                        fieldnames=[
                            "compression",
                            "model",
                            "top_force_signed",
                            "top_force_magnitude",
                            "output_directory",
                        ],
                    )
                    writer.writeheader()
                    writer.writerows(run_results)

    # Pair the linear and nonlinear results at each compression level.
    by_case = {
        (row["compression"], row["model"]): row
        for row in run_results
    }

    comparison_rows = []

    for compression in COMPRESSION_LEVELS:
        linear_force = by_case[
            (compression, "linear")
        ]["top_force_magnitude"]

        nonlinear_force = by_case[
            (compression, "neo_hookean")
        ]["top_force_magnitude"]

        relative_difference = (
            abs(nonlinear_force - linear_force)
            / nonlinear_force
            * 100.0
            if nonlinear_force != 0.0
            else float("nan")
        )

        comparison_rows.append({
            "compression": compression,
            "linear_top_force": linear_force,
            "neo_hookean_top_force": nonlinear_force,
            "relative_difference_percent": relative_difference,
        })

    comparison_file = STUDY_DIR / "comparison.csv"

    with comparison_file.open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "compression",
                "linear_top_force",
                "neo_hookean_top_force",
                "relative_difference_percent",
            ],
        )
        writer.writeheader()
        writer.writerows(comparison_rows)

    print("\nStudy complete.")
    print(f"Run results:  {STUDY_DIR / 'runs.csv'}")
    print(f"Comparison:   {comparison_file}")


if __name__ == "__main__":
    main()
