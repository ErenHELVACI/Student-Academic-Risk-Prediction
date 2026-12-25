import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate(rows: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prior_gpa = np.clip(rng.normal(2.8, 0.65, rows), 1.0, 4.0)
    attendance = np.clip(rng.normal(82, 13, rows), 35, 100)
    study_hours = np.clip(rng.normal(16, 7, rows), 2, 40)
    assignments = np.clip(rng.normal(78, 16, rows), 25, 100)
    sleep_hours = np.clip(rng.normal(7, 1.2, rows), 4, 10)
    course_load = rng.integers(3, 8, rows)
    internet_access = rng.choice(["Yes", "No"], rows, p=[0.91, 0.09])
    part_time_job = rng.choice(["Yes", "No"], rows, p=[0.38, 0.62])
    extracurricular = rng.choice(["Yes", "No"], rows, p=[0.45, 0.55])
    family_support = rng.choice(["Low", "Medium", "High"], rows, p=[0.18, 0.42, 0.40])

    risk_score = (
        -0.48 * prior_gpa
        -0.025 * attendance
        -0.045 * study_hours
        -0.025 * assignments
        -0.13 * sleep_hours
        + 0.30 * course_load
        + 0.72 * (part_time_job == "Yes")
        + 0.85 * (internet_access == "No")
        + 0.65 * (family_support == "Low")
        + rng.normal(0, 1.15, rows)
        + 4.1
    )
    at_risk = (risk_score > 0).astype(int)

    return pd.DataFrame(
        {
            "student_id": [f"ST-{i:05d}" for i in range(1, rows + 1)],
            "prior_gpa": np.round(prior_gpa, 2),
            "attendance": np.round(attendance, 1),
            "study_hours": np.round(study_hours, 1),
            "assignment_completion": np.round(assignments, 1),
            "sleep_hours": np.round(sleep_hours, 1),
            "course_load": course_load,
            "internet_access": internet_access,
            "part_time_job": part_time_job,
            "extracurricular": extracurricular,
            "family_support": family_support,
            "at_risk": at_risk,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=3000)
    parser.add_argument("--output", default="data/student_academic_risk.csv")
    args = parser.parse_args()

    frame = generate(args.rows)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"{len(frame)} rows written to {output}")


if __name__ == "__main__":
    main()
