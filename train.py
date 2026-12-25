import json
from pathlib import Path

import joblib
import pandas as pd

from student_risk.model import build_pipeline, evaluate, split_data


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "student_academic_risk.csv"
    if not data_path.exists():
        raise FileNotFoundError("Önce python scripts/generate_data.py çalıştırın.")

    frame = pd.read_csv(data_path)
    splits = split_data(frame)
    model = build_pipeline(splits.x_train)
    model.fit(splits.x_train, splits.y_train)
    metrics = evaluate(model, splits.x_test, splits.y_test)

    models_dir = root / "models"
    reports_dir = root / "reports"
    models_dir.mkdir(exist_ok=True)
    reports_dir.mkdir(exist_ok=True)
    joblib.dump(model, models_dir / "student_risk_model.joblib")
    (reports_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf8"
    )
    print(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

