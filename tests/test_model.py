
from scripts.generate_data import generate
from student_risk.model import build_pipeline, evaluate, split_data


def test_generated_data_has_expected_columns_and_target():
    frame = generate(300)
    assert len(frame) == 300
    assert "at_risk" in frame
    assert set(frame["at_risk"].unique()).issubset({0, 1})


def test_pipeline_trains_and_evaluates():
    frame = generate(500)
    splits = split_data(frame)
    model = build_pipeline(splits.x_train)
    model.fit(splits.x_train, splits.y_train)
    metrics = evaluate(model, splits.x_test, splits.y_test)
    assert set(metrics) == {"roc_auc", "average_precision", "recall", "f1"}
    assert all(0 <= value <= 1 for value in metrics.values())
