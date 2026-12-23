import csv

from product_search import runlog


def test_rows_are_added_never_replaced(tmp_path):
    path = tmp_path / "runs.csv"
    runlog.log([{"run": "a", "value": 0.5}], path)
    runlog.log([{"run": "b", "value": 0.6}, {"run": "c", "value": 0.7}], path)
    rows = list(csv.DictReader(path.open()))
    assert [row["run"] for row in rows] == ["a", "b", "c"]
    assert all(row["commit"] and row["date"] for row in rows)
