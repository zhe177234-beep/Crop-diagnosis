import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ml" / "src"))

from manifest import (  # noqa: E402
    build_manifest, canonical_label, grouped_stratified_split, validate_rows,
)


def _make_dataset(root: Path) -> None:
    for folder, count in [("Tomato___Early_blight", 10), ("healthy", 10)]:
        (root / folder).mkdir(parents=True)
        for i in range(count):
            (root / folder / f"{i}.jpg").write_bytes(f"{folder}-{i}".encode())


def test_canonical_label_aliases():
    assert canonical_label("Tomato___Early_blight") == "early_blight"
    assert canonical_label("healthy") == "healthy"
    assert canonical_label("potato___early_blight") is None


def test_build_and_split_is_grouped_stratified_and_deterministic(tmp_path):
    _make_dataset(tmp_path)
    rows = build_manifest(tmp_path, "fixture", license_name="test")
    assert len(rows) == 20
    # Same plant photographed twice must stay in one split.
    rows[0]["plant_id"] = rows[1]["plant_id"] = "plant-1"

    split = grouped_stratified_split(rows, seed=7)
    assert validate_rows(split) == []
    by_id = {r["image_id"]: r["split"] for r in split}
    assert by_id[rows[0]["image_id"]] == by_id[rows[1]["image_id"]]
    for label in ("early_blight", "healthy"):
        counts = [sum(1 for r in split if r["label"] == label and r["split"] == s)
                  for s in ("train", "val", "test")]
        assert counts[0] > counts[1] and sum(counts) == 10
    again = grouped_stratified_split(rows, seed=7)
    assert [r["split"] for r in split] == [r["split"] for r in again]


def test_validate_flags_duplicates_and_leakage(tmp_path):
    _make_dataset(tmp_path)
    rows = build_manifest(tmp_path, "fixture")
    rows[1]["sha256"] = rows[0]["sha256"]
    rows[0].update(plant_id="p1", split="train")
    rows[2].update(plant_id="p1", split="test")
    problems = validate_rows(rows)
    assert any("duplicate" in p for p in problems)
    assert any("leaks across splits" in p for p in problems)
