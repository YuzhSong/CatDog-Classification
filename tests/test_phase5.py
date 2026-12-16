import sys
from pathlib import Path

import pytest

from catdog.io import read_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_recompute_frozen_test_statistics():
    from phase4_audit import table
    from phase5_freeze import GROUPS, ROOT
    from phase5_report import collect, summary

    records, pairs = collect()
    assert len(records) == 21 and len(pairs) == 4
    stats = {r["group"]: r for r in table(ROOT / "SEED_STABILITY.csv")}
    for name in GROUPS:
        row = summary(name, [r for r in records if r["group"] == name])
        for key, value in row.items():
            if key != "group":
                assert float(stats[name][key]) == pytest.approx(value, abs=1e-9)


def test_lock_covers_full_roster():
    from phase5_freeze import DEMO, ROOT, freeze
    from phase5_test import verify_manifest

    doc = read_json(ROOT / "MODEL_MANIFEST.json")
    verify_manifest(doc)
    assert doc == freeze()
    assert {e["group"] for e in doc["entries"] if e["demo"]} == set(DEMO)
    assert all(e["seed"] == 42 for e in doc["entries"] if e["demo"])
    doc["entries"][0]["epoch"] += 1
    with pytest.raises(ValueError):
        verify_manifest(doc)


def test_paired_statistics():
    from phase5_report import KEYS, summary

    rows = [
        dict(seed=s, **dict.fromkeys(KEYS, x))
        for s, x in zip([42, 123, 2026], [0.1, 0.2, 0.3], strict=True)
    ]
    assert summary("delta", rows)["accuracy_sd"] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        summary("delta", rows[:2])


def test_calibration_threshold():
    from phase4_audit import scores

    rows = [dict(index=i, target=i % 2, prediction=1, p_cat=0.05, p_dog=0.95) for i in range(2000)]
    values, cm = scores(rows, {i: i % 2 for i in range(2000)})
    assert cm == [[0, 1000], [0, 1000]]
    assert values["wrong95"] == 1000
    assert values["ece"] == pytest.approx(0.45)
    assert values["brier"] == pytest.approx(0.4525)
