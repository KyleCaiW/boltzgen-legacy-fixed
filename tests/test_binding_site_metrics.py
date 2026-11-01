"""Binding-site fractions include a single annotated hotspot."""

# Pytest injects the fixture imported from the shared SASA tests.
# ruff: noqa: F811

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_sasa_integrity import (
    CASES,
    dataset,  # noqa: F401
    prepare,
)

from boltzgen.task.analyze.analyze import Analyze


@pytest.mark.parametrize("site_count", [0, 1, 2])
@pytest.mark.parametrize("has_design", [False, True])
def test_binding_site_fraction_uses_strict_distance_to_design(
    dataset,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    site_count: int,
    has_design: bool,
) -> None:
    feat, directory = prepare(dataset, tmp_path / "site", CASES["multiple_targets"])
    design_mask = feat["design_mask"].bool()
    feat["binding_type"].zero_()
    target_tokens = torch.where(~feat["chain_design_mask"].bool())[0]
    assert len(target_tokens) == 2
    feat["binding_type"][target_tokens[:site_count]] = 1
    centers = feat["center_coords"]
    centers[design_mask] = centers.new_tensor([4.0, 0.0, 0.0])
    centers[target_tokens] = centers.new_tensor([20.0, 0.0, 0.0])
    centers[target_tokens[0]] = 0.0
    if not has_design:
        feat["design_mask"] = torch.zeros_like(design_mask)
        feat["chain_design_mask"] = torch.zeros_like(design_mask)
    data = SimpleNamespace(
        cfg=SimpleNamespace(target_id_regex=r"^(.*)$"),
        predict_set=SimpleNamespace(get_sample=lambda **_: feat),
    )
    monkeypatch.setattr(torch, "set_num_interop_threads", lambda _: None)
    task = Analyze(
        "test",
        data,
        design_dir=str(directory / "analysis"),
        allatom_fold_metrics=False,
        compute_lddts=False,
    )
    assert task.compute_metrics(sample_id=feat["id"]) == feat["id"]
    with np.load(task.metrics_dir / f"metrics_{feat['id']}.npz") as metrics:
        for threshold in task.bindsite_adherence_thresholds:
            key = f"bindsite_under_{threshold}rmsd"
            if site_count == 0 or not has_design:
                assert key not in metrics
            else:
                expected = (1.0 / site_count) if threshold > 4 else 0.0
                assert metrics[key].item() == pytest.approx(expected)
