"""COCO instances sharing one source image must remain one inference unit."""

import numpy as np
import pandas as pd
import pytest

from promptshift.analysis.stats import bootstrap_ci, curve, source_image_groups, wilcoxon_by_level


def test_repeated_instances_do_not_manufacture_independent_images():
    values = np.repeat([0.0, 1.0], 100)
    groups = np.repeat(["image_a", "image_b"], 100)
    assert bootstrap_ci(values, clusters=groups) == (0.0, 1.0)
    naive = bootstrap_ci(values)
    assert naive[0] > 0.3 and naive[1] < 0.7
    # Duplicating every instance within its original image cannot narrow cluster CIs.
    assert bootstrap_ci(np.repeat(values, 2), clusters=np.repeat(groups, 2)) == (0.0, 1.0)


def test_coco_curve_keeps_instance_weighted_mean_and_reports_real_image_count():
    ids = ["000000000001_1", "000000000001_2", "000000000001_3", "000000000002_4"]
    df = pd.DataFrame(
        dict(
            dataset="coco_val2017",
            image_id=ids,
            level=0.0,
            perturb="box_jitter",
            flag="ok",
            dice=[0.0, 0.0, 0.0, 1.0],
        )
    )
    result = curve(df, "box_jitter").iloc[0]
    assert result["mean"] == 0.25
    assert result.n_instances == 4 and result.n_images == 2
    assert result.lo == 0.0 and result.hi == 1.0


def test_paired_test_collapses_instances_to_source_images():
    ids = ["000000000001_1", "000000000001_2", "000000000002_3"]
    a = pd.DataFrame([[0.2, 0.6, 0.8]], index=[0.2], columns=ids)
    b = pd.DataFrame([[0.1, 0.2, 0.3]], index=[0.2], columns=ids)
    groups = pd.Series(["a", "a", "b"], index=ids)
    result = wilcoxon_by_level(a, b, clusters=groups).iloc[0]
    assert result.n == 2 and result.n_instances == 3
    assert result.mean_diff == pytest.approx((0.1 + 0.4 + 0.5) / 3)


def test_cluster_alignment_and_coco_id_validation():
    with pytest.raises(ValueError, match="align"):
        bootstrap_ci([0.2, 0.3], clusters=["a"])
    with pytest.raises(ValueError, match="encoding"):
        source_image_groups(pd.DataFrame({"dataset": ["coco_val2017"]}), ["bad_id"])
    assert source_image_groups(pd.DataFrame({"dataset": ["busi"]}), ["benign_1"]) is None


def test_unique_cluster_bootstrap_preserves_previous_results():
    values = [0.1, 0.2, 0.4, 0.9]
    assert bootstrap_ci(values) == bootstrap_ci(values, clusters=["a", "b", "c", "d"])
