"""Phase 3 failure gallery: image properties, categories, selection (offline, synthetic)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from promptshift.analysis.gallery import (
    CATEGORIES,
    categorize,
    category_table,
    feature_correlations,
    image_features,
    select_gallery,
)  # fmt: skip


def _disk(h, w, cy, cx, r):
    yy, xx = np.mgrid[:h, :w]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def _image(mask, fg, bg, blur=0):
    import cv2

    img = np.where(mask[..., None], np.array(fg, np.uint8), np.array(bg, np.uint8)).astype(np.uint8)
    return cv2.GaussianBlur(img, (0, 0), blur) if blur else img


def test_features_track_size_contrast_and_sharpness():
    m_big, m_small = _disk(200, 200, 100, 100, 50), _disk(200, 200, 100, 100, 10)
    sharp = image_features(_image(m_big, (230, 60, 60), (90, 40, 40)), m_big, [m_big])
    faint = image_features(_image(m_big, (120, 50, 50), (100, 45, 45)), m_big, [m_big])
    blurry = image_features(_image(m_big, (230, 60, 60), (90, 40, 40), blur=6), m_big, [m_big])
    small = image_features(_image(m_small, (230, 60, 60), (90, 40, 40)), m_small, [m_small])
    assert small["min_object_frac"] < sharp["min_object_frac"]
    assert faint["contrast"] < sharp["contrast"]
    assert blurry["edge_strength"] < sharp["edge_strength"]
    two = image_features(_image(m_big | _disk(200, 200, 20, 20, 5), (200, 0, 0), (0, 0, 0)),
                         m_big, [m_big, _disk(200, 200, 20, 20, 5)])  # fmt: skip
    assert two["n_objects"] == 2 and two["min_object_frac"] < two["area_frac"]


def _toy():
    ids = [f"i{k}" for k in range(9)]
    feats = pd.DataFrame({"min_object_frac": np.arange(9) / 100, "contrast": np.arange(9)[::-1],
                          "edge_strength": np.r_[5, 5, 5, 1, 1, 1, 9, 9, 9]},
                         index=pd.Index(ids, name="image_id"))  # fmt: skip
    dice = {m: pd.DataFrame([np.full(9, 0.9), np.linspace(0.2, 0.8, 9)], index=[0.0, 0.2],
                            columns=ids) for m in ("a", "b")}  # fmt: skip
    return feats, dice


def test_categorize_lowest_third_and_none():
    feats, _ = _toy()
    cats, thr = categorize(feats)
    assert set(thr) == {"min_object_frac", "contrast", "edge_strength"}
    assert cats["small_object"].sum() == 3 and list(cats.index[cats["small_object"]]) == [
        "i0", "i1", "i2"]  # fmt: skip
    assert cats["low_contrast"].sum() == 3 and cats.loc["i8", "low_contrast"]
    assert (cats["none"] == ~cats[CATEGORIES].any(axis=1)).all()


def test_tables_and_selection():
    feats, dice = _toy()
    cats, _ = categorize(feats)
    t = category_table(cats, dice, [0.0, 0.2], dict(n=200, seed=0, ci=0.95))
    row = t[(t.model == "a") & (t.level == 0.2) & (t.category == "small_object")].iloc[0]
    assert row.n == 3 and np.isclose(row["mean"], np.linspace(0.2, 0.8, 9)[:3].mean())
    c = feature_correlations(feats, dice)
    assert len(c) == 2 * 3 * 2 and c.spearman_r.notna().any()
    sel = select_gallery(cats, dice, 0.2, per_category=2)
    assert sel[:2] == [("small_object", "i0"), ("small_object", "i1")]
    assert len({i for _, i in sel}) == len(sel)  # no image twice
