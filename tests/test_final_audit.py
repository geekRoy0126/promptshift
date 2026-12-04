"""Reject duplicated or missing records rather than silently changing the sample."""

import importlib.util

import pandas as pd
import pytest

from promptshift.paths import REPO_ROOT


def test_final_audit_rejects_incomplete_and_duplicate_grids():
    spec = importlib.util.spec_from_file_location(
        "audit_role_c_final", REPO_ROOT / "scripts/audit_role_c_final.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    df = pd.DataFrame(
        [
            dict(
                image_id=i,
                perturb="box_jitter",
                level=0.0,
                seed=0,
                flag="ok",
                dice=0.8,
                split="test",
            )
            for i in ["a", "b"]
        ]
    )
    args = ({"a", "b"}, [("box_jitter", 0.0, 0)])
    module.check_grid(df, *args)
    with pytest.raises(ValueError, match="Grid mismatch"):
        module.check_grid(df.iloc[:1], *args)
    with pytest.raises(ValueError, match="Duplicate"):
        module.check_grid(pd.concat([df, df.iloc[:1]]), *args)
    invalid = df.copy()
    invalid.loc[0, "flag"] = "invalid"
    with pytest.raises(ValueError, match="Invalid"):
        module.check_grid(invalid, *args)
