"""A real Gradio transport format must not leak into the exported PNG files."""

import importlib.util

import numpy as np
from PIL import Image

from promptshift.paths import REPO_ROOT


def test_demo_exports_explicit_png(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "validate_real_demo", REPO_ROOT / "scripts/validate_real_demo.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    source, destination = tmp_path / "transport.png", tmp_path / "export.png"
    pixels = np.arange(20 * 30 * 3, dtype=np.uint8).reshape(20, 30, 3)
    Image.fromarray(pixels).save(source, format="WEBP", lossless=True)
    result = module.export_png(source, destination)
    with Image.open(destination) as exported:
        assert exported.format == "PNG"
        assert np.array_equal(np.asarray(exported), pixels)
    assert np.array_equal(result, pixels)
