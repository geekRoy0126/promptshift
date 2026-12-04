"""Check RGB/L/RGBA uploads and invalid requests through a mock Gradio HTTP server."""

import importlib.metadata
import json
import platform
import tempfile
from pathlib import Path

from gradio_client import Client, handle_file
from PIL import Image

from promptshift.demo import build_app
from promptshift.paths import REPO_ROOT


def main():
    out = REPO_ROOT / "results/validation/phase3_demo"
    out.mkdir(exist_ok=True, parents=True)
    app = build_app(out / "unused_mock_weights", mock=True)
    checks = []
    try:
        app.launch(
            server_name="127.0.0.1",
            server_port=7867,
            share=False,
            prevent_thread_lock=True,
            quiet=True,
        )
        client = Client("http://127.0.0.1:7867", verbose=False)
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ["RGB", "L", "RGBA"]:
                p = Path(tmp) / f"{mode}.png"
                Image.new(mode, (80, 60)).save(p)
                result = client.predict(handle_file(str(p)), 10, 20, 90, 80, api_name="/predict")
                assert "synthetic" in result[2]
                for file in result[:2]:
                    with Image.open(file) as im:
                        assert im.size == (80, 60)
                checks.append(dict(input_mode=mode, box=[10, 20, 90, 80], passed=True))
            for label, image, box in [
                ("reversed", handle_file(str(p)), [90, 20, 10, 80]),
                ("missing", None, [10, 20, 90, 80]),
            ]:
                try:
                    client.predict(image, *box, api_name="/predict")
                except Exception as e:
                    expected = "bottom-right" if label == "reversed" else "Upload an image"
                    assert expected in str(e), str(e)
                    checks.append(dict(invalid_input=label, rejected=True))
                else:
                    raise AssertionError("Invalid request accepted")
        report = dict(
            mode="MOCK HTTP UI verification only; synthetic masks are not experiment results",
            real_inference_rerun=False,
            host="127.0.0.1",
            share=False,
            python=platform.python_version(),
            gradio=importlib.metadata.version("gradio"),
            checks=checks,
        )
        (out / "mock_http_check.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        app.close()


if __name__ == "__main__":
    main()
