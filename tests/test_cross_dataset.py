import importlib.util

from promptshift.paths import REPO_ROOT

spec = importlib.util.spec_from_file_location(
    "cdt", REPO_ROOT / "scripts" / "make_cross_dataset_table.py"
)
cdt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cdt)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_build_reads_summaries_and_raw_baselines(tmp_path):
    s = tmp_path / "results" / "summary" / "p2_coco_box"
    write(
        s / "metrics.csv",
        "model,perturb,level,metric,mean,lo,hi,n_images\n"
        "medsam,box_jitter,0.0,dice,0.8,0.7,0.9,10\n"
        "medsam,box_jitter,0.0,iou,0.1,0.0,0.2,10\n"
        "medsam,box_scale,1.5,dice,0.6,0.5,0.7,10\n",
    )
    write(s / "dice_drop.csv", "model,d0,d1,delta,lo,hi\nmedsam,0.8,0.7,0.1,0.05,0.15\n")
    b = tmp_path / "results" / "summary" / "c_busi_box"
    write(b / "crossover.csv", "model,baseline,n_images,first_level,interp,label\n"
          "medsam,unet,5,0.2,0.18,20%\n")  # fmt: skip
    write(tmp_path / "results" / "raw" / "c_busi_box" / "unet_train.json", '{"test_dice": 0.82}')

    text = cdt.build(tmp_path)
    row = "| COCO val2017 | unseen | MedSAM | 0.800 | – | – | – | 0.600 | 0.100 [0.050, 0.150] |"
    assert row in text
    assert "| BUSI | 0.820 | – | – | – | 20% |" in text


def test_repo_table_covers_all_datasets():
    text = cdt.build()
    for label, *_ in cdt.DATASETS:
        assert f"| {label} |" in text
