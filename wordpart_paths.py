"""Portable runtime paths for the submitted WordPart3D snapshot."""

import os
from pathlib import Path
import sys

WORDPART_ROOT = os.environ.get("WORDPART_ROOT", str(Path(__file__).resolve().parent))
COSMO3D_ROOT = os.environ.get("COSMO3D_ROOT", str(Path(WORDPART_ROOT) / "third_party" / "cosmo3d"))
LLM_ROOT = os.environ.get("WORDPART_LLM_ROOT", str(Path(WORDPART_ROOT) / "models"))
LLM_MODEL = f"{LLM_ROOT}/Qwen3-32B-FP8"

COSMO3D_DATASET_ROOT = f"{COSMO3D_ROOT}/dataset"
COSMO3D_TRAIN_ROOT = f"{COSMO3D_DATASET_ROOT}/trainingdata"
D3COMPAT_ROOT = f"{COSMO3D_DATASET_ROOT}/3dcompat200"
COSMO3D_CHECKPOINT_ROOT = f"{COSMO3D_DATASET_ROOT}/checkpoints"
ORGFIND3D_CKPT = f"{COSMO3D_CHECKPOINT_ROOT}/orgfind3d.pth"
OURS_FINAL_CKPT = f"{COSMO3D_CHECKPOINT_ROOT}/ours_final.pth"

WORDPART_DATA_ROOT = f"{WORDPART_ROOT}/data"
WORDPART_LABELS_ROOT = f"{WORDPART_DATA_ROOT}/labels"
WORDPART_TRAIN_DATA_ROOT = os.environ.get(
    "WORDPART_TRAIN_DATA_ROOT", f"{WORDPART_DATA_ROOT}/train_data"
)
WORDPART_DESCRIPTIONS_FILE = f"{WORDPART_DATA_ROOT}/descriptions.json"
WORDPART_RELATIVE_DESCRIPTIONS_FILE = f"{WORDPART_DATA_ROOT}/relative_descriptions.json"
WORDPART_VISUALIZATIONS_ROOT = f"{WORDPART_DATA_ROOT}/visualizations"
WORDPART_RESULTS_ROOT = f"{WORDPART_ROOT}/results"


def ensure_project_paths() -> None:
    """Put WordPart first and CoSMo3D second on sys.path.

    Both projects expose top-level namespace packages such as model/ and
    training/. Keeping this order lets WordPart resolve its own modules while
    still making CoSMo3D subpackages available.
    """
    for path in (WORDPART_ROOT, COSMO3D_ROOT):
        while path in sys.path:
            sys.path.remove(path)
    sys.path.insert(0, COSMO3D_ROOT)
    sys.path.insert(0, WORDPART_ROOT)
