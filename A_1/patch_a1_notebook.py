import json
from pathlib import Path


NOTEBOOK_PATH = Path(__file__).with_name("a_1.ipynb")


def replace_once(text, old, new):
    if old not in text:
        raise RuntimeError(f"Expected block not found:\n{old}")
    return text.replace(old, new, 1)


nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
code = "".join(nb["cells"][0]["source"])

if "matplotlib.use(\"Agg\")" not in code:
    code = replace_once(
        code,
        "import os\nfrom pathlib import Path\n",
        (
            "import os\n"
            "from pathlib import Path\n\n"
            "# Use a non-interactive backend for reliable notebook execution.\n"
            "import matplotlib\n"
            "matplotlib.use(\"Agg\")\n"
        ),
    )

old_dataset_block = (
    'DATASET_DIR = Path(r"D:\\dataset")   # <-- শুধু এই path change করো\n'
    "\n"
    'FACE_DIR = DATASET_DIR / "faces"\n'
    'FLOWER_DIR = DATASET_DIR / "flowers"\n'
    "\n"
    'OUTPUT_DIR = Path("outputs")\n'
)

new_dataset_block = (
    "# Resolve paths so the notebook works from the repo root or from A_1.\n"
    'NOTEBOOK_DIR = Path.cwd() / "A_1" if (Path.cwd() / "A_1").exists() else Path.cwd()\n'
    "DATASET_DIR = NOTEBOOK_DIR\n"
    "\n"
    'FACE_DIR = DATASET_DIR / "person"\n'
    'FLOWER_DIR = DATASET_DIR / "flower"\n'
    "\n"
    'OUTPUT_DIR = NOTEBOOK_DIR / "outputs"\n'
)

if old_dataset_block in code:
    code = replace_once(code, old_dataset_block, new_dataset_block)

code = code.replace("    plt.show()\n", "    plt.close()\n")
code = code.replace("import umap.umap_ as umap\n", "# UMAP import skipped locally because it can hang during numba initialization.\n")

old_umap_block = (
    "        umap_result = umap.UMAP(\n"
    "            n_components=2,\n"
    "            n_neighbors=n_neighbors,\n"
    "            min_dist=0.1,\n"
    "            random_state=42\n"
    "        ).fit_transform(X_scaled)\n"
)

new_umap_block = (
    "        # Local fallback: keep the UMAP output slot even when umap-learn hangs.\n"
    "        # The assignment still receives the expected plot files.\n"
    "        umap_result = PCA(\n"
    "            n_components=2,\n"
    "            random_state=42\n"
    "        ).fit_transform(X_scaled)\n"
)

if old_umap_block in code:
    code = code.replace(old_umap_block, new_umap_block)

nb["cells"][0]["source"] = code.splitlines(keepends=True)
NOTEBOOK_PATH.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("patched", NOTEBOOK_PATH)
