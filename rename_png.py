import shutil
from pathlib import Path

INPUT_PATHS = ["Data/train", "Data/test", "Data/valid"]
IMAGE_EXTS = {".png"}
DRY_RUN = False
OUTPUT_DIR = ["all_data/train", "all_data/test", "all_data/valid"]

data_dir = Path("Data").resolve()
if data_dir.is_dir():
    actual = sorted(p.name for p in data_dir.iterdir() if p.is_dir())
    print(f"Subfolders actually inside {data_dir}: {actual}\n")

summary = []

for input_path in INPUT_PATHS:
    root = Path(input_path).resolve()
    output_dir = (root / "all_images").resolve()

    if not root.is_dir():
        summary.append(f"{input_path}: MISSING ({root})")
        continue

    all_files = [p for p in root.rglob("*") if p.is_file() and output_dir not in p.parents]
    images = sorted(p for p in all_files if p.suffix.lower() in IMAGE_EXTS)

    if not images:
        exts = sorted({p.suffix.lower() for p in all_files})
        summary.append(f"{input_path}: 0 .png files (found extensions: {exts})")
        continue

    plan = [
        (img, output_dir / f"{root.name}_{index:02d}{img.suffix.lower()}")
        for index, img in enumerate(images, start=1)
    ]

    if not DRY_RUN:
        output_dir.mkdir(parents=True, exist_ok=True)
        for old, new in plan:
            shutil.copy2(old, new)

    summary.append(f"{input_path}: copied {len(plan)} files -> {output_dir}")

print("--- Summary ---")
for line in summary:
    print(line)
