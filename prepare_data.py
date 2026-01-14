# prepare_data_from_annotations.py
"""
Prepare dataset from VOC-style XML annotations.

Expected layout:
data/face-mask-detection/
    images/
        maksssksksss0.png ...
    annotations/
        maksssksksss0.xml ...

Output:
data/processed/
    all/
        mask/
        no_mask/
    train/
        mask/
        no_mask/
    val/
        mask/
        no_mask/
    test/
        mask/
        no_mask/
"""

from pathlib import Path
import xml.etree.ElementTree as ET
from PIL import Image
from sklearn.model_selection import train_test_split
import shutil
import os
import sys

# ---------- CONFIG ----------
RAW_DIR = Path("data/face-mask-detection")
IMAGES_DIR = RAW_DIR / "images"
ANN_DIR = RAW_DIR / "annotations"
OUT_DIR = Path("data/processed")
IMG_SIZE = (224, 224)
RANDOM_SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.15  # final val fraction of whole dataset (adjust if you want different)
# -----------------------------

def map_label(name: str) -> str:
    """Map annotation <name> to 'mask' or 'no_mask'."""
    if name is None:
        return "no_mask"
    n = name.strip().lower()
    # If the annotation contains 'mask' treat as mask, except explicit negatives
    if "without" in n or "no_mask" in n or n == "no-mask" or "no mask" in n:
        return "no_mask"
    if "mask" in n or "with_mask" in n or "masked" in n:
        return "mask"
    # fallback: anything else -> no_mask
    return "no_mask"

def ensure_dirs():
    for split in ("all", "train", "val", "test"):
        for cls in ("mask", "no_mask"):
            (OUT_DIR / split / cls).mkdir(parents=True, exist_ok=True)

def parse_xml(xml_path: Path):
    """Parse one XML and return list of dicts with img filename, label, bbox."""
    results = []
    try:
        tree = ET.parse(str(xml_path))
        root = tree.getroot()
    except Exception as e:
        print(f"[WARN] Failed to parse XML {xml_path}: {e}")
        return results

    # filename element (should include extension)
    filename_elem = root.find("filename")
    if filename_elem is None or not filename_elem.text:
        print(f"[WARN] No <filename> in {xml_path}, skipping.")
        return results
    img_filename = filename_elem.text.strip()

    # iterate objects
    for obj in root.findall("object"):
        name_elem = obj.find("name")
        label_raw = name_elem.text.strip() if name_elem is not None and name_elem.text else None
        label = map_label(label_raw)

        bnd = obj.find("bndbox")
        if bnd is None:
            # skip object without bbox
            continue
        try:
            xmin = int(float(bnd.find("xmin").text))
            ymin = int(float(bnd.find("ymin").text))
            xmax = int(float(bnd.find("xmax").text))
            ymax = int(float(bnd.find("ymax").text))
        except Exception:
            # malformed coords
            continue

        results.append({
            "img_name": img_filename,
            "label": label,
            "bbox": (xmin, ymin, xmax, ymax)
        })

    return results

def crop_and_save(item, image_path: Path, out_base: Path, prefix: str, obj_idx: int):
    """Crop bbox from image, resize, save to out_base/all/{label}/ and return saved Path, or None."""
    try:
        img = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"[WARN] Cannot open image {image_path}: {e}")
        return None

    w, h = img.size
    xmin, ymin, xmax, ymax = item["bbox"]
    # clamp
    xmin = max(0, xmin)
    ymin = max(0, ymin)
    xmax = min(w - 1, xmax)
    ymax = min(h - 1, ymax)
    if xmax <= xmin or ymax <= ymin:
        return None

    crop = img.crop((xmin, ymin, xmax, ymax)).resize(IMG_SIZE)
    label = item["label"]
    out_dir = out_base / "all" / label
    out_dir.mkdir(parents=True, exist_ok=True)
    # create unique filename: xmlstem_objindex_originalfilename_coords.jpg
    original_stem = Path(item["img_name"]).stem
    out_name = f"{prefix}_obj{obj_idx}_{original_stem}_{xmin}_{ymin}_{xmax}_{ymax}.jpg"
    out_path = out_dir / out_name
    try:
        crop.save(out_path, format="JPEG", quality=95)
        return out_path
    except Exception as e:
        print(f"[WARN] Failed saving crop {out_path}: {e}")
        return None

def main():
    ensure_dirs()

    if not ANN_DIR.exists() or not IMAGES_DIR.exists():
        print(f"[ERROR] Expected directories not found. Check paths:\n - {ANN_DIR}\n - {IMAGES_DIR}")
        sys.exit(1)

    ann_files = sorted(ANN_DIR.glob("*.xml"))
    if not ann_files:
        print(f"[ERROR] No XML files found in {ANN_DIR}")
        sys.exit(1)

    saved = {"mask": [], "no_mask": []}
    total_objects = 0
    total_xmls = 0

    for xml in ann_files:
        entries = parse_xml(xml)
        if not entries:
            # no objects → skip
            continue
        total_xmls += 1
        # for each object crop & save
        for idx, entry in enumerate(entries):
            img_name = entry["img_name"]
            img_path = IMAGES_DIR / img_name
            if not img_path.exists():
                # try common alternative extensions if filename lacks ext or different ext
                alt = None
                stem = Path(img_name).stem
                for ext in (".png", ".jpg", ".jpeg"):
                    p = IMAGES_DIR / (stem + ext)
                    if p.exists():
                        alt = p
                        break
                if alt is None:
                    print(f"[WARN] Image file not found for XML {xml.name}: looked for {img_name}")
                    continue
                img_path = alt

            outp = crop_and_save(entry, img_path, OUT_DIR, prefix=xml.stem, obj_idx=idx)
            if outp:
                saved[entry["label"]].append(outp)
                total_objects += 1

    print(f"\nParsed {len(ann_files)} XML files, produced {total_objects} crops from {total_xmls} annotated files.")
    print(f"Saved crops: mask={len(saved['mask'])}, no_mask={len(saved['no_mask'])}")

    # If no crops found, stop.
    if total_objects == 0:
        print("[ERROR] No crops produced. Check your annotations and images.")
        sys.exit(1)

    # prepare lists for splitting
    X = [str(p) for p in (saved["mask"] + saved["no_mask"])]
    y = [1]*len(saved["mask"]) + [0]*len(saved["no_mask"])

    # stratified split: first test, then train/val
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_SEED, stratify=y)
    # compute val fraction relative to X_rest
    val_frac = VAL_SIZE / (1.0 - TEST_SIZE) if (1.0 - TEST_SIZE) > 0 else 0.1
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=val_frac, random_state=RANDOM_SEED, stratify=y_rest)

    # helper to move files into splits (we move to avoid duplicating large files; change to copy if you prefer)
    def place_files(files, labels, split):
        for fpath, lab in zip(files, labels):
            src = Path(fpath)
            labname = "mask" if int(lab) == 1 else "no_mask"
            dest_dir = OUT_DIR / split / labname
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / src.name
            # if already in correct place, skip
            if src.resolve() == dest.resolve():
                continue
            try:
                shutil.move(str(src), str(dest))
            except Exception:
                # fallback to copy + remove
                try:
                    shutil.copy2(str(src), str(dest))
                    src.unlink(missing_ok=True)
                except Exception as e:
                    print(f"[WARN] Failed to move/copy {src} -> {dest}: {e}")

    place_files(X_train, y_train, "train")
    place_files(X_val, y_val, "val")
    place_files(X_test, y_test, "test")

    # after move, remove any remaining files in all/ subfolders (optional cleanup)
    # remove empty dirs under OUT_DIR/all/*
    # try:
    #     for p in (OUT_DIR / "all").iterdir():
    #         if p.is_dir() and not any(p.iterdir()):
    #             p.rmdir()
    # except Exception:
    #     pass

    # final counts
    def count_split(s):
        m = len(list((OUT_DIR / s / "mask").glob("*"))) if (OUT_DIR / s / "mask").exists() else 0
        n = len(list((OUT_DIR / s / "no_mask").glob("*"))) if (OUT_DIR / s / "no_mask").exists() else 0
        return m, n

    print("\nFinal counts (split: mask, no_mask):")
    for sp in ("train", "val", "test"):
        mm, nn = count_split(sp)
        print(f"  {sp}: {mm}, {nn}")

    print("\nDone. You can now run your training script against data/processed/train and /val.")
    return

if __name__ == "__main__":
    main()
