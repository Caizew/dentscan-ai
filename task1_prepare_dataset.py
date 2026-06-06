"""
Task 1 - Dataset Preparation (Fixed)
- Images WITH annotations → Dent
- Images WITHOUT annotations → Healthy
"""

import os
import json
import shutil
import random
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG — update these paths
# ─────────────────────────────────────────────
ANNOTATIONS_FILE = r"c:/Users/User/Downloads/Telegram Desktop/coco_dataset/coco_dataset/annotations.json"
IMAGES_DIR       = r"c:/Users/User/Downloads/Telegram Desktop/coco_dataset/coco_dataset/images"
OUTPUT_DIR       = r"c:/Users/User/Downloads/Telegram Desktop/coco_dataset/coco_dataset/dataset"

TRAIN_RATIO = 0.70
VAL_RATIO   = 0.15
TEST_RATIO  = 0.15
RANDOM_SEED = 42
# ─────────────────────────────────────────────

def load_coco_labels(annotations_file):
    with open(annotations_file, "r") as f:
        coco = json.load(f)

    # All image IDs that have at least one annotation → Dent
    annotated_image_ids = set(ann["image_id"] for ann in coco["annotations"])

    image_labels = {}
    for img in coco["images"]:
        filename = os.path.basename(img["file_name"])
        if img["id"] in annotated_image_ids:
            image_labels[filename] = "Dent"
        else:
            image_labels[filename] = "Healthy"

    return image_labels


def split_data(image_labels, train_ratio, val_ratio, seed):
    class_groups = defaultdict(list)
    for filename, label in image_labels.items():
        class_groups[label].append(filename)

    train, val, test = [], [], []
    for label, files in class_groups.items():
        random.seed(seed)
        random.shuffle(files)
        n       = len(files)
        n_train = int(n * train_ratio)
        n_val   = int(n * val_ratio)
        train += [(f, label) for f in files[:n_train]]
        val   += [(f, label) for f in files[n_train:n_train + n_val]]
        test  += [(f, label) for f in files[n_train + n_val:]]

    return train, val, test


def copy_files(file_list, split_name, images_dir, output_dir):
    missing = 0
    for filename, label in file_list:
        src      = os.path.join(images_dir, filename)
        dest_dir = os.path.join(output_dir, split_name, label)
        os.makedirs(dest_dir, exist_ok=True)
        dest = os.path.join(dest_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, dest)
        else:
            print(f"  ⚠️  Missing: {src}")
            missing += 1
    return missing


def main():
    print("=" * 50)
    print("  Task 1 — Dataset Preparation")
    print("=" * 50)

    image_labels = load_coco_labels(ANNOTATIONS_FILE)
    print(f"\n📦 Total images: {len(image_labels)}")

    class_counts = defaultdict(int)
    for label in image_labels.values():
        class_counts[label] += 1

    print("\n📊 Class Distribution:")
    for cls, count in class_counts.items():
        print(f"   {cls}: {count} images ({count/len(image_labels)*100:.1f}%)")

    train, val, test = split_data(image_labels, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED)
    print(f"\n✂️  Split Summary:")
    print(f"   Train : {len(train)} images")
    print(f"   Val   : {len(val)} images")
    print(f"   Test  : {len(test)} images")

    print(f"\n📁 Copying files to '{OUTPUT_DIR}/'...")
    # Clean output dir first to avoid stale files
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    m1 = copy_files(train, "train", IMAGES_DIR, OUTPUT_DIR)
    m2 = copy_files(val,   "val",   IMAGES_DIR, OUTPUT_DIR)
    m3 = copy_files(test,  "test",  IMAGES_DIR, OUTPUT_DIR)

    total_missing = m1 + m2 + m3
    if total_missing:
        print(f"\n⚠️  {total_missing} images were not found in images folder")
    else:
        print("\n✅ All files copied successfully!")

    print(f"\n📂 Output structure:")
    for split in ["train", "val", "test"]:
        for label in ["Dent", "Healthy"]:
            path  = os.path.join(OUTPUT_DIR, split, label)
            count = len(os.listdir(path)) if os.path.exists(path) else 0
            print(f"   {split}/{label}/  →  {count} images")

    print("\n🎉 Task 1 complete! Dataset is ready.\n")


if __name__ == "__main__":
    main()