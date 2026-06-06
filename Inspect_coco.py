import json

ANNOTATIONS_FILE = r"c:/Users/User/Downloads/Telegram Desktop/coco_dataset/coco_dataset/annotations.json"

with open(ANNOTATIONS_FILE, "r") as f:
    coco = json.load(f)

print("=== CATEGORIES ===")
for cat in coco["categories"]:
    print(cat)

print(f"\n=== IMAGES (first 5) ===")
for img in coco["images"][:5]:
    print(img)

print(f"\n=== ANNOTATIONS (first 10) ===")
for ann in coco["annotations"][:10]:
    print(ann)

print(f"\n=== TOTALS ===")
print(f"Total images:      {len(coco['images'])}")
print(f"Total annotations: {len(coco['annotations'])}")
print(f"Total categories:  {len(coco['categories'])}")

# Count annotations per category
from collections import Counter
cat_counts = Counter(ann["category_id"] for ann in coco["annotations"])
print(f"\n=== ANNOTATION COUNT PER CATEGORY ID ===")
for cat_id, count in cat_counts.items():
    cat_name = next(c["name"] for c in coco["categories"] if c["id"] == cat_id)
    print(f"  Category {cat_id} ({cat_name}): {count} annotations")