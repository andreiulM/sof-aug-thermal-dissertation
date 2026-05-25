import os
import json
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# Create dummy GT
gt_dict = {
    "images": [{"id": 1, "width": 640, "height": 480}],
    "categories": [{"id": 0, "name": "Person"}],
    "annotations": [
        {"id": 1, "image_id": 1, "category_id": 0, "bbox": [100, 100, 50, 50], "area": 2500, "iscrowd": 0},
        {"id": 2, "image_id": 1, "category_id": 0, "bbox": [200, 200, 50, 50], "area": 2500, "iscrowd": 0}
    ]
}

# Create dummy DT
dt_list = [
    {"image_id": 1, "category_id": 0, "bbox": [102, 102, 48, 48], "score": 0.9},
]

with open("scratch_gt.json", "w") as f: json.dump(gt_dict, f)
with open("scratch_dt.json", "w") as f: json.dump(dt_list, f)

coco_gt = COCO("scratch_gt.json")
coco_dt = coco_gt.loadRes("scratch_dt.json")
coco_eval = COCOeval(coco_gt, coco_dt, "bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()

# Print the shape of precision and recall
print("Recall shape:", coco_eval.eval['recall'].shape)
# T=10, K=1, A=4, M=3 -> (10, 1, 4, 3)
recall_50 = coco_eval.eval['recall'][0, 0, 0, 2] # T=0 (0.5), K=0, A=0 (all), M=2 (100)
print("Recall@50:", recall_50)

# Precision is (T, R, K, A, M) -> (10, 101, 1, 4, 3)
# To get overall precision, typically they report average over recall thresholds, or max F1.
precision_array = coco_eval.eval['precision'][0, :, 0, 0, 2]
mean_precision = np.mean(precision_array[precision_array > -1])
print("Mean Precision@50:", mean_precision)

os.remove("scratch_gt.json")
os.remove("scratch_dt.json")
