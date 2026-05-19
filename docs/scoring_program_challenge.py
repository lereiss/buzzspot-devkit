"""Scoring program for the BuzzSet sandbox challenge (hidden labels).

Reads:
    /app/input/res/predictions.json   - participant's COCO-format detections
    /app/input/ref/ground_truth.json  - reference annotations (COCO format)

Writes:
    /app/output/scores.json           - leaderboard metrics
"""

import json
import sys
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ---- Paths fixed by Codabench ----

INPUT_DIR = Path("/app/input")
OUTPUT_DIR = Path("/app/output")

RES_FILE = INPUT_DIR / "res" / "predictions.json"
REF_FILE = INPUT_DIR / "ref" / "ground_truth.json"
SCORES_FILE = OUTPUT_DIR / "scores.json"

# ---- Class mapping (must match category_id in ground_truth.json) ----
CLASS_NAMES = {1: "bee", 2: "bumblebee", 3: "hoverfly", 4: "moth"}

# ---- IoU threshold range used for evaluation ----
#IOU_THRS = np.linspace(0.3, 0.95, 14)

def empty_scores():
    """Zero-filled scores dict. Used both on failure and as the schema baseline."""
    s = {
        "map_05095": 0.0,
        "map_05": 0.0,
        "s_map": 0.0,
        "m_map": 0.0,
        "l_map": 0.0,
    }
    for name in CLASS_NAMES.values():
        s[f"AP_{name}"] = 0.0
    return s


def write_zero_scores(error_msg):
    """Emit a zeroed-out scores file and exit with non-zero status."""
    print(f"SCORING FAILED: {error_msg}", file=sys.stderr)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SCORES_FILE.write_text(json.dumps(empty_scores()))
    sys.exit(1)


def load_ground_truth():
    if not REF_FILE.exists():
        write_zero_scores(f"Missing reference file at {REF_FILE}")
    try:
        return COCO(str(REF_FILE))
    except Exception as e:
        write_zero_scores(f"Could not load ground_truth.json: {e}")


def load_predictions(coco_gt):
    """Load predictions, with a fallback that maps file_name -> image_id."""
    if not RES_FILE.exists():
        write_zero_scores(f"Missing predictions file at {RES_FILE}")

    try:
        with open(RES_FILE, encoding="utf-8") as f:
            preds = json.load(f)
    except Exception as e:
        write_zero_scores(f"Could not parse predictions.json: {e}")

    if not isinstance(preds, list):
        write_zero_scores("predictions.json must be a JSON list of detection dicts")
    if len(preds) == 0:
        # Empty list is valid: load it and let mAP come out as 0.
        try:
            return coco_gt.loadRes([])
        except Exception as e:
            write_zero_scores(f"loadRes failed on empty list: {e}")

    # First attempt: assume predictions already use image_id.
    try:
        return coco_gt.loadRes(preds)
    except Exception as e_first:
        # Fallback: maybe participants used file_name instead of image_id.
        print(
            "Initial loadRes failed; retrying with file_name -> image_id remap",
            file=sys.stderr,
        )
        name_to_id = {img["file_name"]: img["id"] for img in coco_gt.dataset["images"]}

        remapped = []
        for i, pred in enumerate(preds):
            for key in ("file_name", "category_id", "bbox", "score"):
                if key not in pred:
                    write_zero_scores(
                        f"loadRes failed (raw: {e_first}); "
                        f"and remap fallback found prediction #{i} missing key '{key}'"
                    )
            fname = pred["file_name"]
            if fname not in name_to_id:
                write_zero_scores(
                    f"loadRes failed (raw: {e_first}); "
                    f"and remap fallback could not find file_name '{fname}' in ground truth"
                )
            remapped.append({
                "image_id": name_to_id[fname],
                "category_id": int(pred["category_id"]),
                "bbox": [float(x) for x in pred["bbox"]],
                "score": float(pred["score"]),
            })

def print_coco_style_scores(scores):
    """
    Prints a COCO scores dictionary with dynamic per-class support.
    """
    # Define primary summary metrics for special formatting
    summary_map = {
        "mAP_05095": "mAP @ [ IoU=0.50:0.95 ]",
        "mAP_05":    "mAP @ [ IoU=0.50      ]",
        "mAP_Small": "mAP @ [ Small Objects ]",
        "mAP_Medium":"mAP @ [ Medium Objects]",
        "mAP_Large": "mAP @ [ Large Objects ]"
    }

    print(f"\n{'='*55}")
    print(f"{'METRIC / CLASS':<35} | {'SCORE':>15}")
    print(f"{'='*55}")

    # 1. Print Summary Metrics first
    for key, label in summary_map.items():
        if key in scores:
            val = scores[key]
            val_str = f"{val:.4f}" if isinstance(val, (float, int)) else str(val)
            print(f"{label:<35} | {val_str:>15}")

    # 2. Print Per-Class Metrics
    print(f"{'-'*35}-|-{'-'*15}")
    print(f"{'PER-CLASS PRECISION (AP)':<35} |")
    print(f"{'-'*35}-|-{'-'*15}")

    for key, val in scores.items():
        # Only print keys that start with AP_ and aren't in our summary map
        if key.startswith("AP_") and key not in summary_map:
            class_name = key.replace("AP_", "").capitalize()
            val_str = f"{val:.4f}" if isinstance(val, (float, int)) else str(val)
            print(f"  > {class_name:<31} | {val_str:>15}")

    print(f"{'='*55}\n")

def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    coco_gt = load_ground_truth()
    coco_dt = load_predictions(coco_gt)

    # ---- Run COCO evaluation ----
    coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
    #coco_eval.params.iouThrs = IOU_THRS

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    iou_50_idx = 0#np.where(np.isclose(coco_eval.params.iouThrs, 0.5))[0]
  
    # ---- Headline metrics ----
    map_05095 = float(coco_eval.stats[0])  # AP @ IoU 0.50:0.95, all areas


    # ---- Size-specific AP @ 0.50 ----
    # precision shape: [T, R, K, A, M]
    #   T: IoU thresholds (index 0 = 0.50)
    #   R: recall thresholds (101 points)
    #   K: categories
    #   A: area ranges  (0=all, 1=small, 2=medium, 3=large)
    #   M: max detections (index -1 = 100)
    precision = coco_eval.eval["precision"]

    def _ap_at(iou_idx,area_idx):
        p = precision[iou_idx, :, :, area_idx, -1]
        valid = p[p > -1]
        return float(valid.mean()) if valid.size else 0.0



    map_05 = _ap_at(iou_50_idx, 0)
    s_map = _ap_at(iou_50_idx, 1)
    m_map = _ap_at(iou_50_idx, 2)
    l_map = _ap_at(iou_50_idx, 3)



    # ---- Per-class AP averaged over the full IoU range, all areas ----
    cat_ids = coco_gt.getCatIds()
    per_class_ap = {}
    for k, cat_id in enumerate(cat_ids):
        p = precision[:, :, k, 0, -1]  # all IoU thresholds, all areas
        valid = p[p > -1]
        ap_k = float(valid.mean()) if valid.size else 0.0
        name = CLASS_NAMES.get(cat_id, f"class_{cat_id}")
        per_class_ap[f"AP_{name}"] = ap_k


    scores = empty_scores()
    scores.update({
        "map_05095": map_05095,
        "map_05": map_05,
        "s_map": s_map,
        "m_map": m_map,
        "l_map": l_map,
    })
    scores.update(per_class_ap)

    print_coco_style_scores(scores)
    SCORES_FILE.write_text(json.dumps(scores))



if __name__ == "__main__":
    main()
