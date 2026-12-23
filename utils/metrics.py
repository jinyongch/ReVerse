"""NumPy implementation of the AV-Deepfake1M 0.0.4 temporal localization metrics.

Proposals are [score, start, end] in descending confidence order per video.
Times and thresholds use float32, including the strict temporal IoU comparison.
"""

import json
from pathlib import Path

import numpy as np


_AP_THRESHOLDS = (0.5, 0.75, 0.9, 0.95)
_AR_THRESHOLDS = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)
_AR_BUDGETS = (50, 30, 20, 10, 5)


def _pairwise_iou(proposals, targets):
    start, end = proposals.T
    left, right = targets.T
    intersection = np.minimum(end[:, None], right) - np.maximum(start[:, None], left)
    union = np.maximum(end[:, None], right) - np.minimum(start[:, None], left)
    return np.divide(
        np.maximum(intersection, 0), union, out=np.zeros_like(union), where=union > 0
    )


def temporal_iou(seg1, seg2):
    segments = np.asarray([seg1, seg2], dtype=np.float32)
    return float(_pairwise_iou(segments[:1], segments[1:])[0, 0])


def _sum_ap_areas(areas):
    # Match the eight float32 accumulators used by AVDF's ndarray reduction.
    # np.sum uses a different addition order, which can change rounded AP.
    end = len(areas) // 8 * 8
    total = np.float32(0)
    if end:
        lanes = np.cumsum(areas[:end].reshape(-1, 8), axis=0)[-1]
        for pair in lanes[:4] + lanes[4:]:
            total += pair
    for area in areas[end:]:
        total += area
    return float(total)


def _average_precision(matches, num_targets):
    if matches.size == 0:
        return 0.0
    if not num_targets:
        return float("nan")  # AP is undefined on a negative-only split.

    tp = np.cumsum(matches, dtype=np.float32)
    recall = tp / np.float32(num_targets)
    precision = tp / np.arange(1, len(tp) + 1, dtype=np.float32)
    # AVDF starts at (recall=1, precision=0) and stops at the first observation.
    envelope = np.maximum.accumulate(precision[::-1])
    areas = np.zeros_like(recall)
    areas[1:] = -np.diff(recall[::-1]) * envelope[:-1]
    return _sum_ap_areas(areas)


def _evaluate(pred_dict, gt_dict, ap_thresholds, ar_budgets, ar_thresholds):
    ap_thresholds = np.asarray(ap_thresholds, dtype=np.float32)
    ar_thresholds = np.asarray(ar_thresholds, dtype=np.float32)
    hits = np.zeros((len(ar_budgets), len(ar_thresholds)), dtype=np.int64)
    scores = []
    matches = []
    num_targets = sum(len(segments) for segments in gt_dict.values())

    # Metadata order determines how equal scores across videos are ranked.
    for name, segments in gt_dict.items():
        # Missing or empty predictions contribute no hits for this video.
        proposals = np.asarray(pred_dict.get(name, []), dtype=np.float32)
        if proposals.size == 0:
            continue
        targets = np.asarray(segments, dtype=np.float32).reshape(-1, 2)
        iou = _pairwise_iou(proposals[:, 1:], targets)

        if len(ap_thresholds):
            scores.append(proposals[:, 0])
            matched = np.zeros((len(ap_thresholds), len(proposals)), dtype=bool)
            # Each annotation takes the first qualifying proposal still available.
            for j, threshold in enumerate(ap_thresholds):
                for overlaps in iou.T:
                    candidates = np.flatnonzero((overlaps > threshold) & ~matched[j])
                    if candidates.size:
                        matched[j, candidates[0]] = True
            matches.append(matched)

        if ar_budgets and len(targets):
            for j, budget in enumerate(ar_budgets):
                best = iou[:budget].max(axis=0, initial=0)
                hits[j] += (best[:, None] > ar_thresholds).sum(axis=0)

    ap = [0.0] * len(ap_thresholds)
    if scores:
        order = np.argsort(-np.concatenate(scores), kind="stable")
        ap = [
            _average_precision(row[order], num_targets)
            for row in np.concatenate(matches, axis=1)
        ]

    ar = [0.0] * len(ar_budgets)
    if num_targets and len(ar_thresholds):
        # Accumulate in threshold order to match AVDF's float32 mean.
        recall = hits.astype(np.float32) / np.float32(num_targets)
        totals = np.cumsum(recall, axis=1)[:, -1]
        ar = (totals / np.float32(len(ar_thresholds))).tolist()
    return ap, ar


def compute_ap(pred_dict, gt_dict, iou_threshold=0.5):
    ap, _ = _evaluate(pred_dict, gt_dict, [iou_threshold], (), ())
    return ap[0]


def compute_ar(pred_dict, gt_dict, n_proposals=50, iou_thresholds=None):
    if iou_thresholds is None:
        iou_thresholds = _AR_THRESHOLDS
    _, ar = _evaluate(pred_dict, gt_dict, (), (n_proposals,), iou_thresholds)
    return ar[0]


def cal_metrics(pred_dict, split="test", dataset="REVERSE"):
    if isinstance(pred_dict, (str, Path)):
        with open(pred_dict, "r") as f:
            pred_dict = json.load(f)

    with open(f"data/{dataset}/{split}_metadata.json", "r") as f:
        gt_dict = {item["file"]: item["fake_segments"] for item in json.load(f)}

    ap, ar = _evaluate(pred_dict, gt_dict, _AP_THRESHOLDS, _AR_BUDGETS, _AR_THRESHOLDS)
    ap_results = {f"AP@{t}": round(x * 100, 2) for t, x in zip(_AP_THRESHOLDS, ap)}
    ar_results = {f"AR@{n}": round(x * 100, 2) for n, x in zip(_AR_BUDGETS, ar)}
    return ap_results, ar_results


if __name__ == "__main__":
    ap_results, ar_results = cal_metrics(
        "exps/C3D/REVERSE/64_3e-05_1e-02_adamw_cosine_True_32_10/test.json"
    )

    print(ap_results)
    print(ar_results)

    ap_values = [f"{value:.2f}" for value in ap_results.values()]
    ar_values = [f"{value:.2f}" for value in ar_results.values()]
    print(f"AP: {','.join(ap_values)}")
    print(f"AR: {','.join(ar_values)}")
