import json

import numpy as np


def temporal_iou(seg1, seg2):
    s1, e1 = float(seg1[0]), float(seg1[1])
    s2, e2 = float(seg2[0]), float(seg2[1])

    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = max(e1, e2) - min(s1, s2)

    if union <= 0:
        return 0.0
    return inter / union


def compute_ap(pred_dict, gt_dict, iou_threshold=0.5):
    all_preds = []
    num_gts = 0

    gt_used = {}
    for file_name, gt_segments in gt_dict.items():
        gt_used[file_name] = [False] * len(gt_segments)
        num_gts += len(gt_segments)

    for file_name, pred_segments in pred_dict.items():
        for pred in pred_segments:
            if len(pred) != 3:
                continue
            score, begin, end = pred
            all_preds.append((file_name, float(score), [float(begin), float(end)]))

    all_preds.sort(key=lambda x: x[1], reverse=True)

    if num_gts == 0:
        return 0.0

    tp = np.zeros(len(all_preds), dtype=np.float32)
    fp = np.zeros(len(all_preds), dtype=np.float32)

    for i, (file_name, score, pred_seg) in enumerate(all_preds):
        gt_segments = gt_dict.get(file_name, [])
        best_iou = 0.0
        best_j = -1

        for j, gt_seg in enumerate(gt_segments):
            iou = temporal_iou(pred_seg, gt_seg)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_threshold and best_j >= 0 and not gt_used[file_name][best_j]:
            tp[i] = 1.0
            gt_used[file_name][best_j] = True
        else:
            fp[i] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)

    recall = tp_cum / (num_gts + 1e-8)
    precision = tp_cum / (tp_cum + fp_cum + 1e-8)

    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))

    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])

    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])

    return float(ap)


def compute_ar(pred_dict, gt_dict, n_proposals=50, iou_thresholds=None):
    if iou_thresholds is None:
        iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    recalls = []

    for thr in iou_thresholds:
        total_hit = 0
        total_gt = 0

        for file_name, gt_segments in gt_dict.items():
            preds = sorted(
                pred_dict.get(file_name, []), key=lambda x: x[0], reverse=True
            )[:n_proposals]

            total_gt += len(gt_segments)

            for gt_seg in gt_segments:
                matched = False
                for pred in preds:
                    if len(pred) != 3:
                        continue
                    score, begin, end = pred
                    iou = temporal_iou([begin, end], gt_seg)
                    if iou >= thr:
                        matched = True
                        break
                if matched:
                    total_hit += 1

        recall = total_hit / total_gt if total_gt > 0 else 0.0
        recalls.append(recall)

    return float(np.mean(recalls))


def cal_metrics(pred_dict, split="test", dataset="REVERSE"):
    if isinstance(pred_dict, str):
        with open(pred_dict, "r") as f:
            pred_dict = json.load(f)

    with open(f"data/{dataset}/{split}_metadata.json", "r") as f:
        gt_data = json.load(f)
    gt_dict = {}
    for item in gt_data:
        gt_dict[item["file"]] = item["fake_segments"]

    ap_iou_thresholds = [0.5, 0.75, 0.9, 0.95]
    ar_n_proposals = [50, 30, 20, 10, 5]
    ar_iou_thresholds = [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]

    ap_results = {}
    for thr in ap_iou_thresholds:
        ap = compute_ap(pred_dict, gt_dict, thr)
        ap_results[f"AP@{thr}"] = round(ap * 100, 2)

    ar_results = {}
    for n in ar_n_proposals:
        ar = compute_ar(pred_dict, gt_dict, n, ar_iou_thresholds)
        ar_results[f"AR@{n}"] = round(ar * 100, 2)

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
