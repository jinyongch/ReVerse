import os

import numpy as np
import pandas as pd


def get_proposals(bm_map, temporal_size, num_frames, save_path=None, top_k=100):
    bm_map = bm_map.detach().cpu().numpy()

    df = pd.DataFrame(bm_map)
    df = df.stack().reset_index()
    df.columns = ["duration", "begin", "score"]

    df["end"] = df["duration"] + df["begin"]
    df = df[(df["duration"] > 0) & (df["end"] <= temporal_size)]
    df = df.reset_index(drop=True)[["begin", "end", "score"]]

    df["begin"] = (df["begin"] / temporal_size * num_frames).astype(int)
    df["end"] = (df["end"] / temporal_size * num_frames).astype(int)
    df["begin"] = df["begin"].clip(0, num_frames - 1)
    df["end"] = df["end"].clip(0, num_frames - 1)

    df = df.sort_values("score", ascending=False).iloc[:top_k].reset_index(drop=True)
    if save_path is not None:
        save_dir = os.path.dirname(save_path)
        os.makedirs(save_dir, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


def iou_with_anchors(anchor_min, anchor_max, box_min, box_max):
    inter_min = np.maximum(anchor_min, box_min)
    inter_max = np.minimum(anchor_max, box_max)
    inter_len = np.maximum(inter_max - inter_min, 0.0)

    union_min = np.minimum(anchor_min, box_min)
    union_max = np.maximum(anchor_max, box_max)
    union_len = np.maximum(union_max - union_min, 1e-8)

    return inter_len / union_len


def soft_nms(df, fps=25, alpha=0.7234, t1=0.1968, t2=0.4123, top_k=100):
    df = df.sort_values(by="score", ascending=False).reset_index(drop=True)

    t_start = list(df.begin.values[:] / fps)
    t_end = list(df.end.values[:] / fps)
    t_score = list(df.score.values[:])

    r_start = []
    r_end = []
    r_score = []

    while len(t_score) > 1 and len(r_score) <= top_k:
        max_index = t_score.index(max(t_score))

        tmp_iou_list = iou_with_anchors(
            np.array(t_start),
            np.array(t_end),
            t_start[max_index],
            t_end[max_index],
        )

        for idx in range(len(t_score)):
            if idx != max_index:
                tmp_iou = tmp_iou_list[idx]
                tmp_width = t_end[max_index] - t_start[max_index]
                if tmp_iou > t1 + (t2 - t1) * tmp_width:
                    t_score[idx] *= np.exp(-np.square(tmp_iou) / alpha)

        r_start.append(t_start[max_index])
        r_end.append(t_end[max_index])
        r_score.append(t_score[max_index])

        t_start.pop(max_index)
        t_end.pop(max_index)
        t_score.pop(max_index)

    new_df = pd.DataFrame()
    new_df["score"] = r_score
    new_df["begin"] = r_start
    new_df["end"] = r_end

    return new_df


def filter_proposals(df, fps=25, alpha=0.7234, t1=0.1968, t2=0.4123, top_k=100):
    if len(df) > 1:
        df = soft_nms(df, fps=fps, alpha=alpha, t1=t1, t2=t2, top_k=top_k)

    df = df.sort_values(by="score", ascending=False).reset_index(drop=True)

    proposal_list = []
    for idx in range(len(df)):
        score = round(float(df.score.values[idx]), 4)
        if score > 0:
            proposal_list.append(
                [
                    score,
                    round(float(df.begin.values[idx]), 2),
                    round(float(df.end.values[idx]), 2),
                ]
            )

    return proposal_list
