import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from datasets import build_dataset, sub_dataset
from models import BACKBONE_CROP_SIZES, build_model
from utils.metrics import cal_metrics
from utils.proposals import filter_proposals, get_proposals


def is_main_process():
    return dist.get_rank() == 0


def save_frame_confidence_txt(frame_confidence_dict, save_dir):
    txt_dir = os.path.join(save_dir, "frame_confidence")
    os.makedirs(txt_dir, exist_ok=True)

    for video_name, confidences in frame_confidence_dict.items():
        save_name = video_name.replace("/", "_").replace(".mp4", ".txt")
        save_path = os.path.join(txt_dir, save_name)
        with open(save_path, "w") as f:
            for frame_idx, conf in enumerate(confidences):
                f.write(f"{frame_idx}\t{conf:.6f}\n")


@torch.no_grad()
def test(model, dataloader, amp=False, save_dir=None, dataset="REVERSE"):
    model.eval()

    if isinstance(dataloader.sampler, DistributedSampler):
        dataloader.sampler.set_epoch(0)

    frame_probs = []
    frame_preds = []
    frame_targets = []

    video_probs_dict = defaultdict(list)
    video_target_dict = {}
    frame_confidence_dict = {}

    proposal_dict = {}

    gpu_name = torch.cuda.get_device_name(0)
    dtype = torch.bfloat16 if "3090" in gpu_name else torch.float16

    for batch in tqdm(dataloader, desc="Test", disable=not is_main_process()):
        video, bm_label, frame_label, video_label, video_name, num_frames, fps = batch

        if isinstance(video, torch.Tensor):
            video = video.cuda(non_blocking=True)
        else:
            video = {k: v.cuda(non_blocking=True) for k, v in video.items()}

        bm_label = bm_label.float().cuda(non_blocking=True)
        frame_label = frame_label.float().cuda(non_blocking=True)
        video_label = video_label.float().cuda(non_blocking=True)

        with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
            bm_map, frame_logits = model(video)
            frame_logits = frame_logits.squeeze(1)

        probs = torch.sigmoid(frame_logits.float())

        bm_map = bm_map.float()
        batch_samples = bm_map.size(0)
        temporal_size = bm_map.size(-1)
        for idx in range(batch_samples):
            save_name = video_name[idx].replace("/", "_").replace(".mp4", ".csv")
            save_path = os.path.join(save_dir, "proposals", save_name)
            proposals = get_proposals(
                bm_map[idx], temporal_size, int(num_frames[idx]), save_path
            )
            proposal_list = filter_proposals(proposals, int(fps[idx]))
            proposal_dict[video_name[idx]] = proposal_list

            frame_conf = F.interpolate(
                probs[idx][None, None],
                size=int(num_frames[idx]),
                mode="linear",
                align_corners=False,
            )[0, 0]
            frame_confidence_dict[video_name[idx]] = (
                frame_conf.detach().cpu().numpy().tolist()
            )

        preds = (probs >= 0.5).long()
        frame_label = (frame_label >= 0.5).long()

        # ===== frame-level =====
        frame_probs.extend(probs.detach().float().cpu())
        frame_preds.extend(preds.detach().cpu())
        frame_targets.extend(frame_label.detach().cpu())

        # ===== video-level =====
        batch_size = video_label.size(0)
        for i in range(batch_size):
            video_id = video_name[i]
            prob = probs[i].detach().float().cpu().numpy().max()
            label = int(video_label[i].detach().cpu().numpy())
            video_probs_dict[video_id].append(prob)
            video_target_dict[video_id] = label

    gathered_dicts = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_dicts, proposal_dict)

    frame_targets = torch.cat(frame_targets).cuda()
    frame_preds = torch.cat(frame_preds).cuda()
    frame_probs = torch.cat(frame_probs).cuda()

    gathered_targets = [
        torch.zeros_like(frame_targets) for _ in range(dist.get_world_size())
    ]
    gathered_preds = [
        torch.zeros_like(frame_preds) for _ in range(dist.get_world_size())
    ]
    gathered_probs = [
        torch.zeros_like(frame_probs) for _ in range(dist.get_world_size())
    ]

    dist.all_gather(gathered_targets, frame_targets)
    dist.all_gather(gathered_preds, frame_preds)
    dist.all_gather(gathered_probs, frame_probs)

    gathered_video_probs = [None for _ in range(dist.get_world_size())]
    gathered_video_target = [None for _ in range(dist.get_world_size())]
    gathered_frame_confidence = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_video_probs, dict(video_probs_dict))
    dist.all_gather_object(gathered_video_target, video_target_dict)
    dist.all_gather_object(gathered_frame_confidence, frame_confidence_dict)

    if not is_main_process():
        return None, None, None, None, None, None

    proposal_dict_global = {}
    for d in gathered_dicts:
        proposal_dict_global.update(d)

    frame_confidence_global = {}
    for d in gathered_frame_confidence:
        frame_confidence_global.update(d)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        with open(f"{save_dir}/test.json", "w") as f:
            json.dump(proposal_dict_global, f, indent=4)
        save_frame_confidence_txt(frame_confidence_global, save_dir)
    ap_results, ar_results = cal_metrics(proposal_dict_global, dataset=dataset)

    frame_targets_global = torch.cat(gathered_targets, dim=0).cpu().numpy()
    frame_preds_global = torch.cat(gathered_preds, dim=0).cpu().numpy()
    frame_probs_global = torch.cat(gathered_probs, dim=0).cpu().numpy()

    frame_acc = accuracy_score(frame_targets_global, frame_preds_global) * 100
    frame_auc = (
        roc_auc_score(frame_targets_global, frame_probs_global) * 100
        if len(np.unique(frame_targets_global)) > 1
        else 0.0
    )

    video_probs_merged = defaultdict(list)
    video_target_merged = {}
    for d in gathered_video_probs:
        for vid, probs in d.items():
            video_probs_merged[vid].extend(probs)
    for d in gathered_video_target:
        video_target_merged.update(d)

    video_probs_list = []
    video_preds_list = []
    video_targets_list = []
    for video_id, probs in video_probs_merged.items():
        mean_prob = float(np.mean(probs))
        label = video_target_merged[video_id]
        video_probs_list.append(mean_prob)
        video_preds_list.append(int(mean_prob >= 0.5))
        video_targets_list.append(label)

    video_acc = accuracy_score(video_targets_list, video_preds_list) * 100
    video_auc = (
        roc_auc_score(video_targets_list, video_probs_list) * 100
        if len(np.unique(video_targets_list)) > 1
        else 0.0
    )

    return frame_acc, frame_auc, video_acc, video_auc, ap_results, ar_results


def main(args):
    if args.crop_size is None:
        args.crop_size = BACKBONE_CROP_SIZES[args.backbone]
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    model, transform = build_model(
        args.backbone,
        temporal_size=args.temporal_size,
        max_duration=args.max_duration,
        crop_size=args.crop_size,
    )
    model = model.cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if is_main_process():
        print(f"backbone: {args.backbone}")
        print(f"temporal_size: {args.temporal_size}")
        print(f"max_duration: {args.max_duration}")

    # ===== dataset =====
    dataset = build_dataset(
        name=args.dataset,
        split="test",
        temporal_size=args.temporal_size,
        max_duration=args.max_duration,
        transform=transform,
        crop_size=args.crop_size,
    )

    if args.debug:
        dataset = sub_dataset(dataset)

    if is_main_process():
        print(f"Dataset: {args.dataset}")
        print(f"Num samples: {len(dataset)}")
        print(f"AMP mode: {args.amp}")

    sampler = DistributedSampler(dataset, shuffle=False)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
    )

    # ===== load checkpoint =====
    if not os.path.isfile(args.resume):
        raise FileNotFoundError(f"{args.resume} not found")

    checkpoint = torch.load(
        args.resume, map_location=f"cuda:{local_rank}", weights_only=True
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    if is_main_process():
        print(f"Loaded checkpoint: {args.resume}")
        print(f"Best Epoch: {checkpoint['epoch']}")
        print(f"Best Acc: {checkpoint['best_acc']:.2f}")
        print(f"Best AUC: {checkpoint['best_auc']:.2f}")
        print(f"Best AP: {checkpoint['best_ap']:.2f}")
        print(f"Best AR: {checkpoint['best_ar']:.2f}")

    # ===== test =====
    save_dir = os.path.dirname(args.resume)
    frame_acc, frame_auc, video_acc, video_auc, ap_results, ar_results = test(
        model, dataloader, args.amp, save_dir, dataset=args.dataset
    )

    if is_main_process():
        print("\n===== TEST RESULT =====")
        print(f"Frame Acc: {frame_acc:.2f}")
        print(f"Frame AUC: {frame_auc:.2f}")
        print(f"Video Acc: {video_acc:.2f}")
        print(f"Video AUC: {video_auc:.2f}")
        print(f"{video_acc:.2f},{video_auc:.2f},{frame_acc:.2f},{frame_auc:.2f}")

        print(ap_results)
        print(ar_results)
        ap_values = [f"{value:.2f}" for value in ap_results.values()]
        ar_values = [f"{value:.2f}" for value in ar_results.values()]
        print(f"AP: {','.join(ap_values)}")
        print(f"AR: {','.join(ar_values)}")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone", choices=BACKBONE_CROP_SIZES, default="ViViT")
    parser.add_argument("--crop_size", type=int)
    parser.add_argument(
        "--dataset",
        type=str,
        default="REVERSE",
        choices=["REVERSE"],
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--temporal_size", type=int, default=32)
    parser.add_argument("--max_duration", type=int, default=10)
    parser.add_argument("--resume", type=str, required=True)
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()

    main(args)
