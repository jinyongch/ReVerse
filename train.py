import argparse
import logging
import os
import warnings

import numpy as np
import torch
import torch.distributed as dist
from sklearn.metrics import roc_auc_score
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from datasets import build_dataset, sub_dataset
from losses import build_loss
from models import BACKBONE_CROP_SIZES, build_model
from optimizers import build_optimizer
from schedulers import build_scheduler
from test import test
from utils import Log, set_seed
from utils.metrics import cal_metrics
from utils.proposals import filter_proposals, get_proposals

logging.getLogger("clearml").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


def is_main_process():
    return dist.get_rank() == 0


def run_one_epoch(
    epoch,
    model,
    dataloader,
    phase="Train",
    criterion=None,
    amp=False,
    scaler=None,
    log=None,
    optimizer=None,
):
    if phase == "Train":
        model.train()
        dataloader.sampler.set_epoch(epoch)
    else:
        model.eval()

    all_probs = []
    all_targets = []

    proposal_dict = {}

    total_samples = 0
    total_loss = 0.0
    total_sub_losses = {}

    total_correct = 0
    total_frame_samples = 0

    gpu_name = torch.cuda.get_device_name(0)
    dtype = torch.bfloat16 if "3090" in gpu_name else torch.float16

    for idx, (
        video,
        bm_label,
        frame_label,
        video_label,
        video_name,
        num_frames,
        fps,
    ) in enumerate(
        tqdm(
            dataloader, desc=f"{phase}: [Epoch: {epoch}]", disable=not is_main_process()
        )
    ):
        video = video.cuda(non_blocking=True)
        bm_label = bm_label.float().cuda(non_blocking=True)
        frame_label = frame_label.float().cuda(non_blocking=True)
        video_label = video_label.float().cuda(non_blocking=True)

        if phase == "Train":
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(phase == "Train"):
            with torch.autocast(device_type="cuda", dtype=dtype, enabled=amp):
                bm_map, frame_logits = model(video)
                frame_logits = frame_logits.squeeze(1)

                loss, loss_dict = criterion(
                    outputs=(bm_map, frame_logits),
                    targets=(bm_label, frame_label),
                )

            if phase == "Train":
                if not amp or dtype == torch.bfloat16:
                    loss.backward()
                    optimizer.step()
                else:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()

        batch_samples = video.size(0)
        total_samples += batch_samples
        total_loss += loss.item() * batch_samples

        for k, v in loss_dict.items():
            total_sub_losses[k] = total_sub_losses.get(k, 0.0) + v * batch_samples

        pos_prob = torch.sigmoid(frame_logits.float())
        pred = (pos_prob >= 0.5).long()
        frame_label = (frame_label >= 0.5).long()

        total_correct += (pred == frame_label).sum().item()
        total_frame_samples += frame_label.numel()

        all_probs.extend(pos_prob.detach().cpu())
        all_targets.extend(frame_label.detach().cpu())

        bm_map = bm_map.float()
        temporal_size = bm_map.size(-1)
        for i in range(batch_samples):
            proposals = get_proposals(bm_map[i], temporal_size, int(num_frames[i]))
            proposal_list = filter_proposals(proposals, int(fps[i]))
            proposal_dict[video_name[i]] = proposal_list

        if phase == "Train" and idx % 100 == 0 and idx > 0:
            metric_vals = torch.tensor(
                [total_samples, total_loss, total_correct, total_frame_samples]
            ).cuda()
            dist.all_reduce(metric_vals)

            if is_main_process():
                n = int(metric_vals[0].item())
                avg_loss = metric_vals[1].item() / n
                avg_acc = int(metric_vals[2].item()) / int(metric_vals[3].item()) * 100
                iteration = idx + epoch * len(dataloader)

                log.scalar("avg_loss", "train_batch", avg_loss, iteration)
                log.scalar("avg_acc", "train_batch", avg_acc, iteration)

                for k, v in total_sub_losses.items():
                    log.scalar(f"avg_{k}", "train_batch", v / n, iteration)

                sub_str = " ".join(
                    f"{k}: {v / n:.4f}" for k, v in total_sub_losses.items()
                )
                tqdm.write(
                    f"{phase}: [Epoch: {epoch}][{idx:05d}/{len(dataloader)}] "
                    f"[Loss: {avg_loss:.4f}] ({sub_str}) [Acc: {avg_acc:.2f}]"
                )

    metric_vals = torch.tensor(
        [total_samples, total_loss, total_correct, total_frame_samples]
    ).cuda()
    dist.all_reduce(metric_vals)

    n = int(metric_vals[0].item())
    epoch_loss = metric_vals[1].item() / n
    epoch_acc = int(metric_vals[2].item()) / int(metric_vals[3].item()) * 100

    epoch_sub_losses = {}
    for k, v in total_sub_losses.items():
        t = torch.tensor([v]).cuda()
        dist.all_reduce(t)
        epoch_sub_losses[k] = t.item() / n

    all_probs = torch.cat(all_probs, dim=0).cuda()
    all_targets = torch.cat(all_targets, dim=0).cuda()

    gathered_probs = [torch.zeros_like(all_probs) for _ in range(dist.get_world_size())]
    gathered_targets = [
        torch.zeros_like(all_targets) for _ in range(dist.get_world_size())
    ]
    dist.all_gather(gathered_probs, all_probs)
    dist.all_gather(gathered_targets, all_targets)

    gathered_dicts = [None for _ in range(dist.get_world_size())]
    dist.all_gather_object(gathered_dicts, proposal_dict)

    all_probs_global = torch.cat(gathered_probs, dim=0).detach().cpu().numpy()
    all_targets_global = torch.cat(gathered_targets, dim=0).detach().cpu().numpy()

    if is_main_process():
        epoch_auc = (
            roc_auc_score(all_targets_global, all_probs_global) * 100
            if len(np.unique(all_targets_global)) > 1
            else 0.0
        )
        proposal_dict_global = {}
        for d in gathered_dicts:
            proposal_dict_global.update(d)
        ap, ar = cal_metrics(proposal_dict_global, phase.lower(), dataset="REVERSE")
    else:
        epoch_auc = 0.0
        ap = 0.0
        ar = 0.0

    return epoch_loss, epoch_sub_losses, epoch_acc, epoch_auc, ap, ar


def main(args):
    if args.crop_size is None:
        args.crop_size = BACKBONE_CROP_SIZES[args.backbone]
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    exp_name = f"{args.batch_size}_{args.lr:.0e}_{args.weight_decay:.0e}"
    exp_name += f"_{args.loss}_{args.optimizer}_{args.scheduler}"
    exp_name += f"_{args.temporal_size}_{args.max_duration}_{args.crop_size}"
    exp_name += "_amp" if args.amp else ""
    exp_name += f"_{dist.get_world_size()}"
    exp_name += "_freeze" if args.freeze else ""
    exp_name += f"_{args.tag}" if args.tag else ""

    task_name = f"{args.backbone}_{args.dataset}_{exp_name}"
    log = Log(args.project, task_name, args) if is_main_process() else None

    set_seed(args.seed + local_rank)

    save_dir = os.path.join(
        args.output_dir,
        "debug" if args.debug else os.path.join(args.backbone, args.dataset, exp_name),
    )
    best_path = os.path.join(save_dir, "best_model.pth")
    if is_main_process():
        os.makedirs(save_dir, exist_ok=True)

    model, transform = build_model(
        args.backbone,
        temporal_size=args.temporal_size,
        max_duration=args.max_duration,
        freeze=args.freeze,
        crop_size=args.crop_size,
    )
    if dist.get_world_size() > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
    model = model.cuda(local_rank)
    model = DDP(model, device_ids=[local_rank], output_device=local_rank)

    if is_main_process():
        print(f"backbone: {args.backbone}")
        print(f"temporal_size: {args.temporal_size}")
        print(f"max_duration: {args.max_duration}")

    criterion = build_loss(args.loss)

    optimizer = build_optimizer(model, args)
    scheduler = build_scheduler(optimizer, args)

    if is_main_process():
        print(f"optimizer: {args.optimizer}")
        print(f"scheduler: {args.scheduler}")

    train_dataset = build_dataset(
        args.dataset,
        split="train",
        temporal_size=args.temporal_size,
        max_duration=args.max_duration,
        transform=transform,
        crop_size=args.crop_size,
    )
    val_dataset = build_dataset(
        args.dataset,
        split="test",
        temporal_size=args.temporal_size,
        max_duration=args.max_duration,
        transform=transform,
        crop_size=args.crop_size,
    )

    if args.debug:
        train_dataset = sub_dataset(train_dataset)
        val_dataset = sub_dataset(val_dataset)

    if is_main_process():
        print(f"train_dataset: {args.dataset}, num samples: {len(train_dataset)}")
        print(f"val_dataset:   {args.dataset}, num samples: {len(val_dataset)}")

    train_sampler = DistributedSampler(train_dataset, shuffle=True)
    test_sampler = DistributedSampler(val_dataset, shuffle=False)

    loader_kwargs = dict(
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, sampler=test_sampler, **loader_kwargs
    )

    best_auc = best_acc = best_ap = best_ar = 0.0
    best_epoch = None
    begin_epoch = 0

    if args.resume:
        if not os.path.isfile(args.resume):
            raise FileNotFoundError(f"Resume checkpoint not found: {args.resume}")
        ckpt = torch.load(args.resume, map_location=f"cuda:{local_rank}")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        best_auc = ckpt.get("best_auc", 0.0)
        best_acc = ckpt.get("best_acc", 0.0)
        best_ap = ckpt.get("best_ap", 0.0)
        best_ar = ckpt.get("best_ar", 0.0)
        begin_epoch = ckpt.get("epoch", -1) + 1
        if os.path.isfile(best_path):
            best_epoch = ckpt.get("best_epoch", ckpt.get("epoch"))
        if is_main_process():
            print(f"Resumed from: {args.resume}, start epoch: {begin_epoch}")

    scaler = torch.amp.GradScaler("cuda") if args.amp else None
    if is_main_process():
        print(f"Enable AMP: {args.amp}")

    for epoch in tqdm(
        range(begin_epoch, args.epochs),
        desc=args.project,
        disable=not is_main_process(),
    ):

        if epoch > 10 and hasattr(model.module, "freeze") and model.module.freeze:
            if is_main_process():
                print(">>> Unfreeze backbone")
            model.module.freeze = False
            for p in model.module.backbone.parameters():
                p.requires_grad = True

        lr = optimizer.param_groups[0]["lr"]
        if is_main_process():
            log.scalar("epoch_lr", "train", lr, epoch)

        train_loss, train_sub, train_acc, train_auc, train_ap, train_ar = run_one_epoch(
            epoch,
            model,
            train_loader,
            "Train",
            criterion,
            args.amp,
            scaler,
            log,
            optimizer,
        )
        val_loss, val_sub, val_acc, val_auc, val_ap, val_ar = run_one_epoch(
            epoch,
            model,
            val_loader,
            "Test",
            criterion,
            args.amp,
            scaler,
            log,
        )

        if scheduler is not None:
            scheduler.step(val_auc) if args.scheduler == "plateau" else scheduler.step()

        if is_main_process():
            is_best = best_epoch is None or val_ap["AP@0.5"] > best_ap
            if is_best:
                best_auc = val_auc
                best_acc = val_acc
                best_ap = val_ap["AP@0.5"]
                best_ar = val_ar["AR@50"]
                best_epoch = epoch
            if is_best or (epoch % 5 == 0 and epoch > 0):
                checkpoint = {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "best_auc": best_auc,
                    "best_acc": best_acc,
                    "best_ap": best_ap,
                    "best_ar": best_ar,
                    "best_epoch": best_epoch,
                }
                if is_best:
                    torch.save(checkpoint, best_path)
                if epoch % 5 == 0 and epoch > 0:
                    torch.save(
                        checkpoint, os.path.join(save_dir, "latest_model.pth")
                    )

            log.scalar("epoch_loss", "train", train_loss, epoch)
            log.scalar("epoch_loss", "val", val_loss, epoch)
            log.scalar("epoch_acc", "train", train_acc, epoch)
            log.scalar("epoch_acc", "val", val_acc, epoch)
            log.scalar("epoch_auc", "train", train_auc, epoch)
            log.scalar("epoch_auc", "val", val_auc, epoch)

            for k, v in train_sub.items():
                log.scalar(f"epoch_{k}", "train", v, epoch)
            for k, v in val_sub.items():
                log.scalar(f"epoch_{k}", "val", v, epoch)

            for k, v in train_ap.items():
                log.scalar(k, "train", v, epoch)
            for k, v in train_ar.items():
                log.scalar(k, "train", v, epoch)
            for k, v in val_ap.items():
                log.scalar(k, "val", v, epoch)
            for k, v in val_ar.items():
                log.scalar(k, "val", v, epoch)

            train_sub_str = " ".join(f"{k}: {v:.4f}" for k, v in train_sub.items())
            val_sub_str = " ".join(f"{k}: {v:.4f}" for k, v in val_sub.items())
            tqdm.write(
                f"Epoch [{epoch}/{args.epochs}] "
                f"Train Loss: {train_loss:.4f} ({train_sub_str}) "
                f"Acc: {train_acc:.2f} AUC: {train_auc:.2f} | "
                f"Val Loss: {val_loss:.4f} ({val_sub_str}) "
                f"Acc: {val_acc:.2f} AUC: {val_auc:.2f} | "
                f"Train AP: {train_ap['AP@0.5']:.2f} AR: {train_ar['AR@50']:.2f} | "
                f"Val AP: {val_ap['AP@0.5']:.2f} AR: {val_ar['AR@50']:.2f} | "
                f"Best AP: {best_ap:.2f} AR: {best_ar:.2f} Epoch: {best_epoch}"
            )

    dist.barrier()
    ckpt = torch.load(
        best_path,
        map_location=f"cuda:{local_rank}",
        weights_only=True,
    )
    model.load_state_dict(ckpt["model_state_dict"])

    if is_main_process():
        print(f"Loaded: {best_path}")
        print(
            f"Best Epoch: {ckpt['epoch']} "
            f"Best Acc: {ckpt['best_acc']:.2f} Best AUC: {ckpt['best_auc']:.2f} "
            f"Best AP: {ckpt['best_ap']:.2f} Best AR: {ckpt['best_ar']:.2f}"
        )

    frame_acc, frame_auc, video_acc, video_auc, ap_results, ar_results = test(
        model, val_loader, args.amp, save_dir, dataset=args.dataset
    )

    if is_main_process():
        print("\n===== TEST RESULT =====")
        print(f"Frame Acc: {frame_acc:.2f} Frame AUC: {frame_auc:.2f}")
        print(f"Video Acc: {video_acc:.2f} Video AUC: {video_auc:.2f}")
        print(f"{video_acc:.2f},{video_auc:.2f},{frame_acc:.2f},{frame_auc:.2f}")
        
        print(f"AP: {', '.join(f'{v:.2f}' for v in ap_results.values())}")
        print(f"AR: {', '.join(f'{v:.2f}' for v in ar_results.values())}")

    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str, default="REVERSE")
    parser.add_argument("--backbone", choices=BACKBONE_CROP_SIZES, default="ViViT")
    parser.add_argument("--crop_size", type=int)
    parser.add_argument(
        "--dataset",
        type=str,
        default="REVERSE",
        choices=["REVERSE"],
    )
    parser.add_argument("--loss", type=str, default="bmn")
    parser.add_argument("--output_dir", type=str, default="exps")
    parser.add_argument("--tag", type=str, default="")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--temporal_size", type=int, default=32)
    parser.add_argument("--max_duration", type=int, default=10)
    parser.add_argument("--optimizer", type=str, default="adamw")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--scheduler", type=str, default="cosine")
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--resume", type=str, default="")
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--clearml", action="store_true")
    args = parser.parse_args()

    main(args)
