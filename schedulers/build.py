import torch


def build_scheduler(optimizer, args):
    if args.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    elif args.scheduler == "cosine_warmup":
        from torch.optim.lr_scheduler import LinearLR, SequentialLR

        warmup = LinearLR(optimizer, start_factor=0.1, total_iters=args.warmup_epochs)

        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs - args.warmup_epochs
        )

        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[args.warmup_epochs],
        )

    elif args.scheduler == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, threshold=1e-4, min_lr=1e-6
        )

    else:
        raise ValueError(f"Unsupported scheduler: {args.scheduler}")
