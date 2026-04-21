from __future__ import annotations

import argparse
import signal
import time
from pathlib import Path
from typing import Dict

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from dea_dehaze import DEANetLite, OutdoorDehazeDataset, build_pairs, split_pairs
from dea_dehaze.utils import (
    append_metrics_row,
    composite_loss,
    count_parameters,
    ensure_dir,
    load_checkpoint,
    psnr,
    resolve_device,
    save_checkpoint,
    save_json,
    save_tensor_image,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a lightweight DEA-Net style image dehazing model.")
    parser.add_argument("--data_root", type=str, default="outdoor", help="Folder that contains 'clear/' and 'hazy/'.")
    parser.add_argument("--output_dir", type=str, default="runs/dea_outdoor_quick", help="Experiment output folder.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--image_size", type=int, default=256)
    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--save_every_steps", type=int, default=200)
    parser.add_argument("--sample_count", type=int, default=4)
    parser.add_argument("--max_train_pairs", type=int, default=0, help="Use >0 to cap train pairs for faster experiments.")
    parser.add_argument("--max_val_pairs", type=int, default=0, help="Use >0 to cap val pairs for faster experiments.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true", help="Resume from output_dir/checkpoints/latest.pt if present.")
    return parser.parse_args()


def evaluate(model: DEANetLite, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_psnr = 0.0
    batches = 0

    with torch.no_grad():
        for batch in loader:
            hazy = batch["hazy"].to(device)
            clear = batch["clear"].to(device)
            prediction = model(hazy)
            loss, _ = composite_loss(prediction, clear)
            total_loss += float(loss.detach().cpu())
            total_psnr += float(psnr(prediction, clear).detach().cpu())
            batches += 1

    if batches == 0:
        return {"val_loss": 0.0, "val_psnr": 0.0}
    return {"val_loss": total_loss / batches, "val_psnr": total_psnr / batches}


def save_samples(model: DEANetLite, loader: DataLoader, device: torch.device, output_dir: Path, epoch: int, limit: int) -> None:
    sample_dir = ensure_dir(output_dir / "samples" / f"epoch_{epoch:03d}")
    model.eval()

    saved = 0
    with torch.no_grad():
        for batch in loader:
            hazy = batch["hazy"].to(device)
            prediction = model(hazy).cpu()
            clear = batch["clear"]
            for idx in range(prediction.shape[0]):
                stem = batch["id"][idx]
                save_tensor_image(hazy[idx].cpu(), sample_dir / f"{stem}_input.png")
                save_tensor_image(prediction[idx], sample_dir / f"{stem}_pred.png")
                save_tensor_image(clear[idx], sample_dir / f"{stem}_target.png")
                saved += 1
                if saved >= limit:
                    return


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = resolve_device(args.device)
    experiment_dir = Path(args.output_dir)
    checkpoints_dir = ensure_dir(experiment_dir / "checkpoints")

    pairs = build_pairs(args.data_root)
    train_pairs, val_pairs = split_pairs(pairs, val_ratio=args.val_ratio, seed=args.seed)

    if args.max_train_pairs > 0:
        train_pairs = train_pairs[: args.max_train_pairs]
    if args.max_val_pairs > 0:
        val_pairs = val_pairs[: args.max_val_pairs]

    train_dataset = OutdoorDehazeDataset(train_pairs, image_size=args.image_size, train=True)
    val_dataset = OutdoorDehazeDataset(val_pairs, image_size=args.image_size, train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=max(1, args.batch_size // 2),
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = DEANetLite(base_channels=args.base_channels).to(device)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.1)

    config = vars(args).copy()
    config.update(
        {
            "train_pairs": len(train_pairs),
            "val_pairs": len(val_pairs),
            "device": str(device),
            "parameter_count": count_parameters(model),
        }
    )
    save_json(experiment_dir / "config.json", config)

    start_epoch = 1
    current_epoch = 0
    global_step = 0
    best_psnr = 0.0

    latest_checkpoint = checkpoints_dir / "latest.pt"
    if args.resume and latest_checkpoint.exists():
        checkpoint = load_checkpoint(latest_checkpoint, model, optimizer, scheduler, map_location=device)
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_psnr = float(checkpoint.get("best_psnr", 0.0))

    stop_requested = {"value": False}

    def _request_stop(signum, _frame) -> None:
        stop_requested["value"] = True
        print(f"\nReceived signal {signum}. A safe checkpoint will be written after the current batch.")

    signal.signal(signal.SIGINT, _request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _request_stop)

    print(f"Device: {device}")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Val pairs: {len(val_pairs)}")
    print(f"Trainable parameters: {count_parameters(model):,}")

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            current_epoch = epoch
            model.train()
            epoch_start = time.time()
            running_loss = 0.0
            batch_count = 0

            progress = tqdm(train_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=True)
            for batch in progress:
                hazy = batch["hazy"].to(device)
                clear = batch["clear"].to(device)

                optimizer.zero_grad(set_to_none=True)
                prediction = model(hazy)
                loss, loss_parts = composite_loss(prediction, clear)
                loss.backward()
                optimizer.step()

                running_loss += float(loss.detach().cpu())
                batch_count += 1
                global_step += 1

                progress.set_postfix(
                    loss=f"{loss_parts['loss_total']:.4f}",
                    l1=f"{loss_parts['loss_l1']:.4f}",
                    edge=f"{loss_parts['loss_edge']:.4f}",
                )

                if global_step % args.save_every_steps == 0:
                    save_checkpoint(
                        latest_checkpoint,
                        model,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        best_psnr=best_psnr,
                        config=config,
                    )

                if stop_requested["value"]:
                    save_checkpoint(
                        checkpoints_dir / "interrupt.pt",
                        model,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        best_psnr=best_psnr,
                        config=config,
                    )
                    save_checkpoint(
                        latest_checkpoint,
                        model,
                        optimizer,
                        scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        best_psnr=best_psnr,
                        config=config,
                    )
                    save_json(
                        experiment_dir / "train_state.json",
                        {
                            "status": "stopped",
                            "last_finished_epoch": max(epoch - 1, 0),
                            "global_step": global_step,
                            "best_psnr": best_psnr,
                            "latest_checkpoint": str(latest_checkpoint),
                            "best_checkpoint": str(checkpoints_dir / "best.pt"),
                            "interrupt_checkpoint": str(checkpoints_dir / "interrupt.pt"),
                        },
                    )
                    print("Training stopped safely. Use --resume to continue from latest.pt.")
                    return

            scheduler.step()
            train_loss = running_loss / max(batch_count, 1)
            metrics = evaluate(model, val_loader, device)
            epoch_seconds = time.time() - epoch_start
            save_checkpoint(
                checkpoints_dir / f"epoch_{epoch:03d}.pt",
                model,
                optimizer,
                scheduler,
                epoch=epoch,
                global_step=global_step,
                best_psnr=best_psnr,
                config=config,
            )

            if metrics["val_psnr"] >= best_psnr:
                best_psnr = metrics["val_psnr"]
                save_checkpoint(
                    checkpoints_dir / "best.pt",
                    model,
                    optimizer,
                    scheduler,
                    epoch=epoch,
                    global_step=global_step,
                    best_psnr=best_psnr,
                    config=config,
                )

            save_checkpoint(
                latest_checkpoint,
                model,
                optimizer,
                scheduler,
                epoch=epoch,
                global_step=global_step,
                best_psnr=best_psnr,
                config=config,
            )

            append_metrics_row(
                experiment_dir / "metrics.csv",
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 6),
                    "val_loss": round(metrics["val_loss"], 6),
                    "val_psnr": round(metrics["val_psnr"], 4),
                    "best_psnr": round(best_psnr, 4),
                    "lr": optimizer.param_groups[0]["lr"],
                    "seconds": round(epoch_seconds, 2),
                    "global_step": global_step,
                },
            )

            save_json(
                experiment_dir / "train_state.json",
                {
                    "status": "running",
                    "last_finished_epoch": epoch,
                    "global_step": global_step,
                    "best_psnr": best_psnr,
                    "latest_checkpoint": str(latest_checkpoint),
                    "best_checkpoint": str(checkpoints_dir / "best.pt"),
                },
            )

            save_samples(model, val_loader, device, experiment_dir, epoch, args.sample_count)
            print(
                f"Epoch {epoch}: train_loss={train_loss:.4f}, "
                f"val_loss={metrics['val_loss']:.4f}, val_psnr={metrics['val_psnr']:.2f}, "
                f"best_psnr={best_psnr:.2f}"
            )

        save_json(
            experiment_dir / "train_state.json",
            {
                "status": "finished",
                "last_finished_epoch": args.epochs,
                "global_step": global_step,
                "best_psnr": best_psnr,
                "latest_checkpoint": str(latest_checkpoint),
                "best_checkpoint": str(checkpoints_dir / "best.pt"),
            },
        )
        print("Training finished successfully.")
    except KeyboardInterrupt:
        save_checkpoint(
            checkpoints_dir / "interrupt.pt",
            model,
            optimizer,
            scheduler,
            epoch=max(current_epoch, start_epoch, 1),
            global_step=global_step,
            best_psnr=best_psnr,
            config=config,
        )
        save_checkpoint(
            latest_checkpoint,
            model,
            optimizer,
            scheduler,
            epoch=max(current_epoch, start_epoch, 1),
            global_step=global_step,
            best_psnr=best_psnr,
            config=config,
        )
        save_json(
            experiment_dir / "train_state.json",
            {
                "status": "stopped",
                "last_finished_epoch": max(current_epoch - 1, 0),
                "global_step": global_step,
                "best_psnr": best_psnr,
                "latest_checkpoint": str(latest_checkpoint),
                "best_checkpoint": str(checkpoints_dir / "best.pt"),
                "interrupt_checkpoint": str(checkpoints_dir / "interrupt.pt"),
            },
        )
        print("Keyboard interrupt handled. Checkpoints were saved safely.")


if __name__ == "__main__":
    main()
