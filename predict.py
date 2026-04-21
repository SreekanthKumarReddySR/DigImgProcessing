from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from dea_dehaze import DEANetLite
from dea_dehaze.utils import (
    ensure_dir,
    image_to_tensor,
    list_images,
    load_checkpoint,
    pad_to_multiple,
    pick_checkpoint,
    remove_padding,
    resolve_device,
    save_tensor_image,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run dehazing inference with resumable output saving.")
    parser.add_argument("--input_path", type=str, default="", help="Single image path.")
    parser.add_argument("--input_dir", type=str, default="", help="Folder of hazy images.")
    parser.add_argument("--experiment_dir", type=str, default="runs/dea_outdoor_quick")
    parser.add_argument("--checkpoint", type=str, default="", help="Optional .pt checkpoint path.")
    parser.add_argument("--output_dir", type=str, default="runs/dea_outdoor_quick/predictions")
    parser.add_argument("--base_channels", type=int, default=24)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--skip_existing", action="store_true", help="Skip files that already have predictions.")
    return parser.parse_args()


def collect_inputs(args: argparse.Namespace) -> list[Path]:
    if args.input_path:
        return [Path(args.input_path)]
    if args.input_dir:
        return list(list_images(args.input_dir))
    raise ValueError("Provide --input_path or --input_dir.")


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    checkpoint_path = Path(args.checkpoint) if args.checkpoint else pick_checkpoint(args.experiment_dir)
    output_dir = ensure_dir(args.output_dir)
    manifest_path = output_dir / "manifest.jsonl"

    model = DEANetLite(base_channels=args.base_channels).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()

    inputs = collect_inputs(args)
    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint step: {checkpoint.get('global_step', 'unknown')}")

    with torch.no_grad():
        for image_path in tqdm(inputs, desc="Predict"):
            output_path = output_dir / image_path.name
            if args.skip_existing and output_path.exists():
                continue

            image = Image.open(image_path).convert("RGB")
            tensor = image_to_tensor(image)
            padded, padding = pad_to_multiple(tensor, multiple=4)
            prediction = model(padded.unsqueeze(0).to(device)).squeeze(0).cpu()
            prediction = remove_padding(prediction, padding)
            save_tensor_image(prediction, output_path)

            with manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "input": str(image_path),
                            "output": str(output_path),
                            "checkpoint": str(checkpoint_path),
                        }
                    )
                    + "\n"
                )

    print(f"Saved predictions to: {output_dir}")


if __name__ == "__main__":
    main()
