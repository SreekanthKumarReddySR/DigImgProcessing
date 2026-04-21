from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from dea_dehaze import DEANetLite
from dea_dehaze.utils import (
    ensure_dir,
    image_to_tensor,
    load_checkpoint,
    pad_to_multiple,
    pick_checkpoint,
    psnr,
    remove_padding,
    resolve_device,
    tensor_to_image,
)

# Edit these values when you want to test a different model or image.
EXPERIMENT_DIR = Path("runs/dea_outdoor_quick")
CHECKPOINT_PATH = EXPERIMENT_DIR / "checkpoints" / "latest.pt"
INPUT_IMAGE_PATH = Path(r"D:\Projects\Dip-project\outdoor\hazy\1953_0.8_0.2.jpg")
OUTPUT_IMAGE_PATH = EXPERIMENT_DIR / "visualizations" / "input_comparison_3.jpg"
BASE_CHANNELS = 24
DEVICE = "auto"
CLEAR_DIR = Path("outdoor/clear")


def build_output_path(input_path: Path) -> Path:
    if OUTPUT_IMAGE_PATH:
        return Path(OUTPUT_IMAGE_PATH)
    output_dir = ensure_dir(EXPERIMENT_DIR / "visualizations")
    return output_dir / f"{input_path.stem}_comparison3.jpg"


def infer_single_image(model: DEANetLite, image_path: Path, device: torch.device) -> tuple[Image.Image, Image.Image]:
    input_image = Image.open(image_path).convert("RGB")
    input_tensor = image_to_tensor(input_image)
    padded, padding = pad_to_multiple(input_tensor, multiple=4)

    with torch.no_grad():
        output_tensor = model(padded.unsqueeze(0).to(device)).squeeze(0).cpu()

    output_tensor = remove_padding(output_tensor, padding)
    output_image = tensor_to_image(output_tensor)
    return input_image, output_image


def find_clear_image(input_path: Path) -> Path | None:
    sample_id = input_path.stem.split("_")[0]
    candidate_paths = [
        input_path.parent.parent / "clear" / f"{sample_id}.png",
        input_path.parent.parent / "clear" / f"{sample_id}.jpg",
        input_path.parent.parent / "clear" / f"{sample_id}.jpeg",
        CLEAR_DIR / f"{sample_id}.png",
        CLEAR_DIR / f"{sample_id}.jpg",
        CLEAR_DIR / f"{sample_id}.jpeg",
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate
    return None


def calculate_ssim(prediction: torch.Tensor, target: torch.Tensor) -> float:
    prediction = prediction.unsqueeze(0)
    target = target.unsqueeze(0)

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    mu_x = F.avg_pool2d(prediction, kernel_size=3, stride=1, padding=1)
    mu_y = F.avg_pool2d(target, kernel_size=3, stride=1, padding=1)

    mu_x_sq = mu_x * mu_x
    mu_y_sq = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x_sq = F.avg_pool2d(prediction * prediction, kernel_size=3, stride=1, padding=1) - mu_x_sq
    sigma_y_sq = F.avg_pool2d(target * target, kernel_size=3, stride=1, padding=1) - mu_y_sq
    sigma_xy = F.avg_pool2d(prediction * target, kernel_size=3, stride=1, padding=1) - mu_xy

    numerator = (2 * mu_xy + c1) * (2 * sigma_xy + c2)
    denominator = (mu_x_sq + mu_y_sq + c1) * (sigma_x_sq + sigma_y_sq + c2)
    ssim_map = numerator / (denominator + 1e-8)
    return float(ssim_map.mean().item())


def evaluate_against_clear(output_image: Image.Image, clear_path: Path) -> tuple[float, float]:
    clear_image = Image.open(clear_path).convert("RGB")
    if clear_image.size != output_image.size:
        clear_image = clear_image.resize(output_image.size, Image.BICUBIC)

    output_tensor = image_to_tensor(output_image)
    clear_tensor = image_to_tensor(clear_image)

    output_batch = output_tensor.unsqueeze(0)
    clear_batch = clear_tensor.unsqueeze(0)
    psnr_value = float(psnr(output_batch, clear_batch).item())
    ssim_value = calculate_ssim(output_tensor, clear_tensor)
    return psnr_value, ssim_value


def _text_box(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> tuple[int, int, int, int]:
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    return left, top, right, bottom


def make_comparison_image(
    input_image: Image.Image,
    output_image: Image.Image,
    clear_path: Path | None,
    psnr_value: float | None,
    ssim_value: float | None,
) -> Image.Image:
    gap = 24
    padding = 24
    title_height = 52
    footer_height = 76 if clear_path is not None else 24
    background = (245, 246, 248)
    panel_bg = (255, 255, 255)
    text_color = (25, 25, 25)
    border_color = (214, 217, 223)

    font = ImageFont.load_default()

    width = input_image.width + output_image.width + gap + padding * 2
    height = max(input_image.height, output_image.height) + title_height + footer_height + padding * 2
    canvas = Image.new("RGB", (width, height), background)
    draw = ImageDraw.Draw(canvas)

    left_x = padding
    right_x = padding + input_image.width + gap
    image_y = padding + title_height

    left_panel = (left_x - 1, image_y - 1, left_x + input_image.width, image_y + input_image.height)
    right_panel = (right_x - 1, image_y - 1, right_x + output_image.width, image_y + output_image.height)
    draw.rectangle(left_panel, fill=panel_bg, outline=border_color, width=1)
    draw.rectangle(right_panel, fill=panel_bg, outline=border_color, width=1)

    canvas.paste(input_image, (left_x, image_y))
    canvas.paste(output_image, (right_x, image_y))

    left_label = "Input Hazy"
    right_label = "Dehazed Output"
    left_box = _text_box(draw, (0, 0), left_label, font)
    right_box = _text_box(draw, (0, 0), right_label, font)

    left_text_x = left_x + (input_image.width - (left_box[2] - left_box[0])) // 2
    right_text_x = right_x + (output_image.width - (right_box[2] - right_box[0])) // 2
    text_y = padding + 16

    draw.text((left_text_x, text_y), left_label, fill=text_color, font=font)
    draw.text((right_text_x, text_y), right_label, fill=text_color, font=font)

    if clear_path is not None and psnr_value is not None and ssim_value is not None:
        footer_text = (
            f"Ground Truth: {clear_path.name}    "
            f"PSNR: {psnr_value:.2f} dB    "
            f"SSIM: {ssim_value:.4f}"
        )
        footer_box = _text_box(draw, (0, 0), footer_text, font)
        footer_x = (width - (footer_box[2] - footer_box[0])) // 2
        footer_y = image_y + max(input_image.height, output_image.height) + 24
        draw.text((footer_x, footer_y), footer_text, fill=text_color, font=font)

    return canvas


def main() -> None:
    device = resolve_device(DEVICE)

    input_path = Path(INPUT_IMAGE_PATH)
    if not input_path.exists():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    checkpoint_path = Path(CHECKPOINT_PATH) if CHECKPOINT_PATH else pick_checkpoint(EXPERIMENT_DIR)
    output_path = build_output_path(input_path)
    ensure_dir(output_path.parent)

    model = DEANetLite(base_channels=BASE_CHANNELS).to(device)
    checkpoint = load_checkpoint(checkpoint_path, model, map_location=device)
    model.eval()

    input_image, output_image = infer_single_image(model, input_path, device)
    clear_path = find_clear_image(input_path)
    psnr_value = None
    ssim_value = None
    if clear_path is not None:
        psnr_value, ssim_value = evaluate_against_clear(output_image, clear_path)

    comparison = make_comparison_image(input_image, output_image, clear_path, psnr_value, ssim_value)
    comparison.save(output_path)

    print(f"Using checkpoint: {checkpoint_path}")
    print(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
    print(f"Checkpoint step: {checkpoint.get('global_step', 'unknown')}")
    if clear_path is not None and psnr_value is not None and ssim_value is not None:
        print(f"Ground-truth clear image: {clear_path}")
        print(f"PSNR: {psnr_value:.2f} dB")
        print(f"SSIM: {ssim_value:.4f}")
    else:
        print("Clear ground-truth image not found, so PSNR/SSIM were not computed.")
    print(f"Saved comparison image: {output_path}")


if __name__ == "__main__":
    main()
