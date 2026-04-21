from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset


VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass(frozen=True)
class PairRecord:
    sample_id: str
    hazy_path: Path
    clear_path: Path


def _list_images(folder: Path) -> List[Path]:
    return sorted(
        [path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS]
    )


def build_pairs(data_root: str | Path) -> List[PairRecord]:
    data_root = Path(data_root)
    clear_dir = data_root / "clear"
    hazy_dir = data_root / "hazy"

    if not clear_dir.exists() or not hazy_dir.exists():
        raise FileNotFoundError(
            f"Expected '{clear_dir}' and '{hazy_dir}' to exist."
        )

    clear_lookup = {path.stem: path for path in _list_images(clear_dir)}
    pairs: List[PairRecord] = []

    for hazy_path in _list_images(hazy_dir):
        sample_id = hazy_path.stem.split("_")[0]
        clear_path = clear_lookup.get(sample_id)
        if clear_path is None:
            continue
        pairs.append(PairRecord(sample_id=sample_id, hazy_path=hazy_path, clear_path=clear_path))

    if not pairs:
        raise RuntimeError(f"No matched hazy/clear pairs were found in '{data_root}'.")

    return pairs


def split_pairs(
    pairs: Sequence[PairRecord],
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[PairRecord], List[PairRecord]]:
    grouped: Dict[str, List[PairRecord]] = {}
    for pair in pairs:
        grouped.setdefault(pair.sample_id, []).append(pair)

    sample_ids = list(grouped.keys())
    rng = random.Random(seed)
    rng.shuffle(sample_ids)

    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")

    val_count = max(1, int(len(sample_ids) * val_ratio))
    val_ids = set(sample_ids[:val_count])

    train_pairs = [pair for sample_id, items in grouped.items() if sample_id not in val_ids for pair in items]
    val_pairs = [pair for sample_id, items in grouped.items() if sample_id in val_ids for pair in items]

    train_pairs = sorted(train_pairs, key=lambda item: item.hazy_path.name)
    val_pairs = sorted(val_pairs, key=lambda item: item.hazy_path.name)
    return train_pairs, val_pairs


def _fit_image(image: Image.Image, size: int, centering: Tuple[float, float]) -> Image.Image:
    return ImageOps.fit(image, (size, size), method=Image.BICUBIC, centering=centering)


def _image_to_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    if array.ndim == 2:
        array = np.stack([array] * 3, axis=-1)
    array = array.transpose(2, 0, 1)
    return torch.from_numpy(array)


class OutdoorDehazeDataset(Dataset):
    def __init__(
        self,
        pairs: Iterable[PairRecord],
        image_size: int = 256,
        train: bool = True,
    ) -> None:
        self.pairs = list(pairs)
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        pair = self.pairs[index]
        hazy = Image.open(pair.hazy_path).convert("RGB")
        clear = Image.open(pair.clear_path).convert("RGB")

        if self.train:
            centering = (random.random(), random.random())
        else:
            centering = (0.5, 0.5)

        hazy = _fit_image(hazy, self.image_size, centering)
        clear = _fit_image(clear, self.image_size, centering)

        if self.train and random.random() < 0.5:
            hazy = hazy.transpose(Image.FLIP_LEFT_RIGHT)
            clear = clear.transpose(Image.FLIP_LEFT_RIGHT)

        return {
            "id": pair.hazy_path.stem,
            "hazy": _image_to_tensor(hazy),
            "clear": _image_to_tensor(clear),
            "hazy_path": str(pair.hazy_path),
            "clear_path": str(pair.clear_path),
        }
