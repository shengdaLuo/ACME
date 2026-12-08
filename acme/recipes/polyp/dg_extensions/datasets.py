import random
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter, InterpolationMode
import torchvision.transforms.functional as TF


def _resize_image(image, size):
    return TF.to_tensor(TF.resize(image, [size, size], InterpolationMode.BILINEAR))


def _resize_mask(mask, size):
    resized = TF.resize(mask, [size, size], InterpolationMode.NEAREST)
    return torch.from_numpy((np.asarray(resized) > 0).astype(np.int64))


def _geometry(image, mask):
    if random.random() < 0.5:
        image, mask = TF.hflip(image), TF.hflip(mask)
    if random.random() < 0.5:
        image, mask = TF.vflip(image), TF.vflip(mask)
    angle = random.uniform(-180.0, 180.0)
    image = TF.rotate(image, angle, InterpolationMode.BILINEAR, fill=0)
    mask = TF.rotate(mask, angle, InterpolationMode.NEAREST, fill=0)
    return image, mask


def _appearance(image, rgb):
    if rgb:
        image = ColorJitter(0.5, 0.5, 0.5, 0.05)(image)
    else:
        image = ColorJitter(0.5, 0.5)(image)
    if random.random() < 0.2:
        image = ImageOps.autocontrast(image)
    if not rgb and random.random() < 0.2:
        image = ImageOps.equalize(image)
    sigma = random.uniform(0.1, 2.0)
    return image.filter(ImageFilter.GaussianBlur(radius=sigma))


class PolypDataset(Dataset):
    def __init__(self, root, stage, image_size=256, domain=None):
        self.root = Path(root)
        self.stage = stage
        self.image_size = image_size
        if stage == "train":
            groups = [(self.root / "TrainDataset" / "image",
                       self.root / "TrainDataset" / "masks")]
        elif stage == "val":
            groups = []
            for name in ("Kvasir", "CVC-ClinicDB"):
                base = self.root / "TestDataset" / name
                groups.append((base / "images", base / "masks"))
        elif stage == "test" and domain:
            base = self.root / "TestDataset" / domain
            groups = [(base / "images", base / "masks")]
        else:
            raise ValueError("invalid Polyp stage/domain")

        self.samples = []
        for image_dir, mask_dir in groups:
            masks = {p.stem: p for p in mask_dir.iterdir() if p.is_file()}
            for image_path in sorted(p for p in image_dir.iterdir() if p.is_file()):
                if image_path.stem not in masks:
                    raise RuntimeError("missing mask for {}".format(image_path))
                self.samples.append((image_path, masks[image_path.stem]))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, mask_path = self.samples[index]
        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")
        if self.stage == "train":
            image, mask = _geometry(image, mask)
            source = _resize_image(image, self.image_size)
            augmented = _resize_image(_appearance(image.copy(), rgb=True), self.image_size)
            label = _resize_mask(mask, self.image_size)
            return source, label.unsqueeze(0).float(), augmented, str(image_path)
        return (_resize_image(image, self.image_size),
                _resize_mask(mask, self.image_size).unsqueeze(0).float(),
                str(image_path))


def prostate_split(root, seed=2025):
    root = Path(root)
    images = sorted(
        p for p in (root / "RUNMC").glob("*.nii.gz")
        if "segmentation" not in p.name.lower()
    )
    rng = random.Random(seed)
    rng.shuffle(images)
    return {
        "train": [p.name for p in images[:21]],
        "val": [p.name for p in images[21:24]],
        "source_test": [p.name for p in images[24:]],
    }


def _mask_path(image_path):
    candidates = {
        p.name.lower(): p for p in image_path.parent.glob("*.nii.gz")
        if "segmentation" in p.name.lower()
    }
    key = image_path.name.lower().replace(".nii.gz", "_segmentation.nii.gz")
    if key not in candidates:
        raise RuntimeError("missing segmentation for {}".format(image_path))
    return candidates[key]


def normalize_prostate_volume(array):
    array = array.astype(np.float32)
    foreground = array[array != 0]
    values = foreground if foreground.size else array.reshape(-1)
    low, high = np.percentile(values, [0.2, 99.8])
    array = np.clip(array, low, high)
    if high > low:
        array = (array - low) / (high - low)
    else:
        array = np.zeros_like(array)
    return array.astype(np.float32)


def load_prostate_case(image_path):
    image_itk = sitk.ReadImage(str(image_path))
    mask_itk = sitk.ReadImage(str(_mask_path(Path(image_path))))
    image = normalize_prostate_volume(sitk.GetArrayFromImage(image_itk))
    mask = (sitk.GetArrayFromImage(mask_itk) > 0).astype(np.uint8)
    if image.shape != mask.shape:
        raise RuntimeError("shape mismatch for {}".format(image_path))
    spacing_zyx = tuple(reversed(image_itk.GetSpacing()))
    return image, mask, spacing_zyx


class ProstateSliceDataset(Dataset):
    def __init__(self, root, stage, image_size=256, seed=2025):
        self.root = Path(root)
        self.stage = stage
        self.image_size = image_size
        split = prostate_split(root, seed)
        if stage not in ("train", "val"):
            raise ValueError("ProstateSliceDataset supports train/val")
        self.cases = split[stage]
        self.volumes = []
        self.samples = []
        for case_index, name in enumerate(self.cases):
            image, mask, _ = load_prostate_case(self.root / "RUNMC" / name)
            self.volumes.append((image, mask, name))
            for z in range(image.shape[0]):
                if mask[z].any():
                    self.samples.append((case_index, z))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        case_index, z = self.samples[index]
        image, mask, name = self.volumes[case_index]
        image_pil = Image.fromarray(np.uint8(np.clip(image[z], 0, 1) * 255), mode="L")
        mask_pil = Image.fromarray(np.uint8(mask[z] * 255), mode="L")
        if self.stage == "train":
            image_pil, mask_pil = _geometry(image_pil, mask_pil)
            source = _resize_image(image_pil, self.image_size)
            augmented = _resize_image(_appearance(image_pil.copy(), rgb=False), self.image_size)
            label = _resize_mask(mask_pil, self.image_size)
            return source, label.unsqueeze(0).float(), augmented, "{}:{}".format(name, z)
        return (_resize_image(image_pil, self.image_size),
                _resize_mask(mask_pil, self.image_size).unsqueeze(0).float(),
                "{}:{}".format(name, z))


def build_datasets(task, root, image_size, seed):
    if task == "polyp":
        return (PolypDataset(root, "train", image_size),
                PolypDataset(root, "val", image_size))
    if task == "prostate":
        return (ProstateSliceDataset(root, "train", image_size, seed),
                ProstateSliceDataset(root, "val", image_size, seed))
    raise ValueError("unknown task {}".format(task))
