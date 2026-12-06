from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class LandCoverDataset(Dataset):

    def __init__(self, dataset_dir, split_file):

        self.dataset_dir = Path(dataset_dir)
        self.image_dir = self.dataset_dir / "output"

        split_path = self.dataset_dir / split_file

        # Read all patch IDs from train.txt, val.txt or test.txt
        self.patch_ids = [
            line.strip()
            for line in split_path.read_text().splitlines()
            if line.strip()
        ]

        # Check that image and mask files exist
        for patch_id in self.patch_ids:
            image_path = self.image_dir / f"{patch_id}.jpg"
            mask_path = self.image_dir / f"{patch_id}_m.png"

            if not image_path.exists():
                raise FileNotFoundError(image_path)

            if not mask_path.exists():
                raise FileNotFoundError(mask_path)

    def __len__(self):
        return len(self.patch_ids)

    def __getitem__(self, index):

        patch_id = self.patch_ids[index]

        image_path = self.image_dir / f"{patch_id}.jpg"
        mask_path = self.image_dir / f"{patch_id}_m.png"

        # Load satellite image
        image = Image.open(image_path).convert("RGB")
        image_array = np.array(image, dtype=np.float32) / 255.0

        # Convert image to tensor: HWC -> CHW
        image_tensor = torch.from_numpy(image_array)
        image_tensor = image_tensor.permute(2, 0, 1)

        # Load mask and preserve integer class IDs
        mask_array = np.array(
            Image.open(mask_path).convert("RGB")
        )[:, :, 0]

        mask_tensor = torch.from_numpy(
            mask_array.astype(np.int64)
        )

        return image_tensor, mask_tensor
