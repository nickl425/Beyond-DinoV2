import torch
from torchvision import transforms
from PIL import Image, ImageFilter
import numpy as np
import random
from aqqua_transforms.foregroundResizeCrop import RandomResizedCropForeground
from torchvision.transforms.functional import to_pil_image

class PILRandomGaussianBlur(object):
    """
    Apply Gaussian Blur to the PIL image.
    """
    def __init__(self, p=0.5, radius_min=0.1, radius_max=2.):
        self.prob = p
        self.radius_min = radius_min
        self.radius_max = radius_max

    def __call__(self, img):
        do_it = np.random.rand() <= self.prob
        if not do_it:
            return img

        return img.filter(
            ImageFilter.GaussianBlur(
                radius=random.uniform(self.radius_min, self.radius_max)
            )
        )

def get_color_distortion(s=1.0):
    # s is the strength of color distortion.
    color_jitter = transforms.ColorJitter(0.8*s, 0.8*s, 0.8*s, 0.2*s)
    rnd_color_jitter = transforms.RandomApply([color_jitter], p=0.8)
    rnd_gray = transforms.RandomGrayscale(p=0.2)
    color_distort = transforms.Compose([rnd_color_jitter, rnd_gray])
    return color_distort

# --- The New Transform Class ---

class MultiCropTransform2:
    """
    Applies the SwAV multi-crop augmentation pipeline.
    Expects input as a PIL Image or Numpy Array (which it converts to PIL).
    Returns a list of Tensors.
    """
    def __init__(
        self,
        size_crops,
        nmb_crops,
        min_scale_crops,
        max_scale_crops,
    ):
        assert len(size_crops) == len(nmb_crops)
        assert len(min_scale_crops) == len(nmb_crops)
        assert len(max_scale_crops) == len(nmb_crops)

        color_transform = [get_color_distortion(), PILRandomGaussianBlur()]
        mean = [0.485, 0.456, 0.406]
        std = [0.228, 0.224, 0.225]
        
        self.trans = []
        for i in range(len(size_crops)):
            # randomresizedcrop = transforms.RandomResizedCrop(
            #     size_crops[i],
            #     scale=(min_scale_crops[i], max_scale_crops[i]),
            # )

            randomresizedcrop = RandomResizedCropForeground(
                size=size_crops[i],
                scale=(min_scale_crops[i], max_scale_crops[i]),
                ratio=(0.75, 1.33))

            # We create a specific pipeline for each crop type
            pipeline = transforms.Compose([
                randomresizedcrop,
                transforms.ToPILImage(),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.Compose(color_transform),
                transforms.Grayscale(num_output_channels=3),
                transforms.ToTensor(),
                # transforms.Normalize(mean=mean, std=std),
            ])
            # Add this pipeline N times (e.g., 2 times for global, 6 for local)
            self.trans.extend([pipeline] * nmb_crops[i])

    def __call__(self, img):
        # AqQua returns numpy arrays (blosc2 decompressed)
        # We must convert to PIL for torchvision transforms
        if isinstance(img, np.ndarray):
            img = Image.fromarray(img)
            
        # Apply all transforms to the same source image
        multi_crops = list(map(lambda trans: trans(img), self.trans))
        return multi_crops