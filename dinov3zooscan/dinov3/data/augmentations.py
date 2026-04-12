# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

import logging

import numpy as np
import torch
from torch import nn
from torchvision.transforms import v2
import torchvision.transforms.functional as TF
from PIL import Image


from dinov3.data.transforms import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD, GaussianBlur, make_normalize_transform

import math
import random
from typing import Optional, Sequence, Tuple, List

import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resized_crop, get_dimensions
from torchvision.transforms import RandomResizedCrop

import warnings

logger = logging.getLogger("dinov3")

class RandomResizedCropForeground(nn.Module):
    """
    Random resize crop focused on foreground regions detected via various mask methods.
    Selects a random foreground pixel and ensures the crop includes it.
    Attempts to find a crop in one try based on scale and ratio.
    If not possible, falls back to the largest possible crop centered on the
    foreground pixel respecting the chosen aspect ratio.
    Currently only supports Sobel filter for foreground detection.
    Designed for grayscale images.
    """
    def __init__(
        self,
        size: Sequence[int],
        scale: Tuple[float, float] = (0.08, 1.0),
        ratio: Tuple[float, float] = (3.0 / 4.0, 4.0 / 3.0),
        percentile: float = 50.0,
        interpolation: InterpolationMode = InterpolationMode.BILINEAR,
        antialias: Optional[bool] = False,
    ):
        super().__init__()
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        if not isinstance(scale, Sequence) or len(scale) != 2:
             raise ValueError("scale should be a sequence of length 2.")
        if not isinstance(ratio, Sequence) or len(ratio) != 2:
            raise ValueError("ratio should be a sequence of length 2.")
        if scale[0] > scale[1]:
            warnings.warn(f"scale range [{scale[0]}, {scale[1]}] is reversed.")
        if ratio[0] > ratio[1]:
            warnings.warn(f"ratio range [{ratio[0]}, {ratio[1]}] is reversed.")

        self.scale = scale
        self.ratio = ratio
        self.percentile = percentile
        self.interpolation = interpolation
        self.antialias = antialias

    def _sobel_mask(self, img: torch.Tensor) -> torch.Tensor:

        if img.ndim == 2:
            img = img.unsqueeze(0)
        if img.ndim == 3:
            img = img.unsqueeze(0)

        if not torch.is_floating_point(img):
             img = img.float()

        if img.shape[1] > 1: # kinda ugly but works for now
            img = img.mean(dim=1, keepdim=True)
        g_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=img.dtype, device=img.device)
        g_y = g_x.t()
        kernels = torch.stack([g_x, g_y]).unsqueeze(1) # 2x1x3x3 (out_channels, in_channels/groups, kH, kW)

        grad = F.conv2d(img, kernels, padding=1)
        mag = torch.sqrt(torch.sum(grad**2, dim=1))

        numel = mag.numel()
        k = int((1 - self.percentile / 100.0) * numel)
        k = max(1, min(k, numel))

        try:
            mag_flat = mag.flatten().float()
            thresh = mag_flat.kthvalue(k).values
        except RuntimeError as e:
            print(f"Warning: kthvalue failed ({e}). Falling back to quantile (potentially less precise).")

            thresh = torch.quantile(mag.float(), (1 - self.percentile / 100.0))

        mask = mag > thresh # (1, H, W)
        mask = mask.squeeze(0)
        return mask


    def _get_mask(self, img: torch.Tensor) -> torch.Tensor:
        # Convert PIL Image to tensor if necessary
        if isinstance(img, Image.Image):
            img = TF.pil_to_tensor(img)
        
        input_img = img if img.ndim >=3 else img.unsqueeze(0)

        mask = self._sobel_mask(input_img)

        mask = mask.float().unsqueeze(0).unsqueeze(0) # B C H W = 1 1 H W
        # Dilation equivalent using max_pool
        mask = F.max_pool2d(mask, kernel_size=3, stride=1, padding=1)
        # Erosion equivalent using min_pool (implemented via negative max_pool)
        mask = -F.max_pool2d(-mask, kernel_size=3, stride=1, padding=1)
        mask = mask.squeeze().bool() # H W
        return mask

    @staticmethod
    def get_params_foreground(
        img: torch.Tensor,
        scale: Tuple[float, float],
        ratio: Tuple[float, float],
        foreground_pixels: Tuple[torch.Tensor, ...]
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Get parameters for a crop ensuring a foreground pixel is included, in one attempt.
        Tries to meet scale and ratio. If impossible, falls back to largest crop
        centered on the pixel, maintaining the *chosen* aspect ratio.
        Returns None if foreground_pixels is empty or invalid.
        """
        if len(foreground_pixels) != 2:
            return None
        
        C, H, W = get_dimensions(img)
        #print(f"Image dimensions:C={C}, H={H}, W={W}")
        area = H * W
        ys, xs = foreground_pixels
        num_foreground = len(ys)

        if num_foreground == 0:
            warnings.warn("No foreground pixels found. Falling back to standard random crop.")
            return None

        target_area = area * random.uniform(scale[0], scale[1])
        log_ratio = torch.log(torch.tensor(ratio))
        target_aspect_ratio = math.exp(random.uniform(log_ratio[0].item(), log_ratio[1].item()))

        h_cand = int(round(math.sqrt(target_area / target_aspect_ratio)))
        w_cand = int(round(math.sqrt(target_area * target_aspect_ratio)))
        
        h_buffer = h_cand // 8
        w_buffer = w_cand // 8

        valid_idx = ((ys > h_buffer) & (ys < H - h_buffer) & (xs > w_buffer) & (xs < W - w_buffer)).nonzero(as_tuple=False).squeeze(1)

        if len(valid_idx) == 0:
            #fallback to all pixels
            rand_idx = random.randrange(num_foreground)
        else:
            rand_idx = valid_idx[random.randrange(len(valid_idx))].item()

        center_y, center_x = ys[rand_idx].item(), xs[rand_idx].item()


        i_min = max(0, center_y - h_cand + 1)
        i_max = min(H - h_cand, center_y)

        j_min = max(0, center_x - w_cand + 1)
        j_max = min(W - w_cand, center_x)


        if i_min <= i_max and j_min <= j_max:
            i = center_y - h_cand // 2
            j = center_x - w_cand // 2
            i = max(0, min(i, H - h_cand))
            j = max(0, min(j, W - w_cand))
            return i, j, h_cand, w_cand

        # --- Fallback Logic ---
        # Executed if:
        # a) w_cand or h_cand were invalid (e.g., 0 or > image dims)
        # b) The valid placement check (i_min <= i_max and j_min <= j_max) failed


        img_ratio = float(W) / float(H)

        if img_ratio < target_aspect_ratio:
            w_fallback = W
            h_fallback = int(round(w_fallback / target_aspect_ratio))
            if h_fallback > H:
                h_fallback = H
                w_fallback = int(round(h_fallback * target_aspect_ratio))
        else:
            h_fallback = H
            w_fallback = int(round(h_fallback * target_aspect_ratio))
            if w_fallback > W:
                w_fallback = W
                h_fallback = int(round(w_fallback / target_aspect_ratio))


        i_fallback = max(0, min(H - h_fallback, center_y - h_fallback // 2))
        j_fallback = max(0, min(W - w_fallback, center_x - w_fallback // 2))

        assert 0 <= i_fallback <= H - h_fallback, f"Fallback i calculation error: i={i_fallback}, H={H}, h={h_fallback}"
        assert 0 <= j_fallback <= W - w_fallback, f"Fallback j calculation error: j={j_fallback}, W={W}, w={w_fallback}"

        return i_fallback, j_fallback, h_fallback, w_fallback


    def forward(self, img: torch.Tensor) -> torch.Tensor:
        # Convert PIL Image to tensor if necessary
        if isinstance(img, Image.Image):
            img = TF.pil_to_tensor(img)
            #print("img shape after pil_to_tensor:", img.shape)
        
        mask = self._get_mask(img)
        foreground_pixels = mask.nonzero(as_tuple=True)

        params = self.get_params_foreground(
            img, self.scale, self.ratio, foreground_pixels
        )
        if params is None:
            transform = RandomResizedCrop(
                size=self.size,
                scale=self.scale,
                ratio=self.ratio,
                interpolation=self.interpolation,
                antialias=self.antialias,
            )
            print("Falling back to standard RandomResizedCrop for img dim." + str(img.shape))
            return transform(img)
        i, j, h, w = params
        crop = resized_crop(img, i, j, h, w, list(self.size), self.interpolation, antialias=self.antialias)
        return crop

class DataAugmentationDINO(object):
    def __init__(
        self,
        global_crops_scale,
        local_crops_scale,
        local_crops_number,
        global_crops_size=224,
        local_crops_size=96,
        gram_teacher_crops_size=None,
        gram_teacher_no_distortions=False,
        teacher_no_color_jitter=False,
        local_crops_subset_of_global_crops=False,
        patch_size=16,
        share_color_jitter=False,
        horizontal_flips=True,
        mean=IMAGENET_DEFAULT_MEAN,
        std=IMAGENET_DEFAULT_STD,
    ):
        self.global_crops_scale = global_crops_scale
        self.local_crops_scale = local_crops_scale
        self.local_crops_number = local_crops_number
        self.global_crops_size = global_crops_size
        self.local_crops_size = local_crops_size
        self.gram_teacher_crops_size = gram_teacher_crops_size
        self.gram_teacher_no_distortions = gram_teacher_no_distortions
        self.teacher_no_color_jitter = teacher_no_color_jitter
        self.local_crops_subset_of_global_crops = local_crops_subset_of_global_crops
        self.patch_size = patch_size
        self.share_color_jitter = share_color_jitter
        self.mean = mean
        self.std = std

        logger.info("###################################")
        logger.info("Using data augmentation parameters:")
        logger.info(f"global_crops_scale: {global_crops_scale}")
        logger.info(f"local_crops_scale: {local_crops_scale}")
        logger.info(f"local_crops_number: {local_crops_number}")
        logger.info(f"global_crops_size: {global_crops_size}")
        logger.info(f"local_crops_size: {local_crops_size}")
        logger.info(f"gram_crops_size: {gram_teacher_crops_size}")
        logger.info(f"gram_teacher_no_distortions: {gram_teacher_no_distortions}")
        logger.info(f"teacher_no_color_jitter: {teacher_no_color_jitter}")
        logger.info(f"local_crops_subset_of_global_crops: {local_crops_subset_of_global_crops}")
        logger.info(f"patch_size if local_crops_subset_of_global_crops: {patch_size}")
        logger.info(f"share_color_jitter: {share_color_jitter}")
        logger.info(f"horizontal flips: {horizontal_flips}")
        logger.info("###################################")

        # Global crops and gram teacher crops can have different sizes. We first take a crop of the maximum size
        # and then resize it to the desired size for global and gram teacher crops.
        global_crop_max_size = max(global_crops_size, gram_teacher_crops_size if gram_teacher_crops_size else 0)

        # random resized crop and flip
        self.geometric_augmentation_global = v2.Compose(
            [   
                # RandomResizedCropForeground(
                #     global_crop_max_size,
                #     scale=global_crops_scale,
                #     interpolation=v2.InterpolationMode.BICUBIC,
                # ),
                v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                v2.RandomResizedCrop(
                    global_crop_max_size,
                    scale=global_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        resize_global = nn.Identity()  # Resize transform applied to global crops after random crop
        self.resize_global_post_transf = (
            nn.Identity()
        )  # Resize transform applied to global crops after all other transforms
        self.resize_gram_teacher = None  # Resize transform applied to crops for gram teacher
        if gram_teacher_crops_size is not None:
            # All resize transforms will do nothing if the crop size is already the desired size.
            if gram_teacher_no_distortions:
                # When there a no distortions for the gram teacher crop, we can resize before the distortions.
                # This is the preferred order, because it keeps the image size for the augmentations consistent,
                # which matters e.g. for GaussianBlur.
                resize_global = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )
            else:
                # When there a no distortions for the gram teacher crop, we need to resize after the distortions,
                # because the distortions are shared between global and gram teacher crops.
                self.resize_global_post_transf = v2.Resize(
                    global_crops_size,
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

            self.resize_gram_teacher = v2.Resize(
                gram_teacher_crops_size,
                interpolation=v2.InterpolationMode.BICUBIC,
            )

        self.geometric_augmentation_local = v2.Compose(
            [   
                # RandomResizedCropForeground(
                #     local_crops_size,
                #     scale=local_crops_scale,
                #     interpolation=v2.InterpolationMode.BICUBIC,
                # ),
                v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
                v2.RandomResizedCrop(
                    local_crops_size,
                    scale=local_crops_scale,
                    interpolation=v2.InterpolationMode.BICUBIC,
                ),
                v2.RandomHorizontalFlip(p=0.5 if horizontal_flips else 0.0),
            ]
        )

        # color distortions / blurring
        color_jittering = v2.Compose(
            [
                v2.RandomApply(
                    [v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)],
                    p=0.8,
                ),
                v2.RandomGrayscale(p=0.2),
            ]
        )

        global_transfo1_extra = GaussianBlur(p=1.0)

        global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=0.5, p=0.2),
            ]
        )

        local_transfo_extra = GaussianBlur(p=0.5)

        # normalization
        self.normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                make_normalize_transform(mean=mean, std=std),
            ]
        )

        if self.share_color_jitter:
            self.color_jittering = color_jittering
            self.global_transfo1 = v2.Compose([resize_global, global_transfo1_extra])
            self.global_transfo2 = v2.Compose([resize_global, global_transfo2_extra])
            self.local_transfo = v2.Compose([local_transfo_extra])
        else:
            self.global_transfo1 = v2.Compose(
                [resize_global, color_jittering, global_transfo1_extra]
            )
            self.global_transfo2 = v2.Compose(
                [resize_global, color_jittering, global_transfo2_extra]
            )
            self.local_transfo = v2.Compose([color_jittering, local_transfo_extra])

    def __call__(self, image):
        output = {}
        output["weak_flag"] = True  # some residual from mugs

        if self.share_color_jitter:
            image = self.color_jittering(image)

        # global crops:
        im1_base = self.geometric_augmentation_global(image)
        global_crop_1_transf = self.global_transfo1(im1_base)
        global_crop_1 = self.resize_global_post_transf(global_crop_1_transf)

        im2_base = self.geometric_augmentation_global(image)
        global_crop_2_transf = self.global_transfo2(im2_base)
        global_crop_2 = self.resize_global_post_transf(global_crop_2_transf)

        output["global_crops"] = [global_crop_1, global_crop_2]

        # global crops for teacher:
        if self.teacher_no_color_jitter:
            output["global_crops_teacher"] = [
                im1_base,
                im2_base,
            ]
        else:
            output["global_crops_teacher"] = [global_crop_1, global_crop_2]

        if self.gram_teacher_crops_size is not None:
            # crops for gram teacher:
            if self.gram_teacher_no_distortions:
                gram_crop_1 = self.resize_gram_teacher(im1_base)
                gram_crop_2 = self.resize_gram_teacher(im2_base)
            else:
                gram_crop_1 = self.resize_gram_teacher(global_crop_1_transf)
                gram_crop_2 = self.resize_gram_teacher(global_crop_2_transf)
            output["gram_teacher_crops"] = [gram_crop_1, gram_crop_2]

        # local crops:
        if self.local_crops_subset_of_global_crops:
            _local_crops = [self.local_transfo(im1_base) for _ in range(self.local_crops_number // 2)] + [
                self.local_transfo(im2_base) for _ in range(self.local_crops_number // 2)
            ]

            local_crops = []
            offsets = []
            gs = self.global_crops_size
            ls = self.local_crops_size
            for img in _local_crops:
                rx, ry = np.random.randint(0, (gs - ls) // self.patch_size, 2) * self.patch_size
                local_crops.append(img[:, rx : rx + ls, ry : ry + ls])
                offsets.append((rx, ry))

            output["local_crops"] = local_crops
            output["offsets"] = offsets
        else:
            local_crops = [
                self.local_transfo(self.geometric_augmentation_local(image)) for _ in range(self.local_crops_number)
            ]
            output["local_crops"] = local_crops
            output["offsets"] = ()

        return output
