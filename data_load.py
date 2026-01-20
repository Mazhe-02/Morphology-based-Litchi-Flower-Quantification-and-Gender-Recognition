import scipy.spatial
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import os
import random
from PIL import Image
import numpy as np
from load_file import load_file
import cv2

def adjust_brightness_contrast(image, brightness=0, contrast=0):

    brightness = np.clip(brightness, -100, 100)
    contrast = np.clip(contrast, -100, 100)

    if brightness != 0:
        if brightness > 0:
            shadow = brightness
            highlight = 255
        else:
            shadow = 0
            highlight = 255 + brightness
        alpha_b = (highlight - shadow) / 255
        gamma_b = shadow
        img_bright = cv2.addWeighted(image, alpha_b, image, 0, gamma_b)
    else:
        img_bright = image.copy()

    if contrast != 0:
        f = 131 * (contrast + 127) / (127 * (131 - contrast))
        alpha_c = f
        gamma_c = 127 * (1 - f)
        img_contrast = cv2.addWeighted(img_bright, alpha_c, img_bright, 0, gamma_c)
    else:
        img_contrast = img_bright.copy()

    return img_contrast




class listDataset(Dataset):
    def __init__(self, data_path, gt_data_path, shape=None, shuffle=True, transform=None, train=False, seen=0, batch_size=1,
                 num_workers=4, args=None):
        root = [filename for filename in os.listdir(data_path) if os.path.isfile(os.path.join(data_path, filename)) ]
        if train:
            random.shuffle(root)
        self.data_path = data_path
        self.gt_data_path = gt_data_path
        self.nSamples = len(root)
        self.lines = root
        self.transform = transform
        self.train = train
        self.shape = shape
        self.seen = seen
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.args = args
        self.crop_size = 480
        self.rate = 1
        self.count = 1
        self.old_rate = []


    def __len__(self):
        return self.nSamples

    def __getitem__(self, index):
        assert index <= len(self), 'index range error'

        img_path = self.lines[index]
        fname = os.path.basename(img_path)

        if self.train == True:
            fname, img, target, mask_map = load_file(fname, self.data_path, self.gt_data_path)
        else:

            fname, img, target, mask_map = load_file(fname, self.data_path, self.gt_data_path)
            img_copy = np.array(img).copy().transpose(2, 0, 1)

        if self.train == True:
            brightness_range = (-20, 20)
            contrast_range = (-20, 20)

            random_brightness = random.randint(*brightness_range)
            random_contrast = random.randint(*contrast_range)
            img = adjust_brightness_contrast(img, brightness=random_brightness, contrast=random_contrast)

            if random.random() > 0.5:
                target_0 = np.fliplr(target[0])
                target_1 = np.fliplr(target[1])
                mask_map_0 = np.fliplr(mask_map[0])
                mask_map_1 = np.fliplr(mask_map[1])
                target = np.array([target_0, target_1])
                mask_map = np.array([mask_map_0, mask_map_1])
                img = cv2.flip(img, 1)

            if random.random() > 0.5:

                target_0 = np.flipud(target[0])
                target_1 = np.flipud(target[1])
                mask_map_0 = np.flipud(mask_map[0])
                mask_map_1 = np.flipud(mask_map[1])
                target = np.array([target_0, target_1])
                mask_map = np.array([mask_map_0, mask_map_1])
                img = cv2.flip(img, 0)  # 参数 0 表示垂直翻转（上下翻转）
            target = target.copy()
            img = np.array(img).copy()
            img_copy = np.array(img).copy().transpose(2, 0, 1)
            mask_map = mask_map.copy()
        if self.transform is not None:
            img = self.transform(img)
        if self.train == True:

            width = 512
            height = 512
            if (img.shape[-2] > 512) & (img.shape[-1] > 512):
                crop_size_x = random.randint(0, img.shape[-1] - width)
                crop_size_y = random.randint(0, img.shape[-2] - height)
                img = img[:, crop_size_y: crop_size_y + width, crop_size_x:crop_size_x + height]
                target = target[:, crop_size_y: crop_size_y + width, crop_size_x:crop_size_x + height]
                mask_map = mask_map[:, crop_size_y: crop_size_y + width, crop_size_x:crop_size_x + height]
                img_copy = img_copy[:, crop_size_y: crop_size_y + width, crop_size_x:crop_size_x + height]
        return img_copy, img, target, mask_map

