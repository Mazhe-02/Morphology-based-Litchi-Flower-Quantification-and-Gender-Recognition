import numpy as np
import cv2
import os
import random
import json
from PIL import Image
from scipy.ndimage.filters import gaussian_filter




def load_file(fname, data_path, gt_male_path):
    img = cv2.imread(os.path.join(data_path, fname), 1)

    label_path = os.path.join(gt_male_path, os.path.splitext(fname)[0] + '.json')
    with open(label_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    labels_and_points = [(shape['label'], shape['points']) for shape in data['shapes']]
    label_to_points = {'male': [], 'female': []}
    for label, points in labels_and_points:
        if label in label_to_points:
            label_to_points[label].extend(points)
    male_one_hot = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    female_one_hot = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    for point in label_to_points['male']:
        x, y = map(int, point)
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            male_one_hot[y, x] = 1

    for point in label_to_points['female']:
        x, y = map(int, point)
        if 0 <= y < img.shape[0] and 0 <= x < img.shape[1]:
            female_one_hot[y, x] = 1
    kpoint = np.zeros((2, img.shape[0], img.shape[1])).astype(np.int8)
    kpoint[0, :, :] = male_one_hot
    kpoint[1, :, :] = female_one_hot

    kernel_size = 5
    density_map = kpoint.copy().astype(np.float32)

    for i in range(2):
        density_map[i, :, :] = gaussian_filter(kpoint[i, :, :].astype(np.float32), kernel_size)

    distance_map = (255 * (1 - kpoint[0, :, :].copy())).astype(np.uint8)
    male = cv2.distanceTransform(distance_map, cv2.DIST_L2, 5)
    distance_map = (255 * (1 - kpoint[1, :, :].copy())).astype(np.uint8)
    female = cv2.distanceTransform(distance_map, cv2.DIST_L2, 5)

    spatial_mask = np.array([male, female])
    distance = 5
    spatial_mask[(spatial_mask >= 0) & (spatial_mask < 1 * distance)] = 0
    spatial_mask[(spatial_mask >= 1 * distance) & (spatial_mask < 2 * distance)] = 1
    spatial_mask[(spatial_mask >= 2 * distance) & (spatial_mask < 3 * distance)] = 2
    spatial_mask[(spatial_mask >= 3 * distance) & (spatial_mask < 4 * distance)] = 3
    spatial_mask[(spatial_mask >= 4 * distance) & (spatial_mask < 5 * distance)] = 4
    spatial_mask[(spatial_mask >= 5 * distance) & (spatial_mask < 6 * distance)] = 5
    spatial_mask[(spatial_mask >= 6 * distance) & (spatial_mask < 8 * distance)] = 6
    spatial_mask[(spatial_mask >= 8 * distance) & (spatial_mask < 12 * distance)] = 7
    spatial_mask[(spatial_mask >= 12 * distance) & (spatial_mask < 18 * distance)] = 8
    spatial_mask[(spatial_mask >= 18 * distance) & (spatial_mask < 28 * distance)] = 9
    spatial_mask[(spatial_mask >= 28 * distance)] = 10

    spatial_mask[spatial_mask <= 4] = 1
    spatial_mask[spatial_mask > 4] = 0
    target = density_map.copy()
    return fname, img, target, spatial_mask
