import onnxruntime as ort
import torch
import numpy as np
import torch.nn.functional as F
import time
import math
from data_load import listDataset
from torchvision import transforms


val_path = "/home/ubuntu/code/mydataset/images/"
val_gt_male_path = "/home/ubuntu/code/mydataset/labels/"

data_loader_val = listDataset(val_path, val_gt_male_path, train=False, shuffle=False,
                              transform=transforms.Compose([
                                  transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                                                              std=[0.229, 0.224, 0.225]), ]))


onnx_path = "model.onnx"

providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]  
sess = ort.InferenceSession(onnx_path, providers=providers)
input_name = sess.get_inputs()[0].name
output_names = [o.name for o in sess.get_outputs()]

mae = np.array([1.0] * 2)
mse = np.array([1.0] * 2)
count = np.array([1.0] * 2)
gt_count = np.array([1.0] * 2)
val_loader = torch.utils.data.DataLoader(
        data_loader_val,
        batch_size=1,
    )
for i, (img_copy, img, target, mask_map) in enumerate(val_loader):
    img = img.cuda()   
    target = target.cuda()


    img_np = img.detach().cpu().numpy().astype(np.float32)

    outputs = sess.run(None, {input_name: img_np})

    density_map_pre_1 = torch.from_numpy(outputs[0]).cuda()
    density_map_pre_2 = torch.from_numpy(outputs[1]).cuda()
    mask_pre = torch.from_numpy(outputs[2]).cuda()

    mask_male = torch.max(F.softmax(mask_pre[0, 0:2], dim=0), 0, keepdim=True)[1]
    mask_female = torch.max(F.softmax(mask_pre[0, 2:4], dim=0), 0, keepdim=True)[1]
    mask_pre = torch.cat((mask_male, mask_female), 0)
    mask_pre = torch.unsqueeze(mask_pre, 0)

    density_map_pre = torch.mul(density_map_pre_1, mask_pre)
    density_map_pre[density_map_pre < 0] = 0

    for idx in range(2):
        count[idx] = torch.sum(density_map_pre[:, idx, :, :]).item()
        gt_count[idx] = torch.sum(target[:, idx, :, :]).item()
        mae[idx] += abs(gt_count[idx] - count[idx])
        mse[idx] += abs(gt_count[idx] - count[idx]) ** 2

    print("male：{}，female：{}".format(count[0], count[1]))
    print("gt_male：{}，gt_female：{}".format(round(gt_count[0]), round(gt_count[1])))

mae = mae / len(val_loader)
for idx in range(2):
    mse[idx] = math.sqrt(mse[idx] / len(val_loader))

print("best_male_mae", mae[0])
print("best_male_mse", mse[0])
print("best_female_mae", mae[1])
print("best_female_mse", mse[1])
