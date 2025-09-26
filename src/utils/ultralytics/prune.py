# cd src
# python -m utils.ultralytics.prune

import os
import torch
from ultralytics import YOLO
from ultralytics.nn.v100 import DFEB
from ultralytics.nn.modules import Bottleneck, Conv, SPPF, Detect, C3k2
from torch.nn.modules.container import Sequential
from utils import (
    PROJECT_DIR,
    DATASET_PATH, 
    PRUNE_PATH, 
    TRAIN_BATCH, 
    PRUNERATIO
)

os.makedirs(PRUNE_PATH, exist_ok=True)

TRAIN_BATCH = TRAIN_BATCH
MODEL_PATH  = PROJECT_DIR / "src" / "runs" / "detect" / "LFDS"/ "weights" / "last.pt"
SAVE_PATH   = PRUNE_PATH / "prune02.pt"

class PRUNE():
    def __init__(self) -> None:
        self.threshold = None
 
    def get_threshold(self, model, factor=0.8):
        ws = []
        bs = []
        for name, m in model.named_modules():
            if isinstance(m, torch.nn.BatchNorm2d):
                w = m.weight.abs().detach()
                b = m.bias.abs().detach()
                ws.append(w)
                bs.append(b)
                print(name, w.max().item(), w.min().item(), b.max().item(), b.min().item())
 
        # keep
        ws = torch.cat(ws)
        self.threshold = torch.sort(ws, descending=True)[0][int(len(ws) * factor)]
 
    def prune_conv(self, conv1: Conv, conv2: Conv):
        ## Normal Pruning
        gamma = conv1.bn.weight.data.detach()
        beta = conv1.bn.bias.data.detach()
 
        keep_idxs = []
        local_threshold = self.threshold
        while len(keep_idxs) < 8:  ## 若剩余卷积核<8, 则降低阈值重新筛选
            keep_idxs = torch.where(gamma.abs() >= local_threshold)[0]
            local_threshold = local_threshold * 0.5
        n = len(keep_idxs)
        # n = max(int(len(idxs) * 0.8), p)
        print(n / len(gamma) * 100)
        conv1.bn.weight.data = gamma[keep_idxs]
        conv1.bn.bias.data = beta[keep_idxs]
        conv1.bn.running_var.data = conv1.bn.running_var.data[keep_idxs]
        conv1.bn.running_mean.data = conv1.bn.running_mean.data[keep_idxs]
        conv1.bn.num_features = n
        conv1.conv.weight.data = conv1.conv.weight.data[keep_idxs]
        conv1.conv.out_channels = n
 
        if isinstance(conv2, list) and len(conv2) > 3 and conv2[-1]._get_name() == "Proto":
            proto = conv2.pop()
            proto.cv1.conv.in_channels = n
            proto.cv1.conv.weight.data = proto.cv1.conv.weight.data[:, keep_idxs]
        if conv1.conv.bias is not None:
            conv1.conv.bias.data = conv1.conv.bias.data[keep_idxs]
 
        ## Regular Pruning
        if not isinstance(conv2, list):
            conv2 = [conv2]
        for item in conv2:
            if item is None: continue
            if isinstance(item, Conv):
                conv = item.conv
            else:
                conv = item
            if isinstance(item, Sequential):
                conv1 = item[0]
                conv = item[1].conv
                conv1.conv.in_channels = n
                conv1.conv.out_channels = n
                conv1.conv.groups = n
                conv1.conv.weight.data = conv1.conv.weight.data[keep_idxs, :]
                conv1.bn.bias.data = conv1.bn.bias.data[keep_idxs]
                conv1.bn.weight.data = conv1.bn.weight.data[keep_idxs]
                conv1.bn.running_var.data = conv1.bn.running_var.data[keep_idxs]
                conv1.bn.running_mean.data = conv1.bn.running_mean.data[keep_idxs]
                conv1.bn.num_features = n
            conv.in_channels = n
            conv.weight.data = conv.weight.data[:, keep_idxs]
 
    def prune(self, m1, m2):
        if isinstance(m1, C3k2):  # C3k2 as a top conv
            m1 = m1.cv2
        if isinstance(m1, Sequential):
            m1 = m1[1]
        if isinstance(m1, DFEB):  # C2f as a top conv
            m1 = m1.channel_conv
        if not isinstance(m2, list):  # m2 is just one module
            m2 = [m2]
        for i, item in enumerate(m2):
            if isinstance(item, SPPF):
                m2[i] = item.cv1
            if isinstance(item, DFEB):
                m2[i] = item.init_conv
        self.prune_conv(m1, m2)
 
def do_pruning():
    pruning = PRUNE()
 
    yolo = YOLO(MODEL_PATH)
    pruning.get_threshold(yolo.model, PRUNERATIO)  # 剪枝率
 
    for name, m in yolo.model.named_modules():
        if isinstance(m, Bottleneck):
            pruning.prune_conv(m.cv1, m.cv2)
 
    seq = yolo.model.model
    for i in range(3, 6):
        if i in [4, 6]:
            continue
        pruning.prune(seq[i], seq[i + 1])
 
    detect: Detect = seq[-1]
    last_inputs = [seq[16], seq[19], seq[23]]
    colasts = [seq[17], seq[20], None]
    for idx, (last_input, colast, cv2, cv3) in enumerate(zip(last_inputs, colasts, detect.cv2, detect.cv3)):
        if idx == 0:
            pruning.prune(last_input, [colast, cv2[0], cv3[0]])
        else:
            pruning.prune(last_input, [colast, cv2[0], cv3[0]])
        pruning.prune(cv2[0], cv2[1])
        pruning.prune(cv2[1], cv2[2])
        pruning.prune(cv3[0], cv3[1])
        pruning.prune(cv3[1], cv3[2])
 
    for name, p in yolo.model.named_parameters():
        p.requires_grad = True
 
    yolo.info()
    yolo.val(data=DATASET_PATH, batch=TRAIN_BATCH, device=0, workers=0)

    torch.save(yolo.ckpt, SAVE_PATH)
 
if __name__ == "__main__":
    do_pruning()