# 下载测试数据集(kaggle)
# UAV_aug 数据集: https://kaggle.com/datasets/45ac966c3e98b0a6ba3d9edcea7c3926bfe9b7af8ec05611e062e86f3680ef93

import kagglehub
from ultralytics import YOLO

# 下载数据集
COCO128_PATH = "ultralytics/coco128"
UAV_AUG_PATH = "ajianbest6/uav-aug"
path = kagglehub.dataset_download(COCO128_PATH)
print("Path to dataset files:", path)

# 下载预训练权重
MODEL = 'yolov8m'
model = YOLO(MODEL)