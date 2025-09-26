# cd src
# python -m utils.ultralytics.train

import warnings
from ultralytics import YOLO
from utils import (
    DATASET_PATH, 
    LFDS_PATH, 
    TRAIN_BATCH, 
    PRUNE_MODEL,
    YOLO12_PATH,
    YOLO11_PATH,
    YOLO10_PATH,
    YOLO8_PATH,
)

warnings.filterwarnings('ignore')  # 忽略警告

if __name__ == '__main__':
    model = YOLO(LFDS_PATH)  # PRUNE_MODEL
    model.info()
    model.train(data=DATASET_PATH,
                imgsz=640,
                epochs=200,
                batch=TRAIN_BATCH,
                optimizer='SGD',
                # resume=True,
                pretrained=False,
                patience=50,
                close_mosaic=50,
                )
