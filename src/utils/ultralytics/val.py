import warnings
from ultralytics import YOLO
from utils import DATASET_PATH

warnings.filterwarnings('ignore')  # 忽略警告

if __name__ == '__main__':
    model = YOLO('/home/h/myproject/yolov13/runs/detect/train2/weights/best.pt')  # PRUNE_MODEL
    model.info()
    model.val(data=DATASET_PATH,imgsz=640)
