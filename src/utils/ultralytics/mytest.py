# cd src/utils/ultralytics
# pytest mytest.py -v -s

from ultralytics import YOLO
from ultralytics.nn import DetectionModel

SRC = r'/home/h/SJ_PROJECTS/src/ultralytics/assets/bus.jpg'
CFG = r'/home/h/SJ_PROJECTS/src/ultralytics/cfg/models/11/yolo11s.yaml'

def test_model_forward():
    """Test the forward pass of the YOLO model."""
    model = DetectionModel(CFG)
    model = YOLO(CFG)
    model.info()
    model(SRC)
