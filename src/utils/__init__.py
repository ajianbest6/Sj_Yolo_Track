from pathlib import Path

ROOT = Path(__file__).resolve()

PROJECT_DIR  = ROOT.parents[2]  # SJ_PROJECTS 目录
SOURCE_PATH  = PROJECT_DIR / "source"
SRC_PATH     = PROJECT_DIR / "src"
CSV_PATH     = SOURCE_PATH / "csv"

DATASET_PATH = PROJECT_DIR / "datasets" / "UAV_aug" / "UAV_aug.yaml"  # 数据集目录
MODELS_PATH  = SRC_PATH / "ultralytics" / "cfg" / "models"  # 模型目录
DB_PATH      = SRC_PATH / "utils" / "pyqt6"
PRUNE_PATH   = SRC_PATH / "output" / "prune"  # 待微调剪枝模型
PRUNE_MODEL  = PRUNE_PATH / "prune02.pt"  # 微调后剪枝模型

YOLO12_PATH  = MODELS_PATH / "12" / "yolo12s.yaml"
YOLO11_PATH  = MODELS_PATH / "11" / "yolo11s.yaml"
YOLO10_PATH  = MODELS_PATH / "v10" / "yolov10s.yaml"
YOLO8_PATH   = MODELS_PATH / "v8" / "yolov8s.yaml"
LFDS_PATH    = MODELS_PATH / "v100" / "LFDS.yaml"

TRAIN_BATCH  = 32  # 训练批次
PRUNERATIO   = 0.2  # 剪枝率