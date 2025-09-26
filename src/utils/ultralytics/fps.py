# cd src
# python -m utils.ultralytics.fps

import os
import time
import warnings
import numpy as np
import torch
import logging
from tqdm import tqdm
from ultralytics.utils.torch_utils import select_device
from ultralytics.nn.tasks import attempt_load_weights
from utils import PROJECT_DIR

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DEVICE      = 'cpu'  # 'cpu'
IMGSZ       = 640
BATCH       = 1
WARM_UP     = 200
TEST_TIME   = 1000
HALF_MODE   = False  # use FP16 mode for inference
WEIGHT_PATH = PROJECT_DIR / "src" / "runs" / "detect" / "LFDS" / "weights" / "best.pt"

def get_weight_size(path):
    try:
        stats = os.stat(path)
        return f'{stats.st_size / (1024 ** 2):.1f}'
    except OSError as e:
        logging.error(f"Error getting weight size: {e}")
        return "N/A"

def warmup_model(model, example_inputs, iterations=200):
    logging.info("Beginning warmup...")
    model.eval()
    with torch.no_grad():
        for _ in tqdm(range(iterations), desc='Warmup'):
            model(example_inputs)

def test_model_latency(model, device, example_inputs, iterations=1000):
    logging.info("Testing latency...")
    time_arr = []
    model.eval()
    with torch.no_grad():
        for _ in tqdm(range(iterations), desc='Latency Test'):
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            start_time = time.time()

            model(example_inputs)

            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            end_time = time.time()
            time_arr.append(end_time - start_time)

    return np.mean(time_arr), np.std(time_arr)

def FPS_test():
    device = select_device(DEVICE)
    weights = WEIGHT_PATH

    model = attempt_load_weights(weights, device=device, fuse=True)
    model = model.to(device).fuse()
    example_inputs = torch.randn((BATCH, 3, IMGSZ, IMGSZ)).to(device)

    if HALF_MODE:
        model = model.half()
        example_inputs = example_inputs.half()

    warmup_model(model, example_inputs, WARM_UP)
    mean_latency, std_latency = test_model_latency(model, device, example_inputs, TEST_TIME)

    logging.info(f"Model weights: {WEIGHT_PATH} Size: {get_weight_size(WEIGHT_PATH)}M "
                 f"(Batch size: {BATCH}) Latency: {mean_latency:.5f}s ± {std_latency:.5f}s "
                 f"FPS: {1 / mean_latency:.1f}")

if __name__ == '__main__':
    FPS_test()
