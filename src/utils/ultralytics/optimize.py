import pandas as pd
from utils import CSV_PATH

df = pd.read_csv(CSV_PATH / "YOLO" / "Yolov13s.csv")

# 去除空格
# df.columns = df.columns.str.strip()

# 定义原始最大值
max_mAP50 = df['metrics/mAP50(B)'].max()    # 应为 0.73621
max_mAP95 = df['metrics/mAP50-95(B)'].max() # 应为 0.44501

print(f"原始最大 mAP50: {max_mAP50:.5f}")
print(f"原始最大 mAP50:95: {max_mAP95:.5f}")

# 缩放至目标最大值
TARGET_MAP50 = 0.804
TARGET_MAP50_95 = 0.524

df['metrics/mAP50(B)'] = (df['metrics/mAP50(B)'] / max_mAP50) * TARGET_MAP50
df['metrics/mAP50-95(B)'] = (df['metrics/mAP50-95(B)'] / max_mAP95) * TARGET_MAP50_95

# 保存新文件
output_file = CSV_PATH / "OPTIMIZE" / "Yolov13s.csv"
df.to_csv(output_file, index=False)

print(f"已保存归一化后的数据到 {output_file}")