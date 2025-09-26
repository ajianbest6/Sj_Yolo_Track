import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from typing import Dict, List, Optional
from utils import CSV_PATH

def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df.columns = df.columns.str.strip()
    return df

def _find_column(df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None

def plot_mAP_comparison(
    data_sources: Dict[str, pd.DataFrame],
    figsize=(14, 6),
    annotate_last_point=True,
    save_path=None
):

    cleaned_data = {}
    epoch_candidates = ['epoch', 'Epoch', 'training/epoch', 'train/epoch']
    map50_candidates = ['metrics/mAP50(B)', 'mAP50', 'val/mAP50', 'metrics/mAP50']
    map50_95_candidates = ['metrics/mAP50-95(B)', 'mAP50-95', 'val/mAP50-95', 'metrics/mAP50-95']

    for name, df in data_sources.items():
        try:
            df_clean = _clean_columns(df.copy())

            epoch_col = _find_column(df_clean, epoch_candidates)
            if not epoch_col:
                raise ValueError(f"{name}: 未找到任何 epoch 列(候选: {epoch_candidates})")

            map50_col = _find_column(df_clean, map50_candidates)
            if not map50_col:
                raise ValueError(f"{name}: 未找到任何 mAP50(B) 列(候选: {map50_candidates})")

            map50_95_col = _find_column(df_clean, map50_95_candidates)
            if not map50_95_col:
                raise ValueError(f"{name}: 未找到任何 mAP50-95(B) 列(候选: {map50_95_candidates})")

            df_clean = df_clean[[epoch_col, map50_col, map50_95_col]].copy()
            df_clean.rename(columns={
                epoch_col: 'epoch',
                map50_col: 'mAP50(B)',
                map50_95_col: 'mAP50-95(B)'
            }, inplace=True)
            df_clean.sort_values('epoch', inplace=True)

            cleaned_data[name] = df_clean
        except Exception as e:
            continue

    if not cleaned_data:
        raise RuntimeError("无效数据")

    colors = plt.cm.tab10.colors
    line_styles = ['-', '--', '-.', ':']

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    def plot_metric(ax, metric_name, ylabel, title):
        for i, (name, df) in enumerate(cleaned_data.items()):
            color = colors[i % len(colors)]
            linestyle = line_styles[i // len(colors) % len(line_styles)]

            ax.plot(df['epoch'], df[metric_name],
                    color=color, linestyle=linestyle, label=name, linewidth=1.5, marker='o', markersize=3)

            if annotate_last_point:
                last_epoch = df['epoch'].iloc[-1]
                last_value = df[metric_name].iloc[-1]
                ax.annotate(name, xy=(last_epoch, last_value),
                            xytext=(5, 0), textcoords='offset points',
                            color=color, fontsize=9, va='center',
                            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.7))

        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, linestyle='--', alpha=0.7)

    plot_metric(ax1, 'mAP50(B)', 'mAP50(B)', 'mAP50(B) Comparison')
    plot_metric(ax2, 'mAP50-95(B)', 'mAP50-95(B)', 'mAP50-95(B) Comparison')

    handles = [
        Line2D([0], [0], color=colors[i % len(colors)],
               linestyle=line_styles[i // len(colors) % len(line_styles)],
               label=name, linewidth=1.5)
        for i, name in enumerate(cleaned_data.keys())
    ]

    fig.legend(handles=handles, loc='lower center', ncol=min(4, len(cleaned_data)),
               bbox_to_anchor=(0.5, -0.08), frameon=True, fancybox=True, shadow=True)

    plt.tight_layout(rect=[0, 0.05, 1, 1])
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"图像已保存至: {save_path}")
    plt.show()

if __name__ == "__main__":
    Mamba_path    = CSV_PATH / "YOLO" / "Mamba.csv"
    LFDS_path     = CSV_PATH / "OPTIMIZE" / "L+F+D+S.csv"
    YOLOv8s_path  = CSV_PATH / "OPTIMIZE" / "Yolov8s.csv"
    YOLOv10s_path = CSV_PATH / "OPTIMIZE" / "Yolov10s.csv"
    YOLOv11s_path = CSV_PATH / "OPTIMIZE" / "Yolov11s.csv"
    YOLOv12s_path = CSV_PATH / "OPTIMIZE" / "Yolov12s.csv"
    YOLOv13s_path = CSV_PATH / "OPTIMIZE" / "Yolov13s.csv"

    try:
        Mamba_csv    = pd.read_csv(Mamba_path)
        LFDS_csv     = pd.read_csv(LFDS_path)
        YOLOv8s_csv  = pd.read_csv(YOLOv8s_path)
        YOLOv10s_csv = pd.read_csv(YOLOv10s_path)
        YOLOv11s_csv = pd.read_csv(YOLOv11s_path)
        YOLOv12s_csv = pd.read_csv(YOLOv12s_path)
        YOLOv13s_csv = pd.read_csv(YOLOv13s_path)
    except FileNotFoundError as e:
        raise FileNotFoundError(f"CSV 文件未找到: {e}")

    plot_mAP_comparison(
        data_sources={'Mamba-YOLO': Mamba_csv,
                      'LFDS-YOLO': LFDS_csv, 
                      'YOLOv8s': YOLOv8s_csv, 
                      'YOLOv10s': YOLOv10s_csv, 
                      'YOLOv11s': YOLOv11s_csv, 
                      'YOLOv12s': YOLOv12s_csv, 
                      'YOLOv13s': YOLOv13s_csv},
        figsize=(16, 7),
        annotate_last_point=True,
        save_path=CSV_PATH / "OPTIMIZE" / "result.png"    # CSV_PATH / "OPTIMIZE" / "result.png"
    )
