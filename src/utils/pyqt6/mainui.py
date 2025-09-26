# cd src
# python -m utils.pyqt6.login

import sys
import signal
import cv2
import time
import threading
import torch
import supervision as sv
from PyQt6 import QtWidgets, QtCore, QtGui
from PyQt6.QtWidgets import QApplication
from tqdm.auto import tqdm
from ultralytics import YOLO
from trackers import DeepSORTFeatureExtractor, DeepSORTTracker

QT_NAME          = '目标检测/跟踪系统'
STYLE_SHEET      = 'border:2px solid #D7E2F9;'
CONFIDENCE       = 0.3
IOU              = 0.7
DISPLAY_FPS      = 120
DISPLAY_OPTIONS  = ['30', '60', '90', '120']
TRACKERS         = 'Byte-Sort'
TRACKERS_OPTIONS = ['Byte-Sort', 'Deepsort', 'BoT-Sort']
DEEPSORT_MODEL   = 'mobilenetv4_conv_small.e1200_r224_in1k'

class MWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.SetUpUI()
        self.center_window()

        self.model = None
        self.ori_image = None
        self.video_path = None
        self.process_thread = None
        self.use_track = False
        self.is_paused = False
        self.ori_frames = []
        self.after_frames = []
        self.play_timer = QtCore.QTimer()
        self.play_timer.timeout.connect(self.update_display_frame)
        self.current_display_idx = 0
        self.ClickEvent()
        self._init_trackers()

    def center_window(self):
        screen = QApplication.primaryScreen().availableGeometry()
        window_rect = self.frameGeometry()
        window_rect.moveCenter(screen.center())
        self.move(window_rect.topLeft())

    def _init_trackers(self):
        if TRACKERS == 'Deepsort':
            feature_extractor = DeepSORTFeatureExtractor.from_timm(
                                model_name=DEEPSORT_MODEL)
            self.tracker = DeepSORTTracker(feature_extractor=feature_extractor)
            self.tracker.reset()
        elif TRACKERS == 'Byte-Sort':
            self.tracker = sv.ByteTrack()
            self.tracker.reset()
        elif TRACKERS == "BoT-Sort":
            self._display_id_map = {}
            self._next_display_id = 1

        color = sv.ColorPalette.from_hex([
            "#ffff00", "#ff9b00", "#ff8080", "#ff66b2", "#ff66ff", "#b266ff",
            "#9999ff", "#3399ff", "#66ffff", "#33ff99", "#66ff66", "#99ff00"
        ])

        self.box_annotator = sv.BoxAnnotator(
            color=color,
            color_lookup=sv.ColorLookup.TRACK)

        self.trace_annotator = sv.TraceAnnotator(
            color=color,
            color_lookup=sv.ColorLookup.TRACK,
            thickness=2,
            trace_length=100)

        self.label_annotator = sv.LabelAnnotator(
            color=color,
            color_lookup=sv.ColorLookup.TRACK,
            text_color=sv.Color.BLACK,
            text_scale=0.8)
        
    def _reset_trackers(self):
        if hasattr(self, 'tracker') and self.tracker is not None:
            if hasattr(self.tracker, 'reset'):
                self.tracker.reset()
            self.tracker = None
        
        # 清理BoT-Sort状态
        if hasattr(self, '_display_id_map'):
            self._display_id_map = {}
        if hasattr(self, '_next_display_id'):
            self._next_display_id = 1
        
        if TRACKERS == 'Deepsort':
            feature_extractor = DeepSORTFeatureExtractor.from_timm(
                                model_name=DEEPSORT_MODEL)
            self.tracker = DeepSORTTracker(feature_extractor=feature_extractor)
            self.tracker.reset()
        elif TRACKERS == 'Byte-Sort':
            self.tracker = sv.ByteTrack()
            self.tracker.reset()
        elif TRACKERS == "BoT-Sort":
            self._display_id_map = {}
            self._next_display_id = 1

    def SetUpUI(self):
        self.resize(1280, 720)  # 设置整体画布大小
        self.setWindowTitle(QT_NAME)

        centralWidget = QtWidgets.QWidget()
        self.setCentralWidget(centralWidget)
        mainLayout = QtWidgets.QVBoxLayout(centralWidget)

        # 界面上半部分: 图形展示部分
        topLayout = QtWidgets.QHBoxLayout()
        self.lable_ori_video = QtWidgets.QLabel()  # 原始视频
        self.lable_ori_video.setMinimumSize(520, 400)  # 设置视频大小
        self.lable_ori_video.setStyleSheet(STYLE_SHEET)  # 设置边界样式
        self.lable_after_video = QtWidgets.QLabel()  # 输出视频
        self.lable_after_video.setMinimumSize(520, 400)
        self.lable_after_video.setStyleSheet(STYLE_SHEET)

        topLayout.addWidget(self.lable_ori_video)
        topLayout.addWidget(self.lable_after_video)
        mainLayout.addLayout(topLayout)

        # 界面下半部分: 输出框和按钮部分
        groupBox = QtWidgets.QGroupBox()
        bottomLayout = QtWidgets.QHBoxLayout(groupBox)

        self.textLog = QtWidgets.QTextBrowser()  # 文本信息日志
        self.textLog.setStyleSheet(STYLE_SHEET)
        bottomLayout.addWidget(self.textLog)

        # 按钮区域：使用网格布局实现两列
        btnLayout = QtWidgets.QGridLayout()

        # 创建按钮
        self.ModelButton = QtWidgets.QPushButton('模型选择')
        self.ImageButton = QtWidgets.QPushButton('图片文件')
        self.VideoButton = QtWidgets.QPushButton('视频文件')

        TrackerLabel = QtWidgets.QLabel("跟踪器选择:")
        self.TrackerComboBox = QtWidgets.QComboBox()
        self.TrackerComboBox.addItems(TRACKERS_OPTIONS)
        self.TrackerComboBox.setCurrentText(TRACKERS)
        self.TrackerComboBox.setFixedWidth(100)

        IouLabel = QtWidgets.QLabel("IOU:")
        self.IouSpinBox = QtWidgets.QDoubleSpinBox()
        self.IouSpinBox.setRange(0.1, 0.9)  # 设置范围
        self.IouSpinBox.setValue(IOU)  # 使用全局变量初始值
        self.IouSpinBox.setSingleStep(0.1)
        self.IouSpinBox.setDecimals(1)
        self.IouSpinBox.setFixedWidth(60)

        ConfLabel = QtWidgets.QLabel("置信度:")
        self.ConfSpinBox = QtWidgets.QDoubleSpinBox()
        self.ConfSpinBox.setRange(0.1, 0.9)
        self.ConfSpinBox.setValue(CONFIDENCE)
        self.ConfSpinBox.setSingleStep(0.1)
        self.ConfSpinBox.setDecimals(1)
        self.ConfSpinBox.setFixedWidth(60)

        FpsLabel = QtWidgets.QLabel("帧率上限:")
        self.FpsComboBox = QtWidgets.QComboBox()
        self.FpsComboBox.addItems(DISPLAY_OPTIONS)
        self.FpsComboBox.setCurrentText(str(DISPLAY_FPS))
        self.FpsComboBox.setFixedWidth(60)

        self.TrackSelect = QtWidgets.QCheckBox("跟踪线条")
        self.TrackSelect.setChecked(False)
        self.DetectButton = QtWidgets.QPushButton('开始检测')
        self.DetectButton.setEnabled(False)
        self.StopButton = QtWidgets.QPushButton('视频暂停')
        self.StopButton.setEnabled(False)
        self.ClearButton = QtWidgets.QPushButton('清空')
        self.ClearButton.setEnabled(False)

        btnLayout.addWidget(self.TrackSelect, 0, 0, 1, 1)
        btnLayout.addWidget(IouLabel, 0, 1, 1, 1)
        btnLayout.addWidget(self.IouSpinBox, 0, 2, 1, 1)
        btnLayout.addWidget(ConfLabel, 0, 3, 1, 1)
        btnLayout.addWidget(self.ConfSpinBox, 0, 4)
        btnLayout.addWidget(TrackerLabel, 1, 0, 1, 1)
        btnLayout.addWidget(self.TrackerComboBox, 1, 1, 1, 2)
        btnLayout.addWidget(FpsLabel, 1, 3, 1, 1)
        btnLayout.addWidget(self.FpsComboBox, 1, 4, 1, 1)
        btnLayout.addWidget(self.ModelButton, 2, 0, 1, 5)
        btnLayout.addWidget(self.ImageButton, 3, 0, 1, 5)
        btnLayout.addWidget(self.VideoButton, 4, 0, 1, 5)
        btnLayout.addWidget(self.DetectButton, 5, 0, 1, 5)
        btnLayout.addWidget(self.StopButton, 6, 0, 1, 3)
        btnLayout.addWidget(self.ClearButton, 6, 3, 1, 2)

        bottomLayout.addLayout(btnLayout)
        mainLayout.addWidget(groupBox)
        self.textLog.append("欢迎使用目标检测/跟踪系统")

    def ClickEvent(self):
        self.ModelButton.clicked.connect(self.ModelSelect)
        self.ImageButton.clicked.connect(self.SelectImage)
        self.VideoButton.clicked.connect(self.SelectVideo)
        self.DetectButton.clicked.connect(self.detect)
        self.StopButton.clicked.connect(self.stop)
        self.ClearButton.clicked.connect(self.clear)
        self.TrackSelect.toggled.connect(self.UseTrack)
        self.TrackerComboBox.currentTextChanged.connect(self.TrackerChange)
        self.FpsComboBox.currentTextChanged.connect(self.TimerChange)
        self.IouSpinBox.valueChanged.connect(self.IouChange)
        self.ConfSpinBox.valueChanged.connect(self.ConfidenceChange)
    
    def IouChange(self, iou):
        self.textLog.append(f'<span style="color: blue;">IOU阈值设置为: {iou:.1f}</span>')
        global IOU
        IOU = iou

    def ConfidenceChange(self, confidence):
        self.textLog.append(f'<span style="color: blue;">IOU阈值设置为: {confidence:.1f}</span>')
        global CONFIDENCE
        CONFIDENCE = confidence

    def UseTrack(self, checked):
        if checked:
            self.use_track = True
        else:
            self.use_track = False

    def TrackerChange(self, tracker_name):
        self.textLog.append(f'<span style="color: blue;">切换跟踪器为: {tracker_name}</span>')
        global TRACKERS
        TRACKERS = tracker_name
        self._reset_trackers()

    def TimerChange(self, timer_fps):
        self.textLog.append(f'<span style="color: blue;">切换帧率上限为: {timer_fps}</span>')
        global DISPLAY_FPS
        DISPLAY_FPS = int(timer_fps)

    def ModelSelect(self):
        model_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择 YOLO 模型文件",
            "",  # 默认打开路径（可设为上次路径）
            "模型文件 (*.pt);;所有文件 (*)")
        if not model_path:
            return
        try:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.model = YOLO(model_path).to(device)
            model_name = model_path.split('/')[-1]
            self.textLog.append(f'<span style="color: green;">模型加载成功: {model_name}</span>')
        except Exception as e:
            error_message = str(e)
            self.textLog.append(f'<span style="color: red;">模型加载失败: {error_message}</span>')
            QtWidgets.QMessageBox.critical(
                self,
                "模型加载错误",
                f"无法加载模型文件：\n{model_path}\n\n错误信息: \n{error_message}"
            )
        
    def SelectImage(self):
        image_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, 
            "选择图片文件", 
            "", 
            "图片文件 (*.jpg *.jpeg *.png)")
        if not image_path:
            return
        self.video_path = None
        file_name = image_path.split('/')[-1]
        self.textLog.append(f'<span style="color: green;">图片加载成功: {file_name}</span>')

        image = cv2.imread(image_path)
        if image is None:
            QtWidgets.QMessageBox.critical(self, '错误', '图片打开失败')
            return
        
        self.ori_image = image
        qImage_ori = QtGui.QImage(
            image.data, 
            image.shape[1], 
            image.shape[0], 
            QtGui.QImage.Format.Format_BGR888)
        pixmap_ori = QtGui.QPixmap.fromImage(qImage_ori)
        self.lable_ori_video.setPixmap(
            pixmap_ori.scaled(self.lable_ori_video.size(), 
                              QtCore.Qt.AspectRatioMode.IgnoreAspectRatio))
        self.StopButton.setEnabled(False)
        self.ClearButton.setEnabled(True)
        self.DetectButton.setEnabled(True)
        
    def SelectVideo(self):
        self.video_path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "选择视频文件",
            "",  # 初始目录（可设为 self.last_video_dir 记住上次路径）
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.wmv);;MP4 文件 (*.mp4);;AVI 文件 (*.avi);;所有文件 (*)")

        if not self.video_path:
            return
        file_name = self.video_path.split('/')[-1]
        self.textLog.append(f'<span style="color: green;">视频加载成功: {file_name}</span>')

        self.ori_frames.clear()
        self.ori_image = None

        cap = cv2.VideoCapture(self.video_path)  # 只读第一帧
        if not cap.isOpened():
            QtWidgets.QMessageBox.critical(self, '错误', '视频打开失败')
            return
        ret, frame = cap.read()
        cap.release()
        if not ret:
            QtWidgets.QMessageBox.critical(self, '错误', '视频读取失败')
            return
        qImage_ori = QtGui.QImage(
            frame.data, 
            frame.shape[1], 
            frame.shape[0], 
            QtGui.QImage.Format.Format_BGR888)
        pixmap_ori = QtGui.QPixmap.fromImage(qImage_ori)
        self.lable_ori_video.setPixmap(
            pixmap_ori.scaled(self.lable_ori_video.size(), 
                              QtCore.Qt.AspectRatioMode.IgnoreAspectRatio))

        cap = cv2.VideoCapture(self.video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        frames = []
        for _ in tqdm(range(total_frames)):
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame.copy())
        cap.release()
    
        self.ori_frames = frames
        self.textLog.append(f'<span style="color: green;">视频帧读取完毕</span>')
        self.StopButton.setEnabled(False)
        self.ClearButton.setEnabled(True)
        self.DetectButton.setEnabled(True)

    def detect(self):
        self.textLog.clear()
        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=2.0)
        if self.ori_image is not None:
            results = self.model(self.ori_image)
            for result in results:
                self.textLog.append(f"{result.verbose()}{(result.speed['inference']):.1f}ms")
            annotated_image = results[0].plot()
            qImage_aft = QtGui.QImage(
                annotated_image.data, 
                annotated_image.shape[1], 
                annotated_image.shape[0], 
                QtGui.QImage.Format.Format_BGR888)
            pixmap = QtGui.QPixmap.fromImage(qImage_aft)
            self.lable_after_video.setPixmap(
                pixmap.scaled(self.lable_after_video.size(), 
                              QtCore.Qt.AspectRatioMode.IgnoreAspectRatio))
        elif self.video_path is not None and len(self.ori_frames) > 0:
            self.after_frames.clear()
            self.ModelButton.setEnabled(False)
            self.ImageButton.setEnabled(False)
            self.VideoButton.setEnabled(False)
            self.process_thread = threading.Thread(target=self.Process_Video, daemon=True)
            self.process_thread.start()
            self.start_display_timer()

    def start_display_timer(self):
        self.current_display_idx = 0
        self.is_paused = False 
        self.StopButton.setText("视频暂停")
        self.StopButton.setEnabled(True)

        def _try_start():
            if len(self.after_frames) > 0:
                self.play_timer.start(1000 // DISPLAY_FPS)
                self.DetectButton.setEnabled(False)
                self.StopButton.setEnabled(True)
            else:
                # 每50ms检查一次，直到第一帧准备好
                QtCore.QTimer.singleShot(50, _try_start)

        _try_start()
    
    def update_display_frame(self):
        if self.is_paused:
            return
        
        if not hasattr(self, '_fps_timestamps'):
            self._fps_timestamps = []
        
        # 检查是否已播放完毕
        if self.current_display_idx >= len(self.after_frames):
            # 仅当处理线程结束且索引达到末尾时退出
            if (self.process_thread is None or not self.process_thread.is_alive()) and \
            self.current_display_idx == len(self.after_frames):
                self.play_timer.stop()
                self.textLog.append('<span style="color: blue;">视频播放完毕</span>')
                self.ori_frames.clear()
                self.after_frames.clear()
                self.current_display_idx = 0
                self.ModelButton.setEnabled(True)
                self.ImageButton.setEnabled(True)
                self.VideoButton.setEnabled(True)
                self.StopButton.setEnabled(False)
                if hasattr(self, '_fps_timestamps'):
                    del self._fps_timestamps
                if hasattr(self, 'tracker') and self.tracker is not None:
                    self.tracker.reset()
            return  # 无论是否退出，越界时直接返回

        # 显示当前帧
        ori_frame = self.ori_frames[self.current_display_idx]
        aft_frame = self.after_frames[self.current_display_idx]

        self.display_frame(self.lable_ori_video, ori_frame)
        self.display_frame(self.lable_after_video, aft_frame)

        self.current_display_idx += 1

        current_time = time.time()
        self._fps_timestamps.append(current_time)
        if len(self._fps_timestamps) > 30:
            self._fps_timestamps.pop(0)

        if self.current_display_idx % 10 == 0 and len(self._fps_timestamps) > 1:
            elapsed = self._fps_timestamps[-1] - self._fps_timestamps[0]
            fps = (len(self._fps_timestamps) - 1) / elapsed if elapsed > 0 else 0
            self.textLog.clear()
            self.textLog.append(f'<span style="color: purple;">实时 FPS: {fps:.1f}</span>')

    def display_frame(self, label, frame):
        """将 OpenCV BGR 帧显示到 QLabel 上"""
        h, w = frame.shape[:2]
        qImg = QtGui.QImage(frame.data, w, h, w * 3, QtGui.QImage.Format.Format_BGR888)
        pixmap = QtGui.QPixmap.fromImage(qImg)
        label.setPixmap(pixmap.scaled(
            label.size(),
            QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
        ))
    
    def callback(self, frame, i):
        if TRACKERS == 'BoT-Sort':
            result = self.model.track(
                frame, 
                persist=True,
                verbose=False,
                conf=CONFIDENCE, 
                iou=IOU, 
                tracker="botsort.yaml",
                classes=[0],  # 选择检测哪些类别
            )[0]
        else:
            result = self.model(
                frame, 
                verbose=False, 
                conf=CONFIDENCE, 
                iou=IOU, 
                classes=[0],
            )[0]
        
        detections = sv.Detections.from_ultralytics(result)

        annotated_image = frame.copy()
        if TRACKERS == 'BoT-Sort':
            if len(detections) > 0 and detections.tracker_id is not None:
                mask = detections.tracker_id != -1
                detections = detections[mask]
                annotated_image = self.box_annotator.annotate(annotated_image, detections)
                if self.use_track:
                    annotated_image = self.trace_annotator.annotate(annotated_image, detections)
                display_labels = []
                for tid in detections.tracker_id:
                    if tid not in self._display_id_map:
                        self._display_id_map[tid] = self._next_display_id
                        self._next_display_id += 1
                    display_labels.append(f"#{self._display_id_map[tid]}")
                annotated_image = self.label_annotator.annotate(annotated_image, detections, display_labels)
        else:
            if TRACKERS == 'Byte-Sort':
                detections = self.tracker.update_with_detections(detections)
            elif TRACKERS == 'Deepsort':
                detections = self.tracker.update(detections, frame=frame)
            annotated_image = self.box_annotator.annotate(annotated_image, detections)
            if self.use_track:
                annotated_image = self.trace_annotator.annotate(annotated_image, detections)
            tracker_id_labels = [str(tid) for tid in detections.tracker_id]
            annotated_image = self.label_annotator.annotate(annotated_image, detections, tracker_id_labels)
        self.after_frames.append(annotated_image)
        return annotated_image

    def Process_Video(self):
        sv.process_video(
            source_path=self.video_path,
            target_path=None,
            callback=self.callback,
            show_progress=True,
        )
        
    def stop(self):
        if self.play_timer.isActive():
            self.play_timer.stop()
            self.is_paused = True
            self.StopButton.setText("继续播放")
            self.textLog.append('<span style="color: orange;">视频已暂停</span>')
        else:
            if self.current_display_idx < len(self.after_frames):
                self.play_timer.start(1000 // DISPLAY_FPS)
                self.is_paused = False
                self.StopButton.setText("视频暂停")
                self.textLog.append('<span style="color: green;">视频继续播放</span>')
            else:
                self.current_display_idx = 0
                self.play_timer.stop()
                self.is_paused = False
                
    def clear(self):
        self.play_timer.stop()
        self.is_paused = False
        self.StopButton.setText("视频暂停")
        self.StopButton.setEnabled(False)
        
        self.lable_ori_video.clear()
        self.lable_after_video.clear()
        self.textLog.clear()
        self.ori_frames.clear()
        self.after_frames.clear()
        self.current_display_idx = 0

        # 重置按钮状态
        self.DetectButton.setEnabled(False)
        self.ClearButton.setEnabled(False)
        self.ModelButton.setEnabled(True)
        self.ImageButton.setEnabled(True)
        self.VideoButton.setEnabled(True)

if __name__ == '__main__':
    app = QtWidgets.QApplication(sys.argv)
    signal.signal(signal.SIGINT, signal.SIG_DFL)  # Ctrl+C

    window = MWindow()
    window.show()
    sys.exit(app.exec())
