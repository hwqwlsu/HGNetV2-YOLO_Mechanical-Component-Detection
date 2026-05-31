import sys
import argparse
import cv2
import os
import time
import yaml
from pathlib import Path

import numpy as np
import torch
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QPushButton, QLabel, QFileDialog,
    QVBoxLayout, QHBoxLayout, QWidget, QFrame, QGroupBox,
    QGraphicsDropShadowEffect
)
from PyQt5.QtGui import QPixmap, QImage, QColor, QPainter, QBrush, QPen
from PyQt5.QtCore import Qt

from ultralytics import YOLO

os.environ['QT_QPA_PLATFORM_PLUGIN_PATH'] = '/usr/lib/x86_64-linux-gnu/qt5/plugins/platforms'

CLASS_COLORS = [
    (255, 82, 82),  # Bearing
    (68, 138, 255),  # Bolt
    (255, 171, 64),  # Gear
    (105, 240, 174),  # Nut
]


def load_data_config(yaml_path="data.yaml"):
    with open(yaml_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


class Detector:
    def __init__(self, weight_path, class_names, conf=0.3, iou=0.5):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = YOLO(weight_path)
        self.model.to(self.device)
        self.class_names = class_names
        self.conf = conf
        self.iou = iou
        self.colors = CLASS_COLORS[:len(class_names)]

    def detect(self, img_bgr):
        results = self.model(
            img_bgr, verbose=False, conf=self.conf, iou=self.iou, device=self.device
        )
        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            return img_bgr, 0, {}

        boxes = result.boxes
        num = len(boxes.cls)
        counts = {}

        for i in range(num):
            cls_id = int(boxes.cls[i])
            conf = float(boxes.conf[i])
            x1, y1, x2, y2 = boxes.xyxy[i].cpu().numpy().astype(np.int32)

            color = self.colors[cls_id % len(self.colors)]
            counts[cls_id] = counts.get(cls_id, 0) + 1

            cv2.rectangle(img_bgr, (x1, y1), (x2, y2), color, 2)

            label = f"{self.class_names[cls_id]} {conf:.2f}"
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
            cv2.rectangle(img_bgr, (x1, y1 - th - baseline - 5), (x1 + tw + 5, y1), color, -1)
            cv2.putText(img_bgr, label, (x1 + 2, y1 - baseline - 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        cv2.putText(img_bgr, f"Total: {num}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)

        return img_bgr, num, counts


class StatusDot(QFrame):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedSize(8, 8)
        self._color = QColor("#22c55e")
        self.setStyleSheet("background: transparent;")

    def set_color(self, hex_color):
        self._color = QColor(hex_color)
        self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setBrush(QBrush(self._color))
        p.setPen(QPen(self._color.darker(120), 1))
        p.drawEllipse(1, 1, 6, 6)
        p.end()


class MainWindow(QMainWindow):
    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.video_active = False
        self.camera_active = False

        self.setWindowTitle("工业零件检测系统")
        self.setMinimumSize(1280, 840)
        self.resize(1400, 900)
        self.center_window()

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(16)

        layout.addWidget(self.build_left_panel(), 1)
        layout.addWidget(self.build_right_panel(), 3)

        self.setStyleSheet(self.load_styles())

    def add_shadow(self, widget, blur=14, x=0, y=3):
        effect = QGraphicsDropShadowEffect(self)
        effect.setBlurRadius(blur)
        effect.setXOffset(x)
        effect.setYOffset(y)
        effect.setColor(QColor(0, 0, 0, 55))
        widget.setGraphicsEffect(effect)

    def build_left_panel(self):
        panel = QFrame()
        panel.setObjectName("leftPanel")
        layout = QVBoxLayout(panel)
        layout.setSpacing(16)
        layout.setContentsMargins(18, 20, 18, 20)
        self.add_shadow(panel)

        title_box = QFrame()
        title_box.setObjectName("titleBox")
        tlayout = QVBoxLayout(title_box)
        tlayout.setContentsMargins(0, 0, 0, 10)
        tlayout.setSpacing(4)

        t1 = QLabel("控制面板")
        t1.setObjectName("panelTitle")
        t1.setAlignment(Qt.AlignCenter)
        tlayout.addWidget(t1)

        t2 = QLabel("Industrial Parts Detection")
        t2.setObjectName("panelSub")
        t2.setAlignment(Qt.AlignCenter)
        tlayout.addWidget(t2)

        layout.addWidget(title_box)

        mode_box = QGroupBox("检测模式")
        mode_box.setObjectName("groupBox")
        mlayout = QVBoxLayout(mode_box)
        mlayout.setSpacing(10)
        mlayout.setContentsMargins(14, 16, 14, 14)

        self.btn_image = QPushButton("  图片检测")
        self.btn_video = QPushButton("  视频检测")
        self.btn_camera = QPushButton("  摄像头检测")

        self.btn_image.setObjectName("btnPrimary")
        self.btn_video.setObjectName("btnSecondary")
        self.btn_camera.setObjectName("btnSecondary")

        for btn in (self.btn_image, self.btn_video, self.btn_camera):
            btn.setFixedHeight(44)
            btn.setCursor(Qt.PointingHandCursor)
            mlayout.addWidget(btn)

        self.btn_image.clicked.connect(self.on_image)
        self.btn_video.clicked.connect(self.on_video)
        self.btn_camera.clicked.connect(self.on_camera)

        mlayout.addStretch()
        layout.addWidget(mode_box)

        info_box = QGroupBox("系统状态")
        info_box.setObjectName("groupBox")
        ilayout = QVBoxLayout(info_box)
        ilayout.setSpacing(10)
        ilayout.setContentsMargins(14, 16, 14, 14)

        dev = "GPU" if torch.cuda.is_available() else "CPU"
        dev_color = "#2d7ff9" if torch.cuda.is_available() else "#ff9f43"
        ilayout.addLayout(self._info_row("运行设备", dev, dev_color))

        status_row = QHBoxLayout()
        status_row.setSpacing(6)
        sl = QLabel("当前状态")
        sl.setObjectName("infoText")
        self.status_dot = StatusDot()
        self.status_label = QLabel("就绪")
        self.status_label.setObjectName("statusLabel")
        status_row.addWidget(sl)
        status_row.addWidget(self.status_dot)
        status_row.addWidget(self.status_label)
        status_row.addStretch()
        ilayout.addLayout(status_row)

        ilayout.addStretch()
        layout.addWidget(info_box)

        count_box = QGroupBox("各类数量")
        count_box.setObjectName("groupBox")
        clayout = QVBoxLayout(count_box)
        clayout.setSpacing(10)
        clayout.setContentsMargins(14, 16, 14, 14)

        self.total_label = QLabel("0")
        self.total_label.setObjectName("totalCount")
        self.total_label.setAlignment(Qt.AlignCenter)
        clayout.addWidget(self.total_label)

        tl = QLabel("识别总数")
        tl.setObjectName("countUnit")
        tl.setAlignment(Qt.AlignCenter)
        clayout.addWidget(tl)

        clayout.addSpacing(6)

        self.class_labels = {}
        names = self.detector.class_names or []
        for i, name in enumerate(names):
            c = QColor(*CLASS_COLORS[i % len(CLASS_COLORS)])
            row = QHBoxLayout()
            dot = QLabel("●")
            dot.setStyleSheet(f"color: {c.name()}; font-size: 12px;")
            nl = QLabel(name)
            nl.setObjectName("infoText")
            vl = QLabel("0")
            vl.setObjectName("infoValue")
            self.class_labels[i] = vl
            row.addWidget(dot)
            row.addWidget(nl)
            row.addStretch()
            row.addWidget(vl)
            clayout.addLayout(row)

        clayout.addStretch()
        layout.addWidget(count_box)

        time_box = QGroupBox("推理耗时")
        time_box.setObjectName("groupBox")
        tmlayout = QVBoxLayout(time_box)
        tmlayout.setContentsMargins(14, 16, 14, 14)

        self.time_label = QLabel("-- ms")
        self.time_label.setObjectName("timeValue")
        self.time_label.setAlignment(Qt.AlignCenter)
        tmlayout.addWidget(self.time_label)

        tmlayout.addStretch()
        layout.addWidget(time_box)

        layout.addStretch()
        return panel

    def _info_row(self, label, value, color="#7d8594"):
        row = QHBoxLayout()
        row.setSpacing(8)
        l = QLabel(label)
        l.setObjectName("infoText")
        v = QLabel(value)
        v.setObjectName("infoValue")
        v.setStyleSheet(f"color: {color};")
        row.addWidget(l)
        row.addWidget(v)
        row.addStretch()
        return row

    def build_right_panel(self):
        panel = QFrame()
        panel.setObjectName("rightPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(16)
        self.add_shadow(panel)

        header = QFrame()
        header.setObjectName("headerBox")
        hlayout = QHBoxLayout(header)
        hlayout.setContentsMargins(0, 0, 0, 10)

        hv = QVBoxLayout()
        hv.setSpacing(3)
        mt = QLabel("工业零件检测系统")
        mt.setObjectName("mainTitle")
        st = QLabel("基于 YOLO 的实时目标识别与分类")
        st.setObjectName("subTitle")
        hv.addWidget(mt)
        hv.addWidget(st)

        hlayout.addLayout(hv)
        hlayout.addStretch()

        ver = QLabel("v1.0")
        ver.setObjectName("versionTag")
        ver.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hlayout.addWidget(ver)

        layout.addWidget(header)

        self.img_frame = QFrame()
        self.img_frame.setObjectName("imgFrame")
        fl = QVBoxLayout(self.img_frame)
        fl.setContentsMargins(10, 10, 10, 10)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumSize(800, 520)
        self.img_label.setText("请点击左侧按钮，选择图片、视频或启动摄像头")
        self.img_label.setObjectName("placeholder")
        fl.addWidget(self.img_label)

        layout.addWidget(self.img_frame, 1)

        footer = QFrame()
        footer.setObjectName("footerBox")
        flayout = QHBoxLayout(footer)
        flayout.setContentsMargins(0, 6, 0, 0)
        flayout.setSpacing(14)

        tips = ["图片: JPG / PNG / BMP", "视频: MP4 / AVI", "模型: YOLO11"]
        for txt in tips:
            lbl = QLabel(txt)
            lbl.setObjectName("tipLabel")
            flayout.addWidget(lbl)
        flayout.addStretch()

        layout.addWidget(footer)
        return panel

    def load_styles(self):
        return """
            QMainWindow {
                background-color: #0f1115;
            }
            QWidget {
                font-family: "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
            }

            #leftPanel {
                background-color: #181b21;
                border-radius: 8px;
                border: 1px solid #252a32;
            }
            #titleBox {
                border-bottom: 1px solid #252a32;
            }
            #panelTitle {
                font-size: 18px;
                font-weight: 700;
                color: #e1e3e6;
            }
            #panelSub {
                font-size: 10px;
                color: #5a6270;
                letter-spacing: 1px;
            }

            QGroupBox {
                font-size: 12px;
                font-weight: 600;
                color: #6c7689;
                border: 1px solid #252a32;
                border-radius: 5px;
                margin-top: 8px;
                padding-top: 6px;
                background-color: #1e222b;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            #groupBox {
                background-color: #1e222b;
            }

            QPushButton {
                border-radius: 5px;
                font-size: 13px;
                font-weight: 600;
                padding-left: 14px;
                padding-right: 14px;
                border: none;
            }
            #btnPrimary {
                background-color: #2d7ff9;
                color: #ffffff;
            }
            #btnPrimary:hover {
                background-color: #4691ff;
            }
            #btnPrimary:pressed {
                background-color: #1a6de8;
            }
            #btnSecondary {
                background-color: #252a32;
                color: #9aa3b2;
                border: 1px solid #2f3541;
            }
            #btnSecondary:hover {
                background-color: #2f3541;
                color: #c5cbd3;
                border: 1px solid #3b4252;
            }
            #btnSecondary:pressed {
                background-color: #1e222b;
            }

            #infoText {
                font-size: 12px;
                color: #6c7689;
                font-weight: 500;
            }
            #infoValue {
                font-size: 12px;
                font-weight: 600;
                color: #c5cbd3;
            }
            #statusLabel {
                font-size: 12px;
                color: #22c55e;
                font-weight: 600;
            }
            #statusLabel[status="running"] {
                color: #ff9f43;
            }
            #statusLabel[status="error"] {
                color: #ef4444;
            }

            #totalCount {
                font-size: 36px;
                font-weight: 700;
                color: #e1e3e6;
            }
            #countUnit {
                font-size: 11px;
                color: #5a6270;
                letter-spacing: 1px;
            }
            #timeValue {
                font-size: 20px;
                font-weight: 700;
                color: #2d7ff9;
            }

            #rightPanel {
                background-color: #181b21;
                border-radius: 8px;
                border: 1px solid #252a32;
            }
            #headerBox {
                border-bottom: 1px solid #252a32;
            }
            #mainTitle {
                font-size: 20px;
                font-weight: 700;
                color: #e1e3e6;
            }
            #subTitle {
                font-size: 12px;
                color: #5a6270;
                font-weight: 400;
            }
            #versionTag {
                font-size: 11px;
                color: #4b5263;
                font-weight: 600;
                background-color: #0f1115;
                padding: 3px 10px;
                border-radius: 4px;
            }

            #imgFrame {
                background-color: #0f1115;
                border: 1px solid #252a32;
                border-radius: 5px;
            }
            #placeholder {
                color: #4b5263;
                font-size: 14px;
                font-weight: 500;
            }

            #footerBox {
                border-top: 1px solid #252a32;
            }
            #tipLabel {
                font-size: 11px;
                color: #4b5263;
                background-color: #0f1115;
                padding: 4px 10px;
                border-radius: 4px;
            }
        """

    def center_window(self):
        screen = QApplication.desktop().screenGeometry()
        size = self.geometry()
        self.move((screen.width() - size.width()) // 2,
                  (screen.height() - size.height()) // 2)

    def set_status(self, text, status="normal"):
        self.status_label.setText(text)
        self.status_label.setProperty("status", status)
        self.status_label.style().unpolish(self.status_label)
        self.status_label.style().polish(self.status_label)

        cmap = {"normal": "#22c55e", "running": "#ff9f43", "error": "#ef4444"}
        self.status_dot.set_color(cmap.get(status, "#22c55e"))
        QApplication.processEvents()

    def reset_btn(self, btn, text):
        btn.setText(text)
        btn.setObjectName("btnSecondary")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def active_btn(self, btn, text):
        btn.setText(text)
        btn.setObjectName("btnPrimary")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def show_image(self, img_bgr):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        h, w, ch = img_rgb.shape
        qt_img = QImage(img_rgb.data, w, h, ch * w, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_img)

        lw = self.img_label.width() - 20
        lh = self.img_label.height() - 20
        scaled = pixmap.scaled(lw, lh, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.img_label.setPixmap(scaled)
        self.img_label.setObjectName("")
        self.img_label.setStyleSheet("")

    def update_counts(self, total, counts):
        self.total_label.setText(str(total))
        for cls_id, lbl in self.class_labels.items():
            lbl.setText(str(counts.get(cls_id, 0)))

    def on_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp)"
        )
        if not path:
            return

        self.set_status("检测中...", "running")
        t0 = time.time()

        img = cv2.imread(path)
        if img is None:
            self.set_status("读取失败", "error")
            return

        out, total, counts = self.detector.detect(img)
        self.show_image(out)
        self.update_counts(total, counts)
        self.time_label.setText(f"{(time.time() - t0) * 1000:.1f} ms")
        self.set_status("检测完成", "normal")

    def _play_stream(self, cap, btn, attr, stop_txt, start_txt):
        self.active_btn(btn, stop_txt)
        self.set_status("检测运行中...", "running")

        while getattr(self, attr):
            ret, frame = cap.read()
            if not ret:
                break

            out, total, counts = self.detector.detect(frame)
            self.show_image(out)
            self.update_counts(total, counts)

            QApplication.processEvents()

        cap.release()
        self.reset_btn(btn, start_txt)
        self.set_status("检测结束", "normal")

    def on_video(self):
        if self.video_active:
            self.video_active = False
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "选择视频", "", "Videos (*.mp4 *.avi *.mov *.mkv)"
        )
        if not path:
            return

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            self.set_status("无法打开视频", "error")
            return

        self.video_active = True
        self._play_stream(cap, self.btn_video, "video_active",
                          "  停止检测", "  视频检测")

    def on_camera(self):
        if self.camera_active:
            self.camera_active = False
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            self.set_status("摄像头打开失败", "error")
            return

        self.camera_active = True
        self._play_stream(cap, self.btn_camera, "camera_active",
                          "  停止摄像头", "  摄像头检测")


def main():
    parser = argparse.ArgumentParser(description="工业零件检测系统")
    parser.add_argument('--weights', type=str, default='runs/ablation/5_hgnetv2_imnam_imciou/weights/best.pt',
                        help='模型权重路径')
    parser.add_argument('--data', type=str, default='data.yaml',
                        help='数据集配置文件')
    parser.add_argument('--conf', type=float, default=0.3,
                        help='置信度阈值')
    parser.add_argument('--iou', type=float, default=0.5,
                        help='IoU阈值')
    args = parser.parse_args()

    cfg = load_data_config(args.data)
    names = cfg.get('names', ['object'])

    if not Path(args.weights).exists():
        print(f"错误: 权重文件不存在: {args.weights}")
        sys.exit(1)

    detector = Detector(args.weights, names, conf=args.conf, iou=args.iou)

    app = QApplication(sys.argv)
    window = MainWindow(detector)
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
