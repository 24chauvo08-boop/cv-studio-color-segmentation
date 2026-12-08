"""
Module `ui/main_window.py`
Thiết kế giao diện người dùng (UI/UX) hiện đại với PyQt5:
- Hỗ trợ chuyển đổi Dark Theme / Light Theme bằng QSS Stylesheet.
- Chia làm 3 Tab chính:
  + Tab 1: Không gian màu & Kênh màu (Color Models & Channels) - RGB, CMY, CMYK, HSV.
  + Tab 2: Phân đoạn màu (Color Segmentation) - Realtime Sliders cho RGB và HSV.
  + Tab 3: So sánh kết quả (Comparison) - Đặt cạnh nhau Ảnh gốc, RGB, HSV kèm phân tích học thuật.
"""

import os
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np
from PyQt5.QtCore import QRectF, Qt, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QIcon, QImage, QPainter, QPainterPath, QPen, QPixmap
from PyQt5.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)


# =============================================================================
# BẢNG STYLE QSS HIỆN ĐẠI (DARK MODE & LIGHT MODE)
# =============================================================================

DARK_STYLE_QSS = """
QMainWindow, QWidget#centralWidget {
    background-color: #121212;
    color: #e5e5e5;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}
QLabel {
    color: #d4d4d4;
}
QLabel#appTitle {
    color: #d4d4d4;
    font-weight: bold;
}
QLabel#fieldLabel {
    color: #d4d4d4;
    font-weight: 600;
}
QLabel#statusSubtitle {
    color: #a3a3a3;
    font-size: 12px;
}
QFrame#headerFrame {
    background-color: #1e1e1e;
    border: 1px solid #2e2e2e;
    border-radius: 10px;
}
QFrame#toolbarFrame, QFrame#infoBanner {
    background-color: #1e1e1e;
    border: 1px solid #2e2e2e;
    border-radius: 8px;
}
QFrame#imageCard {
    background-color: #1e1e1e;
    border: 1px solid #2e2e2e;
    border-radius: 10px;
}
QLabel#cardTitle {
    color: #38bdf8;
    font-weight: bold;
    font-size: 13px;
    padding: 4px 8px;
    background-color: #141414;
    border-radius: 6px;
}
QLabel#imageViewport {
    background-color: #0a0a0a;
    border: 1px solid #262626;
    border-radius: 6px;
    color: #737373;
}
QLabel#analysisBox {
    background-color: #141414;
    border: 1px solid #2e2e2e;
    border-radius: 8px;
    padding: 10px;
    color: #d4d4d4;
    font-size: 12.5px;
}
QGroupBox {
    background-color: #1e1e1e;
    border: 1px solid #2e2e2e;
    border-radius: 10px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #f5f5f5;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: #38bdf8;
}
QTabWidget::pane {
    border: 1px solid #2e2e2e;
    border-radius: 10px;
    background-color: #121212;
    top: -1px;
}
QTabBar::tab {
    background-color: #1e1e1e;
    color: #d4d4d4;
    border: 1px solid #2e2e2e;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 9px 24px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #0284c7;
    color: #ffffff;
    border-color: #0284c7;
}
QTabBar::tab:hover:!selected {
    background-color: #2d2d2d;
    color: #f5f5f5;
}
QPushButton {
    background-color: #0284c7;
    color: #ffffff;
    border: none;
    border-radius: 7px;
    padding: 7px 15px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #0369a1;
}
QPushButton:pressed {
    background-color: #075985;
}
QPushButton#secondaryBtn {
    background-color: #2d2d2d;
    color: #e5e5e5;
    border: 1px solid #3f3f3f;
}
QPushButton#secondaryBtn:hover {
    background-color: #3f3f3f;
}
QPushButton#presetBtn {
    background-color: #1e1e1e;
    color: #d4d4d4;
    border: 1px solid #3f3f3f;
    border-radius: 5px;
    padding: 4px 9px;
    font-size: 11.5px;
}
QPushButton#presetBtn:hover {
    background-color: #0284c7;
    color: #ffffff;
    border-color: #38bdf8;
}
QComboBox {
    background-color: #141414;
    color: #f5f5f5;
    border: 1px solid #3f3f3f;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
    min-width: 140px;
}
QComboBox:hover {
    border-color: #38bdf8;
}
QComboBox QAbstractItemView {
    background-color: #1e1e1e;
    color: #f5f5f5;
    selection-background-color: #0284c7;
    border: 1px solid #3f3f3f;
}
QCheckBox {
    color: #e5e5e5;
    spacing: 8px;
    font-weight: 500;
}
QSlider::groove:horizontal {
    border: 1px solid #2e2e2e;
    height: 6px;
    background: #141414;
    margin: 2px 0;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #38bdf8;
    border: 2px solid #ffffff;
    width: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #7dd3fc;
}
QSplitter::handle {
    background-color: transparent;
}
QLabel#verdictBanner {
    background-color: #14261c;
    border: 1px solid #22c55e;
    border-radius: 7px;
    padding: 7px 10px;
    color: #86efac;
    font-weight: bold;
    font-size: 12.5px;
}
QTableWidget {
    background-color: #141414;
    alternate-background-color: #1b1b1b;
    color: #e5e5e5;
    border: 1px solid #2e2e2e;
    border-radius: 7px;
    gridline-color: #262626;
    font-size: 12px;
    selection-background-color: #0284c7;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #242424;
    color: #38bdf8;
    font-weight: bold;
    font-size: 11.5px;
    padding: 5px 4px;
    border: none;
    border-bottom: 1px solid #38bdf8;
    border-right: 1px solid #2e2e2e;
}
QScrollArea#conclusionScroll {
    background-color: #141414;
    border: 1px solid #2e2e2e;
    border-radius: 7px;
}
QWidget#conclusionScrollContent {
    background-color: #141414;
}
"""

LIGHT_STYLE_QSS = """
QMainWindow, QWidget#centralWidget {
    background-color: #f1f5f9;
    color: #1e293b;
    font-family: "Segoe UI", "Inter", Arial, sans-serif;
    font-size: 13px;
}
QLabel {
    color: #1e293b;
}
QLabel#appTitle {
    color: #0f172a;
    font-weight: bold;
}
QLabel#fieldLabel {
    color: #1e293b;
    font-weight: 600;
}
QLabel#statusSubtitle {
    color: #64748b;
    font-size: 12px;
}
QCheckBox {
    color: #1e293b;
    spacing: 8px;
    font-weight: 500;
}
QFrame#headerFrame, QFrame#toolbarFrame, QFrame#infoBanner, QFrame#imageCard {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
}
QLabel#cardTitle {
    color: #0369a1;
    font-weight: bold;
    font-size: 13px;
    padding: 4px 8px;
    background-color: #e0f2fe;
    border-radius: 6px;
}
QLabel#imageViewport {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    color: #64748b;
}
QLabel#analysisBox {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    padding: 10px;
    color: #334155;
    font-size: 12.5px;
}
QGroupBox {
    background-color: #ffffff;
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
    color: #0f172a;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 14px;
    padding: 0 6px;
    color: #0284c7;
}
QTabWidget::pane {
    border: 1px solid #cbd5e1;
    border-radius: 10px;
    background-color: #f1f5f9;
    top: -1px;
}
QTabBar::tab {
    background-color: #e2e8f0;
    color: #475569;
    border: 1px solid #cbd5e1;
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 9px 24px;
    margin-right: 4px;
}
QTabBar::tab:selected {
    background-color: #0284c7;
    color: #ffffff;
    border-color: #0284c7;
}
QPushButton {
    background-color: #0284c7;
    color: #ffffff;
    border: none;
    border-radius: 7px;
    padding: 7px 15px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #0369a1;
}
QPushButton#secondaryBtn, QPushButton#presetBtn {
    background-color: #f1f5f9;
    color: #1e293b;
    border: 1px solid #94a3b8;
}
QPushButton#secondaryBtn:hover, QPushButton#presetBtn:hover {
    background-color: #0284c7;
    color: #ffffff;
}
QComboBox {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #94a3b8;
    border-radius: 7px;
    padding: 6px 12px;
    font-weight: 600;
    min-width: 140px;
}
QSlider::groove:horizontal {
    border: 1px solid #cbd5e1;
    height: 6px;
    background: #e2e8f0;
    margin: 2px 0;
    border-radius: 3px;
}
QSlider::sub-page:horizontal {
    background: #0284c7;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #0284c7;
    border: 2px solid #ffffff;
    width: 14px;
    margin: -5px 0;
    border-radius: 8px;
}
QLabel#verdictBanner {
    background-color: #ecfdf5;
    border: 1px solid #10b981;
    border-radius: 7px;
    padding: 7px 10px;
    color: #065f46;
    font-weight: bold;
    font-size: 12.5px;
}
QTableWidget {
    background-color: #ffffff;
    alternate-background-color: #f8fafc;
    color: #1e293b;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
    gridline-color: #e2e8f0;
    font-size: 12px;
    selection-background-color: #0284c7;
    selection-color: #ffffff;
}
QHeaderView::section {
    background-color: #e0f2fe;
    color: #0369a1;
    font-weight: bold;
    font-size: 11.5px;
    padding: 5px 4px;
    border: none;
    border-bottom: 1px solid #0284c7;
    border-right: 1px solid #cbd5e1;
}
QScrollArea#conclusionScroll {
    background-color: #f8fafc;
    border: 1px solid #cbd5e1;
    border-radius: 7px;
}
QWidget#conclusionScrollContent {
    background-color: #f8fafc;
}
"""


# =============================================================================
# WIDGET HIỂN THỊ KHUNG ẢNH TỰ ĐỘNG CO GIÃN (IMAGE CARD WIDGET)
# =============================================================================

class ImageCardWidget(QFrame):
    """
    Khung hiển thị ảnh kèm tiêu đề, hỗ trợ tự động co giãn (Responsive Scaling)
    giữ nguyên tỷ lệ khung hình khi cửa sổ thay đổi kích thước.
    """

    def __init__(self, title: str = "Image", min_height: int = 180, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("imageCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._current_pixmap: Optional[QPixmap] = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.title_label = QLabel(title)
        self.title_label.setObjectName("cardTitle")
        self.title_label.setAlignment(Qt.AlignCenter)
        self.title_label.setFixedHeight(28)

        self.image_label = QLabel("Chưa có dữ liệu ảnh")
        self.image_label.setObjectName("imageViewport")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(180, min_height)
        self.image_label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)

        layout.addWidget(self.title_label)
        layout.addWidget(self.image_label, stretch=1)

    def set_title(self, title: str) -> None:
        self.title_label.setText(title)

    def set_image(self, img_array: Optional[np.ndarray]) -> None:
        """
        Nhận mảng NumPy (Grayscale 2D hoặc RGB 3D) và cập nhật lên QLabel.
        Sử dụng `np.ascontiguousarray` để đảm bảo bộ nhớ liên tục không bị lệch dòng pixel.
        """
        if img_array is None:
            self._current_pixmap = None
            self.image_label.setPixmap(QPixmap())
            self.image_label.setText("Chưa có dữ liệu ảnh")
            return

        arr = np.ascontiguousarray(img_array)
        if arr.ndim == 2:
            h, w = arr.shape
            bytes_per_line = int(arr.strides[0])
            q_img = QImage(arr.data, w, h, bytes_per_line, QImage.Format_Grayscale8)
        elif arr.ndim == 3 and arr.shape[2] == 3:
            h, w, _ = arr.shape
            bytes_per_line = int(arr.strides[0])
            q_img = QImage(arr.data, w, h, bytes_per_line, QImage.Format_RGB888)
        else:
            raise ValueError(f"Định dạng mảng ảnh không được hỗ trợ: shape={arr.shape}")

        self._current_pixmap = QPixmap.fromImage(q_img.copy())
        self._rescale_pixmap()

    def _rescale_pixmap(self) -> None:
        if self._current_pixmap is not None and not self._current_pixmap.isNull():
            target_size = self.image_label.size()
            if target_size.width() > 10 and target_size.height() > 10:
                scaled = self._current_pixmap.scaled(
                    target_size, Qt.KeepAspectRatio, Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._rescale_pixmap()


# =============================================================================
# WIDGET NHÓM SLIDER CHỈNH NGƯỠNG MÀU (COLOR THRESHOLD SLIDER PANEL)
# =============================================================================

class ChannelSliderRow(QWidget):
    """Một dòng thanh trượt đơn (ví dụ: R_min hoặc H_max) kèm nhãn hiển thị giá trị."""

    valueChanged = pyqtSignal(int)

    def __init__(self, label_text: str, min_val: int, max_val: int, init_val: int, parent: Optional[QWidget] = None):
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setSpacing(8)

        self.name_label = QLabel(label_text)
        self.name_label.setObjectName("fieldLabel")
        self.name_label.setFixedWidth(68)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(min_val, max_val)
        self.slider.setValue(init_val)

        self.val_label = QLabel(str(init_val))
        self.val_label.setFixedWidth(36)
        self.val_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.val_label.setStyleSheet("font-weight: bold; color: #38bdf8;")

        self.slider.valueChanged.connect(self._on_slider_moved)

        layout.addWidget(self.name_label)
        layout.addWidget(self.slider, stretch=1)
        layout.addWidget(self.val_label)

    def _on_slider_moved(self, val: int) -> None:
        self.val_label.setText(str(val))
        self.valueChanged.emit(val)

    def value(self) -> int:
        return self.slider.value()

    def set_value_silent(self, val: int) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(val)
        self.val_label.setText(str(val))
        self.slider.blockSignals(False)


# =============================================================================
# CỬA SỔ CHÍNH CỦA ỨNG DỤNG (MAIN WINDOW)
# =============================================================================

class MainWindow(QMainWindow):
    """
    Giao diện chính của ứng dụng Phân tích Không gian Màu & Phân đoạn Ảnh.
    Tách biệt hoàn toàn phần hiển thị với logic tính toán trong `core/image_ops.py`.
    """

    # Signals phát ra cho Controller (`main.py`) xử lý
    load_image_requested = pyqtSignal(str)
    sample_image_requested = pyqtSignal()
    color_model_changed = pyqtSignal(str, bool)
    segmentation_params_changed = pyqtSignal()
    channel_comparison_changed = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("CV Studio — Chuyển Đổi Không Gian Màu & Phân Đoạn Ảnh (RGB / CMY / CMYK / HSV)")
        self.resize(1380, 860)
        self.setMinimumSize(1080, 720)

        self._logo_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "assets",
            "logo.png",
        )
        if os.path.exists(self._logo_path):
            self.setWindowIcon(QIcon(self._logo_path))

        self._is_dark_mode = True
        self._build_ui()
        self.apply_theme(dark_mode=True)

    @staticmethod
    def _create_rounded_logo_pixmap(
        logo_path: str,
        target_w: int = 54,
        target_h: int = 46,
        radius: int = 8,
    ) -> Optional[QPixmap]:
        """Tạo QPixmap bo góc mượt kèm viền ánh kim cho logo hiển thị trên Header."""
        if not os.path.exists(logo_path):
            return None
        src = QPixmap(logo_path)
        if src.isNull():
            return None

        scaled = src.scaled(
            target_w,
            target_h,
            Qt.KeepAspectRatioByExpanding,
            Qt.SmoothTransformation,
        )
        # Căn giữa nếu tỷ lệ chênh lệch nhẹ
        x_off = max(0, (scaled.width() - target_w) // 2)
        y_off = max(0, (scaled.height() - target_h) // 2)
        cropped = scaled.copy(x_off, y_off, target_w, target_h)

        rounded = QPixmap(target_w, target_h)
        rounded.fill(Qt.transparent)

        painter = QPainter(rounded)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        rect = QRectF(0.75, 0.75, target_w - 1.5, target_h - 1.5)
        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)

        painter.setClipPath(path)
        painter.drawPixmap(0, 0, cropped)

        # Vẽ viền ánh kim (Gold border) đồng điệu với logo TH
        painter.setClipping(False)
        pen = QPen(QColor("#d4af37"))
        pen.setWidthF(1.3)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(rect, radius, radius)
        painter.end()

        return rounded

    # -------------------------------------------------------------------------
    # KHỞI TẠO GIAO DIỆN TỔNG THỂ
    # -------------------------------------------------------------------------

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("centralWidget")
        self.setCentralWidget(central)

        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 12, 14, 12)
        root_layout.setSpacing(10)

        # 1. Header Bar
        header_frame = self._create_header_bar()
        root_layout.addWidget(header_frame)

        # 2. Tab Widget chính gồm 3 Tab theo đúng yêu cầu
        self.tab_widget = QTabWidget()
        self.tab_widget.tabBar().setFont(QFont("Segoe UI", 10, QFont.DemiBold))
        self.tab_channels = self._create_tab1_color_models()
        self.tab_segmentation = self._create_tab2_segmentation()
        self.tab_comparison = self._create_tab3_comparison()

        self.tab_widget.addTab(self.tab_channels, "  🎨 Tab 1: Không Gian Màu && Kênh Màu (RGB / CMY / CMYK / HSV)  ")
        self.tab_widget.addTab(self.tab_segmentation, "  ✂️ Tab 2: Phân Đoạn Màu Realtime (RGB vs HSV)  ")
        self.tab_widget.addTab(self.tab_comparison, "  📊 Tab 3: So Sánh Từng Kênh Màu && 4 Hệ Màu (Comparison)  ")

        root_layout.addWidget(self.tab_widget, stretch=1)

    def _create_header_bar(self) -> QFrame:
        header = QFrame()
        header.setObjectName("headerFrame")
        layout = QHBoxLayout(header)
        layout.setContentsMargins(16, 10, 16, 10)
        layout.setSpacing(14)

        # Logo thương hiệu TH ở góc trái Header
        self.logo_label = QLabel()
        self.logo_label.setObjectName("headerLogo")
        self.logo_label.setAlignment(Qt.AlignCenter)
        logo_pix = self._create_rounded_logo_pixmap(self._logo_path, target_w=54, target_h=46, radius=8)
        if logo_pix is not None:
            self.logo_label.setPixmap(logo_pix)
            self.logo_label.setFixedSize(54, 46)
            layout.addWidget(self.logo_label)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        app_title = QLabel("Chuyển đổi và phân tích ảnh theo các mô hình màu")
        app_title.setObjectName("appTitle")
        app_title.setFont(QFont("Segoe UI", 13, QFont.Bold))
        self.status_subtitle = QLabel("Đang sử dụng ảnh mẫu 3D tổng hợp — Sẵn sàng phân tích")
        self.status_subtitle.setObjectName("statusSubtitle")
        title_col.addWidget(app_title)
        title_col.addWidget(self.status_subtitle)

        self.btn_header_load = QPushButton("📂 Load Image (Tải Ảnh)")
        self.btn_header_load.setCursor(Qt.PointingHandCursor)
        self.btn_header_load.clicked.connect(self._prompt_open_image)

        self.btn_sample_img = QPushButton("🔮 Ảnh Mẫu 3D (Demo)")
        self.btn_sample_img.setObjectName("secondaryBtn")
        self.btn_sample_img.setCursor(Qt.PointingHandCursor)
        self.btn_sample_img.clicked.connect(self.sample_image_requested.emit)

        self.btn_toggle_theme = QPushButton("☀️ Light Mode")
        self.btn_toggle_theme.setObjectName("secondaryBtn")
        self.btn_toggle_theme.setCursor(Qt.PointingHandCursor)
        self.btn_toggle_theme.clicked.connect(self._on_toggle_theme)

        layout.addLayout(title_col, stretch=1)
        layout.addWidget(self.btn_header_load)
        layout.addWidget(self.btn_sample_img)
        layout.addWidget(self.btn_toggle_theme)
        return header

    # -------------------------------------------------------------------------
    # TAB 1: KHÔNG GIAN MÀU & KÊNH MÀU (COLOR MODELS & CHANNELS)
    # -------------------------------------------------------------------------

    def _create_tab1_color_models(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(10)

        # Thanh công cụ điều khiển Tab 1
        toolbar = QFrame()
        toolbar.setObjectName("toolbarFrame")
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 8, 14, 8)
        tb_layout.setSpacing(14)

        self.btn_tab1_load = QPushButton("📂 Load Image")
        self.btn_tab1_load.setCursor(Qt.PointingHandCursor)
        self.btn_tab1_load.clicked.connect(self._prompt_open_image)

        lbl_model = QLabel("Chọn Mô Hình Màu:")
        lbl_model.setObjectName("fieldLabel")

        self.combo_color_model = QComboBox()
        self.combo_color_model.addItems(["RGB", "CMY", "CMYK", "HSV"])
        self.combo_color_model.currentTextChanged.connect(self._emit_color_model_change)

        self.chk_color_mapped = QCheckBox("Hiển thị màu đặc trưng từng kênh (Color-Mapped)")
        self.chk_color_mapped.setChecked(True)
        self.chk_color_mapped.toggled.connect(self._emit_color_model_change)

        tb_layout.addWidget(self.btn_tab1_load)
        tb_layout.addWidget(lbl_model)
        tb_layout.addWidget(self.combo_color_model)
        tb_layout.addWidget(self.chk_color_mapped)
        tb_layout.addStretch(1)

        # Grid Layout hiển thị Ảnh gốc + Các kênh màu
        self.channels_grid_widget = QWidget()
        self.channels_grid = QGridLayout(self.channels_grid_widget)
        self.channels_grid.setContentsMargins(0, 0, 0, 0)
        self.channels_grid.setSpacing(10)

        # Khởi tạo sẵn 5 ImageCardWidget (1 Ảnh gốc + tối đa 4 kênh C, M, Y, K)
        self.card_tab1_original = ImageCardWidget("Ảnh Gốc (Original RGB)")
        self.channel_cards: List[ImageCardWidget] = [
            ImageCardWidget(f"Kênh {i+1}") for i in range(4)
        ]

        layout.addWidget(toolbar)
        layout.addWidget(self.channels_grid_widget, stretch=1)
        return page

    # -------------------------------------------------------------------------
    # TAB 2: PHÂN ĐOẠN MÀU (COLOR SEGMENTATION)
    # -------------------------------------------------------------------------

    def _create_tab2_segmentation(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # Thanh Preset chọn nhanh ngưỡng màu mẫu để kiểm nghiệm tức thì
        preset_bar = QFrame()
        preset_bar.setObjectName("toolbarFrame")
        p_layout = QHBoxLayout(preset_bar)
        p_layout.setContentsMargins(12, 6, 12, 6)
        p_layout.setSpacing(8)

        lbl_preset = QLabel("⚡ Bộ ngưỡng màu gợi ý nhanh (Presets):")
        lbl_preset.setObjectName("fieldLabel")
        p_layout.addWidget(lbl_preset)

        presets = [
            ("🔴 Lọc Màu Đỏ (Red)", (140, 255, 0, 95, 0, 95), (165, 12, 80, 255, 60, 255)),
            ("🟢 Lọc Màu Lục (Green)", (0, 95, 110, 255, 0, 105), (38, 82, 70, 255, 50, 255)),
            ("🔵 Lọc Màu Lam (Blue)", (0, 90, 50, 175, 140, 255), (98, 128, 80, 255, 60, 255)),
            ("🟡 Lọc Màu Vàng (Yellow)", (150, 255, 140, 255, 0, 95), (20, 36, 80, 255, 60, 255)),
            ("💠 Lọc Màu Cyan", (0, 90, 140, 255, 140, 255), (83, 98, 80, 255, 60, 255)),
            ("🔄 Mở Rộng Toàn Dải (Reset)", (0, 255, 0, 255, 0, 255), (0, 179, 0, 255, 0, 255)),
        ]

        for name, rgb_vals, hsv_vals in presets:
            btn = QPushButton(name)
            btn.setObjectName("presetBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(
                lambda checked=False, r=rgb_vals, h=hsv_vals: self.apply_segmentation_preset(r, h)
            )
            p_layout.addWidget(btn)
        p_layout.addStretch(1)

        # Splitter chia 2 cột: Cột Trái (RGB) và Cột Phải (HSV)
        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)

        # --- CỘT TRÁI: PHÂN ĐOẠN KHÔNG GIAN RGB ---
        rgb_group = QGroupBox("PHÂN ĐOẠN TRÊN KHÔNG GIAN MÀU RGB (R, G, B ∈ [0..255])")
        rgb_layout = QVBoxLayout(rgb_group)
        rgb_layout.setSpacing(6)

        self.slider_r_min = ChannelSliderRow("R_min:", 0, 255, 140)
        self.slider_r_max = ChannelSliderRow("R_max:", 0, 255, 255)
        self.slider_g_min = ChannelSliderRow("G_min:", 0, 255, 0)
        self.slider_g_max = ChannelSliderRow("G_max:", 0, 255, 95)
        self.slider_b_min = ChannelSliderRow("B_min:", 0, 255, 0)
        self.slider_b_max = ChannelSliderRow("B_max:", 0, 255, 95)

        for s in (
            self.slider_r_min, self.slider_r_max,
            self.slider_g_min, self.slider_g_max,
            self.slider_b_min, self.slider_b_max,
        ):
            s.valueChanged.connect(self._on_any_slider_changed)
            rgb_layout.addWidget(s)

        rgb_imgs_layout = QHBoxLayout()
        self.card_rgb_mask = ImageCardWidget("RGB Mask (cv2.inRange)", min_height=190)
        self.card_rgb_result = ImageCardWidget("RGB Result (cv2.bitwise_and)", min_height=190)
        rgb_imgs_layout.addWidget(self.card_rgb_mask)
        rgb_imgs_layout.addWidget(self.card_rgb_result)

        self.lbl_rgb_metrics = QLabel("Thống kê RGB: --")
        self.lbl_rgb_metrics.setObjectName("analysisBox")
        self.lbl_rgb_metrics.setWordWrap(True)

        rgb_layout.addLayout(rgb_imgs_layout, stretch=1)
        rgb_layout.addWidget(self.lbl_rgb_metrics)

        # --- CỘT PHẢI: PHÂN ĐOẠN KHÔNG GIAN HSV ---
        hsv_group = QGroupBox("PHÂN ĐOẠN TRÊN KHÔNG GIAN MÀU HSV (H ∈ [0..179], S, V ∈ [0..255])")
        hsv_layout = QVBoxLayout(hsv_group)
        hsv_layout.setSpacing(6)

        self.slider_h_min = ChannelSliderRow("H_min:", 0, 179, 165)
        self.slider_h_max = ChannelSliderRow("H_max:", 0, 179, 12)
        self.slider_s_min = ChannelSliderRow("S_min:", 0, 255, 80)
        self.slider_s_max = ChannelSliderRow("S_max:", 0, 255, 255)
        self.slider_v_min = ChannelSliderRow("V_min:", 0, 255, 60)
        self.slider_v_max = ChannelSliderRow("V_max:", 0, 255, 255)

        for s in (
            self.slider_h_min, self.slider_h_max,
            self.slider_s_min, self.slider_s_max,
            self.slider_v_min, self.slider_v_max,
        ):
            s.valueChanged.connect(self._on_any_slider_changed)
            hsv_layout.addWidget(s)

        hsv_imgs_layout = QHBoxLayout()
        self.card_hsv_mask = ImageCardWidget("HSV Mask (cv2.inRange)", min_height=190)
        self.card_hsv_result = ImageCardWidget("HSV Result (cv2.bitwise_and)", min_height=190)
        hsv_imgs_layout.addWidget(self.card_hsv_mask)
        hsv_imgs_layout.addWidget(self.card_hsv_result)

        self.lbl_hsv_metrics = QLabel("Thống kê HSV: --")
        self.lbl_hsv_metrics.setObjectName("analysisBox")
        self.lbl_hsv_metrics.setWordWrap(True)

        hsv_layout.addLayout(hsv_imgs_layout, stretch=1)
        hsv_layout.addWidget(self.lbl_hsv_metrics)

        splitter.addWidget(rgb_group)
        splitter.addWidget(hsv_group)
        splitter.setSizes([650, 650])

        layout.addWidget(preset_bar)
        layout.addWidget(splitter, stretch=1)
        return page

    # -------------------------------------------------------------------------
    # TAB 3: SO SÁNH TỪNG KÊNH MÀU ĐƠN LẺ & ĐÁNH GIÁ 4 HỆ MÀU (COMPARISON)
    # -------------------------------------------------------------------------

    CHANNEL_CATALOG: List[Tuple[str, str]] = [
        ("RGB_R", "RGB — Kênh R (Red - Đỏ)"),
        ("RGB_G", "RGB — Kênh G (Green - Lục)"),
        ("RGB_B", "RGB — Kênh B (Blue - Lam)"),
        ("CMY_C", "CMY — Kênh C (Cyan - Lục lam)"),
        ("CMY_M", "CMY — Kênh M (Magenta - Hồng sẫm)"),
        ("CMY_Y", "CMY — Kênh Y (Yellow - Vàng)"),
        ("CMYK_C", "CMYK — Kênh C (Cyan đã tách K)"),
        ("CMYK_M", "CMYK — Kênh M (Magenta đã tách K)"),
        ("CMYK_Y", "CMYK — Kênh Y (Yellow đã tách K)"),
        ("CMYK_K", "CMYK — Kênh K (Black Key - Độ tối)"),
        ("HSV_H", "HSV — Kênh H (Hue - Sắc độ màu)"),
        ("HSV_S", "HSV — Kênh S (Saturation - Độ bão hòa)"),
        ("HSV_V", "HSV — Kênh V (Value - Cường độ sáng)"),
    ]

    def _create_tab3_comparison(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        # 1. Thanh điều khiển chọn từng kênh màu 1 để đối sánh trực tiếp
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("toolbarFrame")
        ctrl_vbox = QVBoxLayout(ctrl_frame)
        ctrl_vbox.setContentsMargins(12, 7, 12, 7)
        ctrl_vbox.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(10)

        lbl_a = QLabel("Kênh A:")
        lbl_a.setObjectName("fieldLabel")
        self.combo_comp_ch_a = QComboBox()
        self.combo_comp_ch_a.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for cid, cname in self.CHANNEL_CATALOG:
            self.combo_comp_ch_a.addItem(cname, cid)
        self.combo_comp_ch_a.setCurrentIndex(0)  # Mặc định: RGB_R

        lbl_vs = QLabel("⚔️ Kênh B:")
        lbl_vs.setObjectName("fieldLabel")
        self.combo_comp_ch_b = QComboBox()
        self.combo_comp_ch_b.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        for cid, cname in self.CHANNEL_CATALOG:
            self.combo_comp_ch_b.addItem(cname, cid)
        self.combo_comp_ch_b.setCurrentIndex(10)  # Mặc định: HSV_H

        lbl_mode = QLabel("Hiển thị:")
        lbl_mode.setObjectName("fieldLabel")
        self.combo_comp_view_mode = QComboBox()
        self.combo_comp_view_mode.setSizeAdjustPolicy(QComboBox.AdjustToContents)
        self.combo_comp_view_mode.addItem("Trích xuất đối tượng 1-kênh (Result)", "result")
        self.combo_comp_view_mode.addItem("Bản đồ màu đặc trưng (Color-Mapped)", "color")
        self.combo_comp_view_mode.addItem("Mặt nạ nhị phân 1-kênh (Mask)", "mask")
        self.combo_comp_view_mode.addItem("Cường độ mức xám [0..255] (Gray)", "gray")

        self.combo_comp_ch_a.currentIndexChanged.connect(lambda _: self.channel_comparison_changed.emit())
        self.combo_comp_ch_b.currentIndexChanged.connect(lambda _: self.channel_comparison_changed.emit())
        self.combo_comp_view_mode.currentIndexChanged.connect(lambda _: self.channel_comparison_changed.emit())

        row1.addWidget(lbl_a)
        row1.addWidget(self.combo_comp_ch_a)
        row1.addWidget(lbl_vs)
        row1.addWidget(self.combo_comp_ch_b)
        row1.addWidget(lbl_mode)
        row1.addWidget(self.combo_comp_view_mode)
        row1.addStretch(1)
        self.lbl_comp_target_mode = QLabel("Tham chiếu: Đang đồng bộ...")
        self.lbl_comp_target_mode.setStyleSheet("color: #38bdf8; font-weight: 600; font-size: 11.5px;")
        row1.addWidget(self.lbl_comp_target_mode)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        lbl_pairs = QLabel("⚡ Cặp kênh đối sánh mẫu:")
        lbl_pairs.setObjectName("fieldLabel")
        row2.addWidget(lbl_pairs)

        quick_pairs = [
            ("🔴 RGB-R vs HSV-H (Đỏ vs Sắc độ)", "RGB_R", "HSV_H"),
            ("🧪 CMY-C vs CMYK-C (Tách kênh K)", "CMY_C", "CMYK_C"),
            ("✨ RGB-G vs HSV-S (Lục vs Bão hòa)", "RGB_G", "HSV_S"),
            ("🌗 HSV-V vs CMYK-K (Sáng vs Tối)", "HSV_V", "CMYK_K"),
            ("🔄 RGB-R vs CMY-C (Đối ngẫu bù)", "RGB_R", "CMY_C"),
        ]
        for btn_txt, id_a, id_b in quick_pairs:
            btn = QPushButton(btn_txt)
            btn.setObjectName("presetBtn")
            btn.setCursor(Qt.PointingHandCursor)
            btn.clicked.connect(
                lambda checked=False, ca=id_a, cb=id_b: self.set_comparison_channel_pair(ca, cb)
            )
            row2.addWidget(btn)

        row2.addStretch(1)

        ctrl_vbox.addLayout(row1)
        ctrl_vbox.addLayout(row2)

        # 2. Hàng trên: 3 Cột trực quan (Ảnh gốc | Kênh A | Kênh B) kèm thông số định lượng từng kênh
        cols_widget = QWidget()
        cols_layout = QHBoxLayout(cols_widget)
        cols_layout.setContentsMargins(0, 0, 0, 0)
        cols_layout.setSpacing(10)

        col1 = QVBoxLayout()
        col1.setSpacing(5)
        self.card_comp_orig = ImageCardWidget("(1) Ảnh Gốc & Thông Tin Đối Sánh", min_height=155)
        self.lbl_comp_orig_desc = QLabel()
        self.lbl_comp_orig_desc.setObjectName("analysisBox")
        self.lbl_comp_orig_desc.setWordWrap(True)
        col1.addWidget(self.card_comp_orig, stretch=1)
        col1.addWidget(self.lbl_comp_orig_desc)

        col2 = QVBoxLayout()
        col2.setSpacing(5)
        self.card_comp_ch_a = ImageCardWidget("(2) Kênh Đối Sánh A", min_height=155)
        self.lbl_comp_ch_a_desc = QLabel()
        self.lbl_comp_ch_a_desc.setObjectName("analysisBox")
        self.lbl_comp_ch_a_desc.setWordWrap(True)
        col2.addWidget(self.card_comp_ch_a, stretch=1)
        col2.addWidget(self.lbl_comp_ch_a_desc)

        col3 = QVBoxLayout()
        col3.setSpacing(5)
        self.card_comp_ch_b = ImageCardWidget("(3) Kênh Đối Sánh B", min_height=155)
        self.lbl_comp_ch_b_desc = QLabel()
        self.lbl_comp_ch_b_desc.setObjectName("analysisBox")
        self.lbl_comp_ch_b_desc.setWordWrap(True)
        col3.addWidget(self.card_comp_ch_b, stretch=1)
        col3.addWidget(self.lbl_comp_ch_b_desc)

        cols_layout.addLayout(col1, stretch=1)
        cols_layout.addLayout(col2, stretch=1)
        cols_layout.addLayout(col3, stretch=1)

        # 3. Hàng dưới: Bảng xếp hạng toàn bộ 13 kênh (Trái) & Kết luận Kênh/Hệ màu nào tốt hơn - Vì sao (Phải)
        bottom_splitter = QSplitter(Qt.Horizontal)
        bottom_splitter.setChildrenCollapsible(False)

        ranking_group = QGroupBox("BẢNG SO SÁNH && XẾP HẠNG TỪNG KÊNH ĐƠN LẺ (13 KÊNH — RGB, CMY, CMYK, HSV)")
        rg_layout = QVBoxLayout(ranking_group)
        rg_layout.setContentsMargins(8, 10, 8, 8)
        rg_layout.setSpacing(4)

        self.tbl_channel_ranking = QTableWidget(13, 7)
        self.tbl_channel_ranking.setHorizontalHeaderLabels([
            "Hạng", "Hệ màu", "Kênh màu", "Độ tương phản σ", "Otsu η", "Bất biến sáng", "IoU 1-Kênh / Điểm"
        ])
        self.tbl_channel_ranking.setAlternatingRowColors(True)
        self.tbl_channel_ranking.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.tbl_channel_ranking.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.tbl_channel_ranking.setSelectionMode(QAbstractItemView.SingleSelection)
        self.tbl_channel_ranking.verticalHeader().setVisible(False)
        self.tbl_channel_ranking.verticalHeader().setDefaultSectionSize(23)
        self.tbl_channel_ranking.setToolTip("Nhấp đúp vào một dòng bất kỳ để chọn làm Kênh B đối sánh trực tiếp.")
        self.tbl_channel_ranking.cellDoubleClicked.connect(self._on_ranking_row_double_clicked)

        hdr = self.tbl_channel_ranking.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeToContents)
        rg_layout.addWidget(self.tbl_channel_ranking)

        conclusion_group = QGroupBox("KẾT LUẬN HỌC THUẬT: KÊNH MÀU && HỆ MÀU NÀO TỐT HƠN — VÌ SAO?")
        cg_layout = QVBoxLayout(conclusion_group)
        cg_layout.setContentsMargins(10, 10, 10, 8)
        cg_layout.setSpacing(6)

        self.lbl_pair_verdict = QLabel("Đang phân tích đối sánh kênh màu...")
        self.lbl_pair_verdict.setObjectName("verdictBanner")
        self.lbl_pair_verdict.setWordWrap(True)

        self.conclusion_scroll = QScrollArea()
        self.conclusion_scroll.setObjectName("conclusionScroll")
        self.conclusion_scroll.setWidgetResizable(True)
        self.conclusion_scroll.setFrameShape(QFrame.NoFrame)

        scroll_content = QWidget()
        scroll_content.setObjectName("conclusionScrollContent")
        sc_layout = QVBoxLayout(scroll_content)
        sc_layout.setContentsMargins(10, 8, 10, 8)

        self.lbl_comp_conclusion = QLabel()
        self.lbl_comp_conclusion.setWordWrap(True)
        self.lbl_comp_conclusion.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_comp_conclusion.setStyleSheet("font-size: 12.2px; background: transparent;")
        sc_layout.addWidget(self.lbl_comp_conclusion)
        self.conclusion_scroll.setWidget(scroll_content)

        cg_layout.addWidget(self.lbl_pair_verdict)
        cg_layout.addWidget(self.conclusion_scroll, stretch=1)

        bottom_splitter.addWidget(ranking_group)
        bottom_splitter.addWidget(conclusion_group)
        bottom_splitter.setSizes([640, 680])

        # Splitter dọc cho phép người dùng kéo linh hoạt giữa phần Khung ảnh và phần Bảng/Kết luận
        v_splitter = QSplitter(Qt.Vertical)
        v_splitter.setChildrenCollapsible(False)
        v_splitter.addWidget(cols_widget)
        v_splitter.addWidget(bottom_splitter)
        v_splitter.setSizes([355, 305])

        layout.addWidget(ctrl_frame)
        layout.addWidget(v_splitter, stretch=1)
        self._ranked_channel_ids: List[str] = []
        return page

    def get_selected_comparison_channels(self) -> Tuple[str, str, str]:
        """Trả về (channel_a_id, channel_b_id, view_mode) đang chọn trên Tab 3."""
        ch_a = str(self.combo_comp_ch_a.currentData() or "RGB_R")
        ch_b = str(self.combo_comp_ch_b.currentData() or "HSV_H")
        mode = str(self.combo_comp_view_mode.currentData() or "result")
        return ch_a, ch_b, mode

    def set_comparison_channel_pair(self, ch_a_id: str, ch_b_id: str) -> None:
        """Chọn nhanh một cặp kênh màu A - B trên Tab 3 mà chỉ phát 1 tín hiệu cập nhật."""
        idx_a = self.combo_comp_ch_a.findData(ch_a_id)
        idx_b = self.combo_comp_ch_b.findData(ch_b_id)
        self.combo_comp_ch_a.blockSignals(True)
        self.combo_comp_ch_b.blockSignals(True)
        if idx_a >= 0:
            self.combo_comp_ch_a.setCurrentIndex(idx_a)
        if idx_b >= 0:
            self.combo_comp_ch_b.setCurrentIndex(idx_b)
        self.combo_comp_ch_a.blockSignals(False)
        self.combo_comp_ch_b.blockSignals(False)
        self.channel_comparison_changed.emit()

    def _on_ranking_row_double_clicked(self, row: int, _col: int) -> None:
        if 0 <= row < len(self._ranked_channel_ids):
            cid = self._ranked_channel_ids[row]
            idx_b = self.combo_comp_ch_b.findData(cid)
            if idx_b >= 0:
                self.combo_comp_ch_b.setCurrentIndex(idx_b)

    # -------------------------------------------------------------------------
    # CÁC PHƯƠNG THỨC CẬP NHẬT GIAO DIỆN TỪ CONTROLLER
    # -------------------------------------------------------------------------

    def update_tab1_channels(
        self,
        model_name: str,
        original_rgb: np.ndarray,
        channel_items: List[Tuple[str, np.ndarray]],
    ) -> None:
        """
        Cập nhật bố cục Grid 6 cột đồng đều trên Tab 1 dựa theo mô hình màu đã chọn:
        - RGB, CMY, HSV (4 khung ảnh):
          + Hàng 1: 2 khung (mỗi khung chiếm 3/6 cột = 50% chiều ngang)
          + Hàng 2: 2 khung (mỗi khung chiếm 3/6 cột = 50% chiều ngang)
        - CMYK (5 khung ảnh):
          + Hàng 1: 3 khung (Ảnh gốc, C, M — mỗi khung chiếm 2/6 cột = 33.3% chiều ngang)
          + Hàng 2: 2 khung (Y, K — mỗi khung chiếm 3/6 cột = 50% chiều ngang, lấp đầy cân xứng)
        """
        while self.channels_grid.count():
            item = self.channels_grid.takeAt(0)
            if item.widget():
                item.widget().setParent(None)

        # Thiết lập tỷ lệ co giãn đồng đều cho cả 2 hàng và 6 cột
        for r in range(2):
            self.channels_grid.setRowStretch(r, 1)
        for c in range(6):
            self.channels_grid.setColumnStretch(c, 1)

        self.card_tab1_original.set_image(original_rgb)

        num_channels = len(channel_items)
        for idx, (ch_title, ch_img) in enumerate(channel_items):
            self.channel_cards[idx].set_title(ch_title)
            self.channel_cards[idx].set_image(ch_img)

        if num_channels == 3:
            # Bố cục 2x2 cân đối tuyệt đối (mỗi khung chiếm 3/6 cột)
            self.channels_grid.addWidget(self.card_tab1_original, 0, 0, 1, 3)
            self.channels_grid.addWidget(self.channel_cards[0], 0, 3, 1, 3)
            self.channels_grid.addWidget(self.channel_cards[1], 1, 0, 1, 3)
            self.channels_grid.addWidget(self.channel_cards[2], 1, 3, 1, 3)
        elif num_channels == 4:
            # Hàng trên: 3 khung đều nhau (mỗi khung chiếm 2/6 cột)
            self.channels_grid.addWidget(self.card_tab1_original, 0, 0, 1, 2)
            self.channels_grid.addWidget(self.channel_cards[0], 0, 2, 1, 2)
            self.channels_grid.addWidget(self.channel_cards[1], 0, 4, 1, 2)
            # Hàng dưới: 2 khung đều nhau phủ kín chiều ngang (mỗi khung chiếm 3/6 cột)
            self.channels_grid.addWidget(self.channel_cards[2], 1, 0, 1, 3)
            self.channels_grid.addWidget(self.channel_cards[3], 1, 3, 1, 3)

    def get_rgb_bounds(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """Lấy bộ ngưỡng (Lower_RGB, Upper_RGB) hiện tại từ các thanh trượt."""
        lower = (
            self.slider_r_min.value(),
            self.slider_g_min.value(),
            self.slider_b_min.value(),
        )
        upper = (
            self.slider_r_max.value(),
            self.slider_g_max.value(),
            self.slider_b_max.value(),
        )
        return lower, upper

    def get_hsv_bounds(self) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """Lấy bộ ngưỡng (Lower_HSV, Upper_HSV) hiện tại từ các thanh trượt."""
        lower = (
            self.slider_h_min.value(),
            self.slider_s_min.value(),
            self.slider_v_min.value(),
        )
        upper = (
            self.slider_h_max.value(),
            self.slider_s_max.value(),
            self.slider_v_max.value(),
        )
        return lower, upper

    def apply_segmentation_preset(
        self,
        rgb_vals: Tuple[int, int, int, int, int, int],
        hsv_vals: Tuple[int, int, int, int, int, int],
    ) -> None:
        """Áp dụng nhanh một bộ giá trị ngưỡng mẫu lên cả 12 thanh trượt mà không gây giật."""
        r_min, r_max, g_min, g_max, b_min, b_max = rgb_vals
        h_min, h_max, s_min, s_max, v_min, v_max = hsv_vals

        self.slider_r_min.set_value_silent(r_min)
        self.slider_r_max.set_value_silent(r_max)
        self.slider_g_min.set_value_silent(g_min)
        self.slider_g_max.set_value_silent(g_max)
        self.slider_b_min.set_value_silent(b_min)
        self.slider_b_max.set_value_silent(b_max)

        self.slider_h_min.set_value_silent(h_min)
        self.slider_h_max.set_value_silent(h_max)
        self.slider_s_min.set_value_silent(s_min)
        self.slider_s_max.set_value_silent(s_max)
        self.slider_v_min.set_value_silent(v_min)
        self.slider_v_max.set_value_silent(v_max)

        self.segmentation_params_changed.emit()

    def update_segmentation_views(self, comparison_data: Dict[str, object]) -> None:
        """Cập nhật kết quả phân đoạn thời gian thực trên Tab 2."""
        rgb_res = comparison_data["rgb_segmentation"]
        hsv_res = comparison_data["hsv_segmentation"]

        rgb_low, rgb_high = self.get_rgb_bounds()
        hsv_low, hsv_high = self.get_hsv_bounds()

        self.card_rgb_mask.set_image(rgb_res.mask)
        self.card_rgb_result.set_image(rgb_res.result_rgb)
        self.lbl_rgb_metrics.setText(
            f"<b>Ngưỡng RGB:</b> Lower={rgb_low} | Upper={rgb_high} &nbsp;&bull;&nbsp; "
            f"<b>Diện tích giữ lại:</b> {rgb_res.coverage_ratio:.2f}% ({rgb_res.pixel_count:,} px) &nbsp;&bull;&nbsp; "
            f"<b>Số vùng liên thông:</b> {rgb_res.num_components}"
        )

        self.card_hsv_mask.set_image(hsv_res.mask)
        self.card_hsv_result.set_image(hsv_res.result_rgb)
        h_note = " (Nối vòng qua 0°)" if hsv_low[0] > hsv_high[0] else ""
        self.lbl_hsv_metrics.setText(
            f"<b>Ngưỡng HSV{h_note}:</b> Lower={hsv_low} | Upper={hsv_high} &nbsp;&bull;&nbsp; "
            f"<b>Diện tích giữ lại:</b> {hsv_res.coverage_ratio:.2f}% ({hsv_res.pixel_count:,} px) &nbsp;&bull;&nbsp; "
            f"<b>Số vùng liên thông:</b> {hsv_res.num_components}"
        )

    def update_tab3_channel_comparison(
        self,
        eval_data: Dict[str, object],
        pair_info: Dict[str, object],
    ) -> None:
        """
        Cập nhật toàn diện Tab 3:
        - Đặt cạnh nhau Ảnh gốc, Kênh đối sánh A và Kênh đối sánh B.
        - Cập nhật Bảng xếp hạng định lượng toàn bộ 13 kênh đơn lẻ (RGB, CMY, CMYK, HSV).
        - Xuất kết luận học thuật: Kênh nào tốt hơn, Hệ màu nào tốt hơn và Vì sao.
        """
        orig_rgb = eval_data["original_rgb"]
        channels_by_id = eval_data["channels_by_id"]
        ranked_channels = eval_data["ranked_channels"]
        ranked_models = eval_data["ranked_models"]
        target_mode_label = eval_data["target_mode_label"]

        ch_a_id, ch_b_id, view_mode = self.get_selected_comparison_channels()
        ev_a = channels_by_id[ch_a_id]
        ev_b = channels_by_id[ch_b_id]
        pa, pb = ev_a.profile, ev_b.profile

        self.lbl_comp_target_mode.setText(f"🎯 Tham chiếu: {target_mode_label}")
        self.card_comp_orig.set_image(orig_rgb)

        def pick_channel_image(ev, mode_key: str) -> Tuple[str, np.ndarray]:
            if mode_key == "color":
                return f"{ev.profile.display_name} [Color-Mapped]", ev.profile.color_vis
            if mode_key == "mask":
                return f"{ev.profile.display_name} [1-Ch Mask]", ev.single_mask
            if mode_key == "gray":
                return f"{ev.profile.display_name} [Grayscale]", ev.profile.gray_vis
            return f"{ev.profile.display_name} [1-Ch Result]", ev.single_result_rgb

        title_a, img_a = pick_channel_image(ev_a, view_mode)
        title_b, img_b = pick_channel_image(ev_b, view_mode)
        self.card_comp_ch_a.set_title(f"(2) Kênh A: {title_a}")
        self.card_comp_ch_b.set_title(f"(3) Kênh B: {title_b}")
        self.card_comp_ch_a.set_image(img_a)
        self.card_comp_ch_b.set_image(img_b)

        h, w = orig_rgb.shape[:2]
        top_ch = ranked_channels[0]
        top_model = ranked_models[0]
        pair_iou = pair_info["pair_mask_iou"]

        def _ch_tag(p, prefix: str = "Hệ ") -> str:
            return p.short_name if f"({p.model_name})" in p.short_name else f"{p.short_name} ({prefix}{p.model_name})"

        self.lbl_comp_orig_desc.setText(
            f"<b>THÔNG TIN THAM CHIẾU & TỔNG QUAN:</b><br>"
            f"• <b>Kích thước ảnh:</b> {w}×{h} px ({w * h:,} px) | <b>Giao thoa A∩B:</b> {pair_iou:.1f}%<br>"
            f"• <b>Kênh đơn lẻ #1:</b> <span style='color:#38bdf8;'><b>{_ch_tag(top_ch.profile, '')}</b></span> "
            f"({top_ch.overall_score:.1f}/100) &bull; <b>Hệ màu #1:</b> <span style='color:#22c55e;'><b>{top_model.model_name}</b></span> ({top_model.model_score:.1f}/100)"
        )

        def format_channel_card_metrics(ev) -> str:
            p = ev.profile
            return (
                f"<b>{_ch_tag(p)} — Hạng #{ev.rank}/13 ({ev.overall_score:.1f}/100 điểm)</b><br>"
                f"• <b>Ngưỡng lọc 1-kênh:</b> <b>{ev.threshold_desc}</b> | <b>IoU mục tiêu:</b> <b>{ev.target_iou:.1f}%</b> ({ev.num_components} vùng)<br>"
                f"• <b>Tương phản σ:</b> {p.std_val:.1f} | <b>Entropy:</b> {p.entropy_bits:.2f}b | "
                f"<b>Otsu η:</b> {p.otsu_eta:.1f}% | <b>Bất biến sáng:</b> {p.illum_invariance:.1f}%"
            )

        self.lbl_comp_ch_a_desc.setText(format_channel_card_metrics(ev_a))
        self.lbl_comp_ch_b_desc.setText(format_channel_card_metrics(ev_b))

        # Cập nhật bảng xếp hạng 13 kênh
        self._ranked_channel_ids = [ev.profile.channel_id for ev in ranked_channels]
        self.tbl_channel_ranking.setRowCount(len(ranked_channels))
        highlight_a = QColor("#1e3a5f") if self._is_dark_mode else QColor("#dbeafe")
        highlight_b = QColor("#143829") if self._is_dark_mode else QColor("#dcfce7")

        for r_idx, ev in enumerate(ranked_channels):
            p = ev.profile
            medal = "🥇 #1" if ev.rank == 1 else ("🥈 #2" if ev.rank == 2 else ("🥉 #3" if ev.rank == 3 else f"#{ev.rank}"))
            row_vals = [
                medal,
                p.model_name,
                p.short_name,
                f"{p.std_val:.1f}",
                f"{p.otsu_eta:.1f}%",
                f"{p.illum_invariance:.1f}%",
                f"{ev.target_iou:.1f}%  ({ev.overall_score:.1f}đ)",
            ]
            for c_idx, val_str in enumerate(row_vals):
                item = QTableWidgetItem(val_str)
                if c_idx != 2:
                    item.setTextAlignment(Qt.AlignCenter)
                else:
                    item.setTextAlignment(Qt.AlignLeft | Qt.AlignVCenter)
                if ev.rank == 1:
                    fnt = item.font()
                    fnt.setBold(True)
                    item.setFont(fnt)
                if p.channel_id == ch_a_id:
                    item.setBackground(highlight_a)
                elif p.channel_id == ch_b_id:
                    item.setBackground(highlight_b)
                self.tbl_channel_ranking.setItem(r_idx, c_idx, item)

        # Cập nhật Banner kết luận đối sánh 1-1 và Khung giải thích học thuật 4 hệ màu
        self.lbl_pair_verdict.setText(str(pair_info["verdict_headline"]))

        models_lines = []
        for m in ranked_models:
            badge = "🥇 Hạng 1" if m.rank == 1 else (f"🥈 Hạng 2" if m.rank == 2 else f"Hạng {m.rank}")
            models_lines.append(
                f"• <b>{badge} — Hệ {m.model_name} ({m.model_score:.1f}/100đ):</b> "
                f"IoU đa kênh = <b>{m.multi_target_iou:.1f}%</b> ({m.multi_segmentation.num_components} vùng), "
                f"kênh mạnh nhất là <b>{m.best_channel_name}</b> ({m.best_channel_score:.1f}đ), "
                f"Otsu TB = {m.avg_otsu_eta:.1f}%, bất biến sáng tối đa = {m.max_illum_invariance:.1f}%. "
                f"<i>{m.strength_summary}</i>"
            )

        conclusion_html = (
            f"<b>1. PHÂN TÍCH ĐỐI SÁNH TRỰC TIẾP ({pa.short_name} vs {pb.short_name}):</b><br>"
            f"{pair_info['why_html']}<br><br>"
            f"<b>2. ĐÁNH GIÁ & XẾP HẠNG TOÀN DIỆN CẢ 4 MÔ HÌNH MÀU (RGB, CMY, CMYK, HSV):</b><br>"
            + "<br>".join(models_lines)
            + f"<br><br><b>3. KẾT LUẬN CHUNG — MÔ HÌNH & KÊNH NÀO TỐT NHẤT, VÌ SAO?</b><br>"
            f"✅ <b>Về kênh đơn lẻ:</b> <b>Kênh H (HSV)</b> tốt nhất khi cần định danh và tách riêng một màu cụ thể dưới bóng đổ 3D "
            f"vì góc sắc độ Hue bất biến với cường độ chiếu sáng; <b>Kênh S (HSV)</b> tốt nhất khi cần tách toàn bộ vật thể có màu rực khỏi nền xám/trắng "
            f"(Otsu η đạt tới ~99.5%); các kênh <b>C, M, Y của CMYK</b> vượt trội hơn hẳn <b>R, G, B</b> và <b>C, M, Y của CMY</b> nhờ đã khử độ tối chung sang kênh K.<br>"
            f"✅ <b>Về hệ màu tổng thể:</b> <b>{ranked_models[0].model_name}</b> đạt hiệu quả cao nhất cho bài toán phân tích & phân đoạn thị giác máy tính; "
            f"<b>CMYK</b> đứng thứ hai và tối ưu cho tách sắc tố in ấn; trong khi <b>RGB</b> và <b>CMY</b> (đối ngẫu tuyến tính <code>255 - RGB</code>) "
            f"phù hợp cho hiển thị phần cứng nhưng hạn chế nhất khi phân đoạn ảnh thực tế có bóng râm."
        )
        self.lbl_comp_conclusion.setText(conclusion_html)

    # -------------------------------------------------------------------------
    # CÁC SỰ KIỆN NỘI BỘ (INTERNAL SLOTS)
    # -------------------------------------------------------------------------

    def _prompt_open_image(self) -> None:
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh để phân tích",
            "",
            "Image Files (*.png *.jpg *.jpeg *.bmp *.webp *.tif *.tiff);;All Files (*)",
        )
        if file_path:
            self.load_image_requested.emit(file_path)

    def _emit_color_model_change(self, *args) -> None:
        model = self.combo_color_model.currentText()
        color_mapped = self.chk_color_mapped.isChecked()
        self.color_model_changed.emit(model, color_mapped)

    def _on_any_slider_changed(self, _val: int) -> None:
        self.segmentation_params_changed.emit()

    def _on_toggle_theme(self) -> None:
        self.apply_theme(dark_mode=not self._is_dark_mode)

    def apply_theme(self, dark_mode: bool) -> None:
        self._is_dark_mode = dark_mode
        if dark_mode:
            self.setStyleSheet(DARK_STYLE_QSS)
            self.btn_toggle_theme.setText("☀️ Light Mode")
        else:
            self.setStyleSheet(LIGHT_STYLE_QSS)
            self.btn_toggle_theme.setText("🌙 Dark Mode")

    def set_status_message(self, message: str) -> None:
        self.status_subtitle.setText(message)

    def show_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)

