
import ctypes
import os
import sys

# Ngăn Python tự động sinh ra thư mục __pycache__ và các file .pyc không cần thiết khi chạy
sys.dont_write_bytecode = True

from typing import Dict, List, Optional
import numpy as np
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication

from core.image_ops import ChannelStaticProfile, ImageProcessor, SegmentationResult
from ui.main_window import MainWindow


class ApplicationController:
    """
    Bộ điều khiển trung tâm quản lý trạng thái ứng dụng và tối ưu hóa bộ nhớ đệm (Cache)
    giúp thao tác kéo thanh trượt (QSlider) phân đoạn màu đạt tốc độ thời gian thực mượt mà.
    """

    def __init__(self, window: MainWindow):
        self.window = window

        # Bộ nhớ đệm (Cache) lưu ảnh gốc và các bản chuyển đổi RGB/CMY/CMYK/HSV đã tối ưu kích thước
        self.raw_bgr: Optional[np.ndarray] = None
        self.working_bgr: Optional[np.ndarray] = None
        self.working_rgb: Optional[np.ndarray] = None
        self.working_cmy: Optional[np.ndarray] = None
        self.working_cmyk: Optional[np.ndarray] = None
        self.working_hsv: Optional[np.ndarray] = None
        self.channel_static_profiles: Optional[List[ChannelStaticProfile]] = None
        self.latest_eval_data: Optional[Dict[str, object]] = None
        self._tab3_dirty: bool = True

        self._connect_signals()
        # Khởi tạo sẵn với ảnh mẫu 3D để người dùng có thể trải nghiệm ngay lập tức
        self.load_sample_image()

    def _connect_signals(self) -> None:
        """Kết nối các sự kiện từ giao diện người dùng (UI) tới hàm xử lý logic."""
        self.window.load_image_requested.connect(self.load_image_from_path)
        self.window.sample_image_requested.connect(self.load_sample_image)
        self.window.color_model_changed.connect(self.refresh_tab1_color_channels)
        self.window.segmentation_params_changed.connect(self.refresh_segmentation_and_comparison)
        self.window.channel_comparison_changed.connect(self.refresh_tab3_pair_only)
        self.window.tab_widget.currentChanged.connect(self._on_active_tab_changed)

    def _set_active_image(self, bgr_img: np.ndarray, source_label: str) -> None:
        """
        Cập nhật ảnh đầu vào mới, đồng thời tính toán trước (Pre-compute)
        mảng RGB, CMY, CMYK, HSV và hồ sơ thống kê 13 kênh lưu vào RAM Cache.
        """
        self.raw_bgr = bgr_img
        self.working_bgr = ImageProcessor.resize_for_processing(bgr_img, max_dim=960)
        self.working_rgb = ImageProcessor.bgr_to_rgb(self.working_bgr)
        self.working_cmy = ImageProcessor.rgb_to_cmy(self.working_rgb)
        self.working_cmyk = ImageProcessor.rgb_to_cmyk(self.working_rgb)
        self.working_hsv = ImageProcessor.bgr_to_hsv(self.working_bgr)
        self.channel_static_profiles = ImageProcessor.build_channel_static_profiles(
            rgb_img=self.working_rgb,
            cmy_img=self.working_cmy,
            cmyk_img=self.working_cmyk,
            hsv_img=self.working_hsv,
        )

        raw_h, raw_w = self.raw_bgr.shape[:2]
        work_h, work_w = self.working_bgr.shape[:2]
        if (raw_w, raw_h) != (work_w, work_h):
            status = (
                f"Nguồn ảnh: {source_label} | Kích thước gốc: {raw_w}×{raw_h} px "
                f"(Đã tối ưu realtime: {work_w}×{work_h} px)"
            )
        else:
            status = f"Nguồn ảnh: {source_label} | Kích thước: {raw_w}×{raw_h} px"

        self.window.set_status_message(status)

        # Cập nhật toàn bộ 3 Tab
        current_model = self.window.combo_color_model.currentText()
        color_mapped = self.window.chk_color_mapped.isChecked()
        self.refresh_tab1_color_channels(current_model, color_mapped)
        self.refresh_segmentation_and_comparison(force_tab3=True)

    def load_image_from_path(self, file_path: str) -> None:
        """Xử lý sự kiện người dùng chọn file ảnh từ máy tính."""
        bgr_img = ImageProcessor.load_image(file_path)
        if bgr_img is None:
            self.window.show_error(
                "Lỗi đọc file ảnh",
                f"Không thể mở hoặc giải mã file ảnh:\n{file_path}\n\nVui lòng kiểm tra lại định dạng file.",
            )
            return

        file_name = os.path.basename(file_path)
        self._set_active_image(bgr_img, source_label=file_name)

    def load_sample_image(self) -> None:
        """Tạo và nạp ảnh mẫu 3D có hiệu ứng đổ bóng để minh họa trực quan."""
        sample_bgr = ImageProcessor.generate_sample_image(width=800, height=540)
        self._set_active_image(sample_bgr, source_label="Ảnh mẫu 3D tổng hợp (Shaded Spheres)")

    def refresh_tab1_color_channels(self, model_name: str, color_mapped: bool) -> None:
        """Tính toán và cập nhật các kênh màu ở Tab 1."""
        if self.working_bgr is None:
            return

        original_rgb, channel_items = ImageProcessor.get_color_model_channels(
            self.working_bgr,
            model_name=model_name,
            color_mapped=color_mapped,
        )
        self.window.update_tab1_channels(model_name, original_rgb, channel_items)

    def refresh_segmentation_and_comparison(self, force_tab3: bool = False) -> None:
        """
        Thực thi phân đoạn ảnh realtime khi kéo thanh trượt ở Tab 2
        và đồng bộ hóa kết quả đánh giá từng kênh màu sang Tab 3.
        """
        if self.working_rgb is None or self.working_hsv is None:
            return

        rgb_bounds = self.window.get_rgb_bounds()
        hsv_bounds = self.window.get_hsv_bounds()

        comparison_data = ImageProcessor.compare_segmentations(
            rgb_img=self.working_rgb,
            hsv_img=self.working_hsv,
            rgb_bounds=rgb_bounds,
            hsv_bounds=hsv_bounds,
        )
        self.window.update_segmentation_views(comparison_data)

        if force_tab3 or self.window.tab_widget.currentIndex() == 2:
            self._recompute_tab3_evaluation(
                rgb_seg=comparison_data["rgb_segmentation"],
                hsv_seg=comparison_data["hsv_segmentation"],
            )
        else:
            self._tab3_dirty = True

    def _on_active_tab_changed(self, tab_index: int) -> None:
        """Khi người dùng chuyển sang Tab 3, đồng bộ ngay kết quả đánh giá 13 kênh nếu có thay đổi từ Tab 2."""
        if tab_index == 2 and self._tab3_dirty:
            self._recompute_tab3_evaluation()

    def _recompute_tab3_evaluation(
        self,
        rgb_seg: Optional[SegmentationResult] = None,
        hsv_seg: Optional[SegmentationResult] = None,
    ) -> None:
        if (
            self.working_rgb is None
            or self.working_cmy is None
            or self.working_cmyk is None
            or self.working_hsv is None
            or self.channel_static_profiles is None
        ):
            return

        rgb_bounds = self.window.get_rgb_bounds()
        hsv_bounds = self.window.get_hsv_bounds()
        self.latest_eval_data = ImageProcessor.evaluate_all_channels_and_models(
            rgb_img=self.working_rgb,
            cmy_img=self.working_cmy,
            cmyk_img=self.working_cmyk,
            hsv_img=self.working_hsv,
            static_profiles=self.channel_static_profiles,
            rgb_bounds=rgb_bounds,
            hsv_bounds=hsv_bounds,
            rgb_seg=rgb_seg,
            hsv_seg=hsv_seg,
        )
        self._tab3_dirty = False
        self.refresh_tab3_pair_only()

    def refresh_tab3_pair_only(self) -> None:
        """Đổi cặp kênh A - B hoặc chế độ hiển thị trên Tab 3 tức thì từ dữ liệu đã tính."""
        if self.latest_eval_data is None:
            self._recompute_tab3_evaluation()
            return
        if self._tab3_dirty:
            self._recompute_tab3_evaluation()
            return

        ch_a_id, ch_b_id, _ = self.window.get_selected_comparison_channels()
        channels_by_id = self.latest_eval_data["channels_by_id"]
        pair_info = ImageProcessor.explain_pair_comparison(
            channels_by_id[ch_a_id],
            channels_by_id[ch_b_id],
        )
        self.window.update_tab3_channel_comparison(self.latest_eval_data, pair_info)


def main() -> None:
    """Điểm khởi chạy chính của ứng dụng Desktop."""
    # Đăng ký AppUserModelID trên Windows để hiển thị đúng icon logo dưới thanh Taskbar
    if sys.platform == "win32":
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("th.cvstudio.colorspace.analyzer")
        except Exception:
            pass

    # Bật hỗ trợ màn hình độ phân giải cao (High-DPI Scaling) trên Windows
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

    app = QApplication(sys.argv)
    app.setApplicationName("CV Studio - Color Space & Segmentation Analyzer")

    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "logo.png")
    if os.path.exists(logo_path):
        app.setWindowIcon(QIcon(logo_path))

    window = MainWindow()
    _controller = ApplicationController(window)
    window.show()

    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

