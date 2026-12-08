from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class SegmentationResult:
    """Cấu trúc dữ liệu lưu kết quả phân đoạn ảnh."""
    color_space: str          # 'RGB', 'CMY', 'CMYK' hoặc 'HSV'
    mask: np.ndarray          # Ảnh nhị phân Mask (H, W) uint8 [0 hoặc 255]
    result_rgb: np.ndarray    # Ảnh đối tượng sau khi trích xuất bitwise_and (H, W, 3) chuẩn RGB
    pixel_count: int          # Số lượng pixel thuộc vùng phân đoạn
    coverage_ratio: float     # Tỷ lệ % diện tích vật thể được giữ lại so với toàn ảnh
    num_components: int       # Số vùng liên thông (để đánh giá mức độ nhiễu rời rạc)


@dataclass
class ChannelStaticProfile:
    """Hồ sơ thống kê nội tại của 1 kênh màu đơn lẻ (được tính 1 lần và lưu RAM Cache khi tải ảnh)."""
    channel_id: str           # Mã định danh duy nhất: 'RGB_R', 'CMYK_C', 'HSV_H', ...
    model_name: str           # Tên mô hình màu: 'RGB', 'CMY', 'CMYK', 'HSV'
    short_name: str           # Tên ngắn hiển thị trong bảng: 'Kênh R', 'Kênh C (CMYK)', ...
    display_name: str         # Tên đầy đủ trên ComboBox chọn kênh đối sánh
    role_group: str           # Bản chất vật lý của kênh màu
    native_range_str: str     # Miền giá trị gốc: '[0..255]' hoặc '[0..179]'
    raw_channel: np.ndarray   # Mảng 2D (H, W) uint8 ở miền giá trị gốc
    scaled_u8: np.ndarray     # Mảng 2D (H, W) uint8 chuẩn hóa về thang [0..255]
    color_vis: np.ndarray     # Ảnh RGB (H, W, 3) tô màu đặc trưng (Color-Mapped)
    gray_vis: np.ndarray      # Ảnh RGB (H, W, 3) biểu diễn cường độ xám [0..255]
    mean_val: float           # Cường độ trung bình trên thang chuẩn 8-bit (μ)
    native_mean_val: float    # Cường độ trung bình trên thang gốc
    std_val: float            # Độ tương phản RMS / Độ lệch chuẩn (σ)
    entropy_bits: float       # Lượng thông tin Shannon Entropy (bits)
    otsu_threshold: int       # Ngưỡng phân tách tự động Otsu (T*)
    otsu_mask: np.ndarray     # Mặt nạ nhị phân Otsu (H, W) uint8
    otsu_eta: float           # Hệ số tách biệt 2 lớp Otsu/Fisher η (%)
    illum_invariance: float   # Độ bất biến trước biến thiên độ sáng / bóng đổ (%)


@dataclass
class ChannelEvaluationResult:
    """Kết quả đánh giá thực nghiệm và phân đoạn trên từng kênh màu đơn lẻ."""
    profile: ChannelStaticProfile
    single_mask: np.ndarray        # Mặt nạ nhị phân khi chỉ lọc bằng duy nhất kênh này
    single_result_rgb: np.ndarray  # Ảnh đối tượng trích xuất từ single_mask
    threshold_desc: str            # Chuỗi mô tả khoảng ngưỡng đơn kênh đã áp dụng
    target_iou: float              # Độ chính xác IoU đơn kênh so với vùng đối tượng mục tiêu (%)
    coverage_ratio: float          # Tỷ lệ % diện tích giữ lại trên toàn khung hình
    pixel_count: int               # Số lượng điểm ảnh giữ lại
    num_components: int            # Số vùng liên thông trên mặt nạ đơn kênh (N_cc)
    overall_score: float           # Điểm chất lượng tổng hợp của kênh (thang 100)
    rank: int = 0                  # Thứ hạng trong tổng số 13 kênh (1 = tốt nhất)


@dataclass
class ColorModelEvaluation:
    """Kết quả đánh giá tổng hợp cho từng mô hình màu trong 4 hệ RGB, CMY, CMYK, HSV."""
    model_name: str
    channels_str: str
    best_channel_name: str
    best_channel_score: float
    avg_otsu_eta: float
    max_illum_invariance: float
    multi_segmentation: SegmentationResult
    multi_target_iou: float
    model_score: float
    strength_summary: str
    rank: int = 0


class ImageProcessor:
    """
    Lớp xử lý ảnh trung tâm, tách biệt hoàn toàn với giao diện người dùng (UI).
    Tất cả các phép toán mảng đều được vector hóa bằng NumPy nhằm đạt hiệu năng realtime.
    """

    @staticmethod
    def load_image(file_path: str) -> Optional[np.ndarray]:
        """
        Đọc ảnh từ đường dẫn bất kỳ trên đĩa (hỗ trợ đường dẫn có dấu tiếng Việt trên Windows).

        Args:
            file_path: Đường dẫn tuyệt đối hoặc tương đối tới file ảnh.

        Returns:
            Ảnh dưới dạng mảng NumPy theo chuẩn BGR của OpenCV (H, W, 3) kiểu uint8,
            hoặc None nếu không đọc được file.
        """
        try:
            # Dùng np.fromfile kết hợp cv2.imdecode để không bị lỗi đường dẫn Unicode tiếng Việt
            raw_bytes = np.fromfile(file_path, dtype=np.uint8)
            if raw_bytes.size == 0:
                return None
            bgr_img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR)
            return bgr_img
        except Exception:
            return None

    @staticmethod
    def resize_for_processing(bgr_img: np.ndarray, max_dim: int = 960) -> np.ndarray:
        """
        Thu phóng ảnh về kích thước làm việc tối ưu (giữ nguyên tỷ lệ khung hình)
        để đảm bảo kéo thanh trượt (QSlider) mượt mà ở tốc độ >60 FPS với ảnh độ phân giải lớn.
        """
        h, w = bgr_img.shape[:2]
        if max(h, w) <= max_dim:
            return bgr_img.copy()
        scale = max_dim / float(max(h, w))
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(bgr_img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    @staticmethod
    def generate_sample_image(width: int = 800, height: int = 540) -> np.ndarray:
        
        yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)

        # Nền chuyển sắc nhẹ từ xám xanh tối sang xám nhạt kèm hiệu ứng chiếu sáng chéo
        bg_grad = 0.15 + 0.12 * (xx / width) + 0.10 * (yy / height)
        rgb = np.stack([bg_grad * 0.85, bg_grad * 0.90, bg_grad * 1.05], axis=-1)

        # Vẽ lưới nền mảnh để dễ quan sát vùng nền
        grid_mask = ((np.mod(xx, 40) < 1.5) | (np.mod(yy, 40) < 1.5)).astype(np.float32)
        rgb += grid_mask[..., None] * 0.04

        # Danh sách các khối cầu 3D có màu sắc khác nhau: (tâm_x, tâm_y, bán_kính, màu_RGB_chuẩn)
        spheres = [
            (width * 0.20, height * 0.32, 82.0, (0.95, 0.12, 0.15)),  # Đỏ (Red)
            (width * 0.50, height * 0.32, 82.0, (0.12, 0.88, 0.22)),  # Xanh lá (Green)
            (width * 0.80, height * 0.32, 82.0, (0.12, 0.42, 0.98)),  # Xanh dương (Blue)
            (width * 0.20, height * 0.74, 78.0, (0.10, 0.88, 0.92)),  # Lục lam (Cyan)
            (width * 0.50, height * 0.74, 78.0, (0.92, 0.15, 0.82)),  # Hồng sẫm (Magenta)
            (width * 0.80, height * 0.74, 78.0, (0.96, 0.88, 0.10)),  # Vàng (Yellow)
        ]

        # Hướng nguồn sáng chuẩn hóa (từ góc trên bên trái chiếu xuống)
        light_dir = np.array([-0.42, -0.48, 0.77], dtype=np.float32)
        light_dir /= np.linalg.norm(light_dir)

        for cx, cy, radius, base_color in spheres:
            dx = (xx - cx) / radius
            dy = (yy - cy) / radius
            r2 = dx * dx + dy * dy

            # Tạo bóng đổ mềm phía dưới bên phải khối cầu
            sdx = (xx - (cx + 18.0)) / (radius * 1.05)
            sdy = (yy - (cy + 20.0)) / (radius * 0.65)
            shadow_r2 = sdx * sdx + sdy * sdy
            shadow_factor = np.clip(1.0 - 0.55 * np.exp(-shadow_r2 * 2.2), 0.45, 1.0)
            rgb *= shadow_factor[..., None]

            # Mặt nạ khối cầu
            mask = r2 <= 1.0
            if not np.any(mask):
                continue

            dz = np.sqrt(np.clip(1.0 - r2[mask], 0.0, 1.0))
            nx = dx[mask]
            ny = dy[mask]

            # Cường độ chiếu sáng khuếch tán (Lambertian Diffuse) + Ambient
            ndotl = np.clip(nx * light_dir[0] + ny * light_dir[1] + dz * light_dir[2], 0.0, 1.0)
            illumination = 0.22 + 0.78 * ndotl

            # Điểm phản xạ bóng (Specular Highlight nhẹ)
            spec = np.power(ndotl, 28.0) * 0.22

            base_arr = np.array(base_color, dtype=np.float32)
            sphere_rgb = illumination[:, None] * base_arr[None, :] + spec[:, None]
            rgb[mask] = np.clip(sphere_rgb, 0.0, 1.0)

        rgb_u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        bgr_u8 = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
        return bgr_u8

    # =========================================================================
    # 1. CHUYỂN ĐỔI MÔ HÌNH MÀU (COLOR SPACE CONVERSIONS)
    # =========================================================================

    @staticmethod
    def bgr_to_rgb(bgr_img: np.ndarray) -> np.ndarray:
        """Chuyển ảnh BGR mặc định của OpenCV sang không gian màu RGB."""
        return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)

    @staticmethod
    def bgr_to_hsv(bgr_img: np.ndarray) -> np.ndarray:
        """
        Chuyển ảnh BGR sang không gian màu HSV bằng OpenCV.
        Lưu ý chuẩn OpenCV uint8:
        - H (Hue - Sắc độ màu): [0, 179] (tương ứng 0° -> 360° chia đôi để vừa 1 byte uint8)
        - S (Saturation - Độ bão hòa): [0, 255]
        - V (Value - Cường độ sáng): [0, 255]
        """
        return cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)

    @staticmethod
    def rgb_to_cmy(rgb_img: np.ndarray) -> np.ndarray:
        """
        Chuyển đổi từ không gian màu cộng RGB sang không gian màu trừ CMY bằng công thức toán học NumPy.

        Công thức toán học chuẩn hóa trên miền [0, 1]:
            C = 1.0 - (R / 255.0)
            M = 1.0 - (G / 255.0)
            Y = 1.0 - (B / 255.0)

        Khi quy đổi tương đương về thang mức xám 8-bit [0, 255]:
            C_uint8 = 255 - R
            M_uint8 = 255 - G
            Y_uint8 = 255 - B

        Args:
            rgb_img: Mảng NumPy (H, W, 3) thứ tự kênh [R, G, B], kiểu uint8.

        Returns:
            Mảng NumPy (H, W, 3) thứ tự kênh [C, M, Y], kiểu uint8 trong dải [0, 255].
        """
        # Chuẩn hóa RGB sang số thực dấu phẩy động [0.0, 1.0]
        rgb_norm = rgb_img.astype(np.float32) / 255.0

        # Áp dụng công thức phần bù tuyến tính: CMY = 1 - RGB
        cmy_norm = 1.0 - rgb_norm

        # Đưa kết quả về miền hiển thị 8-bit [0, 255]
        cmy_u8 = np.clip(np.round(cmy_norm * 255.0), 0, 255).astype(np.uint8)
        return cmy_u8

    @staticmethod
    def rgb_to_cmyk(rgb_img: np.ndarray) -> np.ndarray:
        
        # Bước 1: Chuẩn hóa R, G, B về [0.0, 1.0]
        rgb_norm = rgb_img.astype(np.float32) / 255.0
        r_prime = rgb_norm[:, :, 0]
        g_prime = rgb_norm[:, :, 1]
        b_prime = rgb_norm[:, :, 2]

        # Bước 2: Tìm giá trị lớn nhất giữa R', G', B' tại mỗi pixel và tính K
        max_rgb = np.max(rgb_norm, axis=2)  # max(R', G', B')
        k_channel = 1.0 - max_rgb           # K = 1 - max(R', G', B')

        # Mẫu số (1 - K) chính là max_rgb. Ta tạo mảng mẫu số an toàn để tránh chia cho 0 khi K = 1
        denom = 1.0 - k_channel
        non_black_mask = denom > 1e-7
        safe_denom = np.where(non_black_mask, denom, 1.0)

        # Bước 3: Tính C, M, Y bằng phép chia vector hóa của NumPy
        c_channel = np.where(non_black_mask, (1.0 - r_prime - k_channel) / safe_denom, 0.0)
        m_channel = np.where(non_black_mask, (1.0 - g_prime - k_channel) / safe_denom, 0.0)
        y_channel = np.where(non_black_mask, (1.0 - b_prime - k_channel) / safe_denom, 0.0)

        # Ghép 4 kênh thành tensor (H, W, 4) và quy đổi về [0, 255]
        cmyk_norm = np.stack([c_channel, m_channel, y_channel, k_channel], axis=-1)
        cmyk_u8 = np.clip(np.round(cmyk_norm * 255.0), 0, 255).astype(np.uint8)
        return cmyk_u8

    # =========================================================================
    # 2. BÓC TÁCH VÀ HIỂN THỊ CÁC KÊNH MÀU (CHANNEL SPLITTING & VISUALIZATION)
    # =========================================================================

    @classmethod
    def get_color_model_channels(
        cls,
        bgr_img: np.ndarray,
        model_name: str,
        color_mapped: bool = True
    ) -> Tuple[np.ndarray, List[Tuple[str, np.ndarray]]]:
          
        rgb_img = cls.bgr_to_rgb(bgr_img)
        h, w = rgb_img.shape[:2]
        zeros = np.zeros((h, w), dtype=np.uint8)
        full = np.full((h, w), 255, dtype=np.uint8)
        model = model_name.upper().strip()

        def to_gray_rgb(single_channel: np.ndarray) -> np.ndarray:
            return cv2.cvtColor(single_channel, cv2.COLOR_GRAY2RGB)

        channels_output: List[Tuple[str, np.ndarray]] = []

        if model == "RGB":
            r, g, b = cv2.split(rgb_img)
            if color_mapped:
                r_vis = np.stack([r, zeros, zeros], axis=-1)
                g_vis = np.stack([zeros, g, zeros], axis=-1)
                b_vis = np.stack([zeros, zeros, b], axis=-1)
            else:
                r_vis, g_vis, b_vis = to_gray_rgb(r), to_gray_rgb(g), to_gray_rgb(b)

            channels_output = [
                ("Kênh R (Red - Đỏ)", r_vis),
                ("Kênh G (Green - Lục)", g_vis),
                ("Kênh B (Blue - Lam)", b_vis),
            ]

        elif model == "CMY":
            cmy_img = cls.rgb_to_cmy(rgb_img)
            c, m, y = cv2.split(cmy_img)
            if color_mapped:
                # Trong hệ màu trừ trên nền giấy trắng (255, 255, 255):
                # Mực Cyan hấp thụ Red -> còn (255 - C, 255, 255)
                # Mực Magenta hấp thụ Green -> còn (255, 255 - M, 255)
                # Mực Yellow hấp thụ Blue -> còn (255, 255, 255 - Y)
                c_vis = np.stack([255 - c, full, full], axis=-1)
                m_vis = np.stack([full, 255 - m, full], axis=-1)
                y_vis = np.stack([full, full, 255 - y], axis=-1)
            else:
                c_vis, m_vis, y_vis = to_gray_rgb(c), to_gray_rgb(m), to_gray_rgb(y)

            channels_output = [
                ("Kênh C (Cyan - Lục lam)", c_vis),
                ("Kênh M (Magenta - Hồng sẫm)", m_vis),
                ("Kênh Y (Yellow - Vàng)", y_vis),
            ]

        elif model == "CMYK":
            cmyk_img = cls.rgb_to_cmyk(rgb_img)
            c, m, y, k = cmyk_img[:, :, 0], cmyk_img[:, :, 1], cmyk_img[:, :, 2], cmyk_img[:, :, 3]
            if color_mapped:
                c_vis = np.stack([255 - c, full, full], axis=-1)
                m_vis = np.stack([full, 255 - m, full], axis=-1)
                y_vis = np.stack([full, full, 255 - y], axis=-1)
                # Kênh K (Black Key): mực đen trên nền giấy trắng -> cường độ sáng = 255 - K
                k_ink = 255 - k
                k_vis = np.stack([k_ink, k_ink, k_ink], axis=-1)
            else:
                c_vis = to_gray_rgb(c)
                m_vis = to_gray_rgb(m)
                y_vis = to_gray_rgb(y)
                k_vis = to_gray_rgb(k)

            channels_output = [
                ("Kênh C (Cyan)", c_vis),
                ("Kênh M (Magenta)", m_vis),
                ("Kênh Y (Yellow)", y_vis),
                ("Kênh K (Black Key - Độ tối)", k_vis),
            ]

        elif model == "HSV":
            hsv_img = cls.bgr_to_hsv(bgr_img)
            h_ch, s_ch, v_ch = cv2.split(hsv_img)
            if color_mapped:
                # Biểu diễn trực quan kênh Hue bằng cách giữ nguyên H và đặt S=255, V=255
                hsv_hue_only = np.stack([h_ch, full, full], axis=-1)
                h_vis = cv2.cvtColor(hsv_hue_only, cv2.COLOR_HSV2RGB)
                # Kênh S (Độ bão hòa) và V (Cường độ sáng) hiển thị trực quan qua bảng màu hoặc mức xám
                s_vis = cv2.cvtColor(cv2.applyColorMap(s_ch, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
                v_vis = to_gray_rgb(v_ch)
            else:
                # Quy đổi H từ [0..179] lên [0..255] khi xem ở chế độ Grayscale để dễ nhìn độ tương phản
                h_scaled = np.clip((h_ch.astype(np.float32) * (255.0 / 179.0)), 0, 255).astype(np.uint8)
                h_vis = to_gray_rgb(h_scaled)
                s_vis = to_gray_rgb(s_ch)
                v_vis = to_gray_rgb(v_ch)

            channels_output = [
                ("Kênh H (Hue - Sắc độ màu [0..179])", h_vis),
                ("Kênh S (Saturation - Độ bão hòa)", s_vis),
                ("Kênh V (Value - Độ sáng)", v_vis),
            ]

        else:
            raise ValueError(f"Mô hình màu không hợp lệ: {model_name}")

        return rgb_img, channels_output

    # =========================================================================
    # 3. PHÂN ĐOẠN ẢNH THEO NGƯỠNG MÀU (COLOR THRESHOLDING SEGMENTATION)
    # =========================================================================

    @staticmethod
    def _compute_segmentation_metrics(
        mask: np.ndarray,
        rgb_img: np.ndarray,
        color_space: str
    ) -> SegmentationResult:
        """
        Áp dụng phép toán `cv2.bitwise_and` để trích xuất vật thể từ Mask
        và tính toán các chỉ số thống kê đánh giá chất lượng phân đoạn.
        """
        # Trích xuất đối tượng giữ lại màu gốc bằng cv2.bitwise_and
        result_rgb = cv2.bitwise_and(rgb_img, rgb_img, mask=mask)

        total_pixels = mask.shape[0] * mask.shape[1]
        fg_pixels = int(np.count_nonzero(mask))
        coverage = (fg_pixels / float(total_pixels)) * 100.0 if total_pixels > 0 else 0.0

        # Đếm số thành phần liên thông (trừ nhãn 0 là nền)
        num_labels, _ = cv2.connectedComponents(mask)
        num_components = max(0, int(num_labels) - 1)

        return SegmentationResult(
            color_space=color_space,
            mask=mask,
            result_rgb=result_rgb,
            pixel_count=fg_pixels,
            coverage_ratio=coverage,
            num_components=num_components,
        )

    @classmethod
    def segment_rgb(
        cls,
        rgb_img: np.ndarray,
        lower_rgb: Tuple[int, int, int],
        upper_rgb: Tuple[int, int, int],
    ) -> SegmentationResult:
        """
        Phân đoạn ảnh trên không gian màu RGB sử dụng `cv2.inRange` và `cv2.bitwise_and`.

        Args:
            rgb_img: Ảnh đầu vào chuẩn RGB (H, W, 3) kiểu uint8.
            lower_rgb: Ngưỡng dưới (R_min, G_min, B_min), mỗi giá trị trong [0, 255].
            upper_rgb: Ngưỡng trên (R_max, G_max, B_max), mỗi giá trị trong [0, 255].

        Returns:
            Đối tượng `SegmentationResult` chứa ảnh Mask, ảnh Result và chỉ số thống kê.
        """
        lower_bound = np.array(lower_rgb, dtype=np.uint8)
        upper_bound = np.array(upper_rgb, dtype=np.uint8)

        # Đảm bảo nếu người dùng kéo min > max thì tự động hoán đổi hoặc tạo ngưỡng hợp lệ
        actual_low = np.minimum(lower_bound, upper_bound)
        actual_high = np.maximum(lower_bound, upper_bound)

        mask = cv2.inRange(rgb_img, actual_low, actual_high)
        return cls._compute_segmentation_metrics(mask, rgb_img, color_space="RGB")

    @classmethod
    def segment_hsv(
        cls,
        rgb_img: np.ndarray,
        hsv_img: np.ndarray,
        lower_hsv: Tuple[int, int, int],
        upper_hsv: Tuple[int, int, int],
    ) -> SegmentationResult:
        """
        Phân đoạn ảnh trên không gian màu HSV sử dụng `cv2.inRange` và `cv2.bitwise_and`.
        Hỗ trợ cả trường hợp dải màu Đỏ đi qua điểm 0°/360° (khi H_min > H_max: nối 2 dải Hue).

        Args:
            rgb_img: Ảnh chuẩn RGB (H, W, 3) để lấy màu gốc khi gọi `cv2.bitwise_and`.
            hsv_img: Ảnh chuẩn HSV (H, W, 3) đã được chuyển đổi sẵn để tối ưu tốc độ.
            lower_hsv: Ngưỡng dưới (H_min, S_min, V_min) với H trong [0, 179], S, V trong [0, 255].
            upper_hsv: Ngưỡng trên (H_max, S_max, V_max) với H trong [0, 179], S, V trong [0, 255].

        Returns:
            Đối tượng `SegmentationResult` chứa ảnh Mask, ảnh Result và chỉ số thống kê.
        """
        h_min, s_min, v_min = lower_hsv
        h_max, s_max, v_max = upper_hsv

        s_low, s_high = min(s_min, s_max), max(s_min, s_max)
        v_low, v_high = min(v_min, v_max), max(v_min, v_max)

        if h_min <= h_max:
            lower_bound = np.array([h_min, s_low, v_low], dtype=np.uint8)
            upper_bound = np.array([h_max, s_high, v_high], dtype=np.uint8)
            mask = cv2.inRange(hsv_img, lower_bound, upper_bound)
        else:
            # Trường hợp vòng tròn màu Hue đi qua điểm 0 (ví dụ lọc màu đỏ từ H=170..179 và 0..10)
            lower_1 = np.array([0, s_low, v_low], dtype=np.uint8)
            upper_1 = np.array([h_max, s_high, v_high], dtype=np.uint8)
            lower_2 = np.array([h_min, s_low, v_low], dtype=np.uint8)
            upper_2 = np.array([179, s_high, v_high], dtype=np.uint8)
            mask = cv2.bitwise_or(
                cv2.inRange(hsv_img, lower_1, upper_1),
                cv2.inRange(hsv_img, lower_2, upper_2),
            )

        return cls._compute_segmentation_metrics(mask, rgb_img, color_space="HSV")

    # =========================================================================
    # 4. ĐÁNH GIÁ VÀ SO SÁNH KẾT QUẢ (EVALUATION & COMPARISON)
    # =========================================================================

    @classmethod
    def compare_segmentations(
        cls,
        rgb_img: np.ndarray,
        hsv_img: np.ndarray,
        rgb_bounds: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        hsv_bounds: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
    ) -> Dict[str, object]:
        """
        Thực hiện phân đoạn đồng thời trên cả RGB và HSV, trả về bộ kết quả đặt cạnh nhau
        cùng chỉ số tương đồng IoU (Intersection over Union) giữa 2 phương pháp.
        """
        rgb_res = cls.segment_rgb(rgb_img, rgb_bounds[0], rgb_bounds[1])
        hsv_res = cls.segment_hsv(rgb_img, hsv_img, hsv_bounds[0], hsv_bounds[1])

        # Tính độ giao thoa IoU (Intersection over Union) giữa Mask RGB và Mask HSV
        intersection = np.logical_and(rgb_res.mask > 0, hsv_res.mask > 0).sum()
        union = np.logical_or(rgb_res.mask > 0, hsv_res.mask > 0).sum()
        iou_percent = (float(intersection) / float(union) * 100.0) if union > 0 else 0.0

        return {
            "original_rgb": rgb_img,
            "rgb_segmentation": rgb_res,
            "hsv_segmentation": hsv_res,
            "iou_percent": iou_percent,
        }

    # =========================================================================
    # 5. PHÂN TÍCH & ĐỐI SÁNH TỪNG KÊNH MÀU ĐƠN LẺ VÀ CẢ 4 MÔ HÌNH MÀU
    # =========================================================================

    @classmethod
    def build_channel_static_profiles(
        cls,
        rgb_img: np.ndarray,
        cmy_img: np.ndarray,
        cmyk_img: np.ndarray,
        hsv_img: np.ndarray,
    ) -> List[ChannelStaticProfile]:
        """
        Trích xuất và tính toán trước các chỉ số nội tại (Mean μ, Độ tương phản σ,
        Entropy Shannon, Hệ số tách biệt 2 lớp Otsu η, Độ bất biến chiếu sáng I_inv)
        cho toàn bộ 13 kênh đơn lẻ thuộc 4 hệ màu RGB, CMY, CMYK và HSV.
        """
        h, w = rgb_img.shape[:2]
        zeros = np.zeros((h, w), dtype=np.uint8)
        full = np.full((h, w), 255, dtype=np.uint8)

        r_ch, g_ch, b_ch = rgb_img[:, :, 0], rgb_img[:, :, 1], rgb_img[:, :, 2]
        c_cmy, m_cmy, y_cmy = cmy_img[:, :, 0], cmy_img[:, :, 1], cmy_img[:, :, 2]
        c_k, m_k, y_k, k_ch = cmyk_img[:, :, 0], cmyk_img[:, :, 1], cmyk_img[:, :, 2], cmyk_img[:, :, 3]
        h_ch, s_ch, v_ch = hsv_img[:, :, 0], hsv_img[:, :, 1], hsv_img[:, :, 2]

        # Bản đồ trực quan Color-Mapped của từng kênh
        h_vis = cv2.cvtColor(np.stack([h_ch, full, full], axis=-1), cv2.COLOR_HSV2RGB)
        s_vis = cv2.cvtColor(cv2.applyColorMap(s_ch, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)
        v_vis = cv2.cvtColor(v_ch, cv2.COLOR_GRAY2RGB)
        k_ink = 255 - k_ch
        k_vis = np.stack([k_ink, k_ink, k_ink], axis=-1)

        raw_specs = [
            ("RGB_R", "RGB", "Kênh R", "RGB — Kênh R (Red - Đỏ)", "Trộn màu-sáng (Hệ cộng)", "[0..255]", r_ch, np.stack([r_ch, zeros, zeros], axis=-1)),
            ("RGB_G", "RGB", "Kênh G", "RGB — Kênh G (Green - Lục)", "Trộn màu-sáng (Hệ cộng)", "[0..255]", g_ch, np.stack([zeros, g_ch, zeros], axis=-1)),
            ("RGB_B", "RGB", "Kênh B", "RGB — Kênh B (Blue - Lam)", "Trộn màu-sáng (Hệ cộng)", "[0..255]", b_ch, np.stack([zeros, zeros, b_ch], axis=-1)),
            ("CMY_C", "CMY", "Kênh C (CMY)", "CMY — Kênh C (Cyan - Lục lam)", "Trộn màu-sáng (Hệ trừ)", "[0..255]", c_cmy, np.stack([255 - c_cmy, full, full], axis=-1)),
            ("CMY_M", "CMY", "Kênh M (CMY)", "CMY — Kênh M (Magenta - Hồng sẫm)", "Trộn màu-sáng (Hệ trừ)", "[0..255]", m_cmy, np.stack([full, 255 - m_cmy, full], axis=-1)),
            ("CMY_Y", "CMY", "Kênh Y (CMY)", "CMY — Kênh Y (Yellow - Vàng)", "Trộn màu-sáng (Hệ trừ)", "[0..255]", y_cmy, np.stack([full, full, 255 - y_cmy], axis=-1)),
            ("CMYK_C", "CMYK", "Kênh C (CMYK)", "CMYK — Kênh C (Cyan đã tách K)", "Sắc tố trừ (Đã tách độ tối K)", "[0..255]", c_k, np.stack([255 - c_k, full, full], axis=-1)),
            ("CMYK_M", "CMYK", "Kênh M (CMYK)", "CMYK — Kênh M (Magenta đã tách K)", "Sắc tố trừ (Đã tách độ tối K)", "[0..255]", m_k, np.stack([full, 255 - m_k, full], axis=-1)),
            ("CMYK_Y", "CMYK", "Kênh Y (CMYK)", "CMYK — Kênh Y (Yellow đã tách K)", "Sắc tố trừ (Đã tách độ tối K)", "[0..255]", y_k, np.stack([full, full, 255 - y_k], axis=-1)),
            ("CMYK_K", "CMYK", "Kênh K", "CMYK — Kênh K (Black Key - Độ tối)", "Kênh độ tối độc lập (In ấn)", "[0..255]", k_ch, k_vis),
            ("HSV_H", "HSV", "Kênh H", "HSV — Kênh H (Hue - Sắc độ màu)", "Sắc độ thuần khiết (Bất biến sáng)", "[0..179]", h_ch, h_vis),
            ("HSV_S", "HSV", "Kênh S", "HSV — Kênh S (Saturation - Độ bão hòa)", "Độ tinh khiết màu (Tách nền xám)", "[0..255]", s_ch, s_vis),
            ("HSV_V", "HSV", "Kênh V", "HSV — Kênh V (Value - Cường độ sáng)", "Kênh cường độ chiếu sáng", "[0..255]", v_ch, v_vis),
        ]

        # Mặt nạ điểm ảnh hữu sắc (chromatic pixels) để đo độ bất biến của kênh đối với biến thiên độ sáng V
        chromatic_mask = s_ch > 25
        has_chromatic = int(np.count_nonzero(chromatic_mask)) > 64
        v_chrom = v_ch[chromatic_mask].astype(np.float32) if has_chromatic else v_ch.ravel().astype(np.float32)
        v_std = float(v_chrom.std())
        v_centered = v_chrom - float(v_chrom.mean())

        bins = np.arange(256, dtype=np.float64)
        profiles: List[ChannelStaticProfile] = []

        for cid, model, sname, dname, rgroup, rng_str, raw_arr, col_vis in raw_specs:
            if cid == "HSV_H":
                scaled = np.clip(np.round(raw_arr.astype(np.float32) * (255.0 / 179.0)), 0, 255).astype(np.uint8)
                native_mean = float(np.mean(raw_arr))
            else:
                scaled = raw_arr
                native_mean = float(np.mean(raw_arr))

            gray_rgb = cv2.cvtColor(scaled, cv2.COLOR_GRAY2RGB)

            # Tính nhanh Mean, Std, Entropy và Otsu η từ Histogram 256 mức
            hist = np.bincount(scaled.ravel(), minlength=256).astype(np.float64)
            p = hist / float(scaled.size)
            mean8 = float(np.sum(p * bins))
            var8 = float(np.sum(p * ((bins - mean8) ** 2)))
            std8 = float(np.sqrt(max(0.0, var8)))

            p_nz = p[p > 0]
            entropy = float(-np.sum(p_nz * np.log2(p_nz)))

            omega = np.cumsum(p)
            mu_k = np.cumsum(p * bins)
            mu_t = mu_k[-1]
            denom_o = omega * (1.0 - omega)
            valid = denom_o > 1e-9
            sigma_b2 = np.zeros(256, dtype=np.float64)
            sigma_b2[valid] = ((mu_t * omega[valid] - mu_k[valid]) ** 2) / denom_o[valid]
            otsu_t = int(np.argmax(sigma_b2))
            otsu_eta = float((sigma_b2[otsu_t] / var8) * 100.0) if var8 > 1e-6 else 0.0
            otsu_mask = np.where(scaled >= otsu_t, 255, 0).astype(np.uint8)

            # Tính độ bất biến chiếu sáng nội màu I_inv = (1 - E_sector[|corr(I_c, V)|]) * 100%
            # Phân nhóm điểm ảnh hữu sắc theo 12 cung sắc độ (mỗi cung 15 unit Hue = 30°)
            # để đo chính xác mức độ biến thiên của kênh khi cường độ sáng V thay đổi trên CÙNG MỘT MÀU VẬT THỂ.
            if cid in ("HSV_V", "CMYK_K"):
                illum_inv = 0.0
            elif has_chromatic:
                h_chrom = h_ch[chromatic_mask]
                # Dịch nhẹ +7 để tâm màu Đỏ ( quanh 0 / 179 ) nằm trọn trong cùng một cung sắc độ
                sector_ids = ((h_chrom.astype(np.int32) + 7) % 180) // 15
                a_all = raw_arr[chromatic_mask].astype(np.float32) if cid == "HSV_H" else scaled[chromatic_mask].astype(np.float32)

                weighted_corr_sum = 0.0
                weight_total = 0.0
                for sec in range(12):
                    sec_mask = sector_ids == sec
                    cnt = int(np.count_nonzero(sec_mask))
                    if cnt < 40:
                        continue
                    v_sec = v_chrom[sec_mask]
                    v_s_std = float(v_sec.std())
                    if v_s_std < 3.0:
                        continue
                    a_sec = a_all[sec_mask]
                    if cid == "HSV_H":
                        # Chuẩn hóa độ lệch góc tuần hoàn quanh tâm cung về thang tương đương 8-bit
                        a_unwrap = ((a_sec + 90.0) % 180.0) if sec == 0 else a_sec
                        # Tỷ số biến thiên nội cung của H so với biến thiên của V
                        rel_var = min(1.0, (float(a_unwrap.std()) * (255.0 / 30.0)) / max(10.0, v_s_std))
                        a_s_std = float(a_unwrap.std())
                        if a_s_std > 1e-5:
                            raw_c = abs(float(np.mean((a_unwrap - float(a_unwrap.mean())) * (v_sec - float(v_sec.mean()))) / (a_s_std * v_s_std)))
                        else:
                            raw_c = 0.0
                        sec_dep = raw_c * rel_var
                    else:
                        a_s_std = float(a_sec.std())
                        if a_s_std > 1.5:
                            raw_c = abs(float(np.mean((a_sec - float(a_sec.mean())) * (v_sec - float(v_sec.mean()))) / (a_s_std * v_s_std)))
                            amp_ratio = min(1.0, a_s_std / max(8.0, v_s_std * 0.5))
                            sec_dep = raw_c * amp_ratio
                        else:
                            sec_dep = 0.0
                    weighted_corr_sum += sec_dep * cnt
                    weight_total += cnt

                avg_dep = (weighted_corr_sum / weight_total) if weight_total > 0 else 0.5
                illum_inv = max(0.0, min(100.0, (1.0 - avg_dep) * 100.0))
            else:
                illum_inv = 50.0

            profiles.append(
                ChannelStaticProfile(
                    channel_id=cid,
                    model_name=model,
                    short_name=sname,
                    display_name=dname,
                    role_group=rgroup,
                    native_range_str=rng_str,
                    raw_channel=raw_arr,
                    scaled_u8=scaled,
                    color_vis=col_vis,
                    gray_vis=gray_rgb,
                    mean_val=mean8,
                    native_mean_val=native_mean,
                    std_val=std8,
                    entropy_bits=entropy,
                    otsu_threshold=otsu_t,
                    otsu_mask=otsu_mask,
                    otsu_eta=otsu_eta,
                    illum_invariance=illum_inv,
                )
            )

        return profiles

    @classmethod
    def evaluate_all_channels_and_models(
        cls,
        rgb_img: np.ndarray,
        cmy_img: np.ndarray,
        cmyk_img: np.ndarray,
        hsv_img: np.ndarray,
        static_profiles: List[ChannelStaticProfile],
        rgb_bounds: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        hsv_bounds: Tuple[Tuple[int, int, int], Tuple[int, int, int]],
        rgb_seg: Optional[SegmentationResult] = None,
        hsv_seg: Optional[SegmentationResult] = None,
    ) -> Dict[str, object]:
        """
        Đánh giá thực nghiệm từng kênh màu đơn lẻ (13 kênh) và tổng hợp xếp hạng cả 4 mô hình màu
        (RGB, CMY, CMYK, HSV) đối với vùng đối tượng mục tiêu hiện tại.
        """
        if rgb_seg is None:
            rgb_seg = cls.segment_rgb(rgb_img, rgb_bounds[0], rgb_bounds[1])
        if hsv_seg is None:
            hsv_seg = cls.segment_hsv(rgb_img, hsv_img, hsv_bounds[0], hsv_bounds[1])

        total_px = rgb_img.shape[0] * rgb_img.shape[1]

        # Xác định vùng đối tượng mục tiêu tham chiếu (Target Reference Mask):
        # - Nếu người dùng đang lọc một màu cụ thể ở Tab 2 (coverage < 92%), dùng mặt nạ mục tiêu tương ứng.
        # - Nếu Tab 2 đang mở rộng toàn dải (Reset ~100%), tự động lấy mặt nạ Otsu của kênh S (tách toàn bộ vật thể màu khỏi nền).
        if 0.05 <= hsv_seg.coverage_ratio <= 92.0:
            target_bool = hsv_seg.mask > 0
            target_mode_label = "Theo vùng màu mục tiêu đang lọc ở Tab 2"
        elif 0.05 <= rgb_seg.coverage_ratio <= 92.0:
            target_bool = rgb_seg.mask > 0
            target_mode_label = "Theo vùng màu RGB đang lọc ở Tab 2"
        else:
            s_prof = next(p for p in static_profiles if p.channel_id == "HSV_S")
            v_prof = next(p for p in static_profiles if p.channel_id == "HSV_V")
            base_mask = s_prof.otsu_mask if s_prof.std_val > 10.0 else v_prof.otsu_mask
            target_bool = base_mask > 0
            target_mode_label = "Toàn bộ vật thể nổi bật trên ảnh (Tự động Otsu)"

        target_count = int(np.count_nonzero(target_bool))
        has_valid_target = target_count >= 16

        channel_results: List[ChannelEvaluationResult] = []
        channel_map: Dict[str, ChannelEvaluationResult] = {}

        for prof in static_profiles:
            arr = prof.raw_channel
            if has_valid_target:
                t_vals = arr[target_bool]
                # Lấy mẫu bước nhảy nhỏ nếu mảng lớn để tính phân vị tức thì (< 0.05 ms)
                sample_vals = t_vals[::4] if t_vals.size > 4000 else t_vals
                if prof.channel_id == "HSV_H" and (sample_vals < 30).any() and (sample_vals > 150).any():
                    low_part = sample_vals[sample_vals < 90]
                    high_part = sample_vals[sample_vals >= 90]
                    hi_l = max(1, int(np.percentile(low_part, 98))) if low_part.size > 0 else 12
                    lo_h = min(177, int(np.percentile(high_part, 2))) if high_part.size > 0 else 165
                    single_mask = cv2.bitwise_or(
                        cv2.inRange(arr, 0, hi_l),
                        cv2.inRange(arr, lo_h, 179),
                    )
                    th_desc = f"H: [0..{hi_l}] + [{lo_h}..179]"
                else:
                    lo = int(np.percentile(sample_vals, 3))
                    hi = int(np.percentile(sample_vals, 97))
                    if lo == hi:
                        max_lim = 179 if prof.channel_id == "HSV_H" else 255
                        lo = max(0, lo - 1)
                        hi = min(max_lim, hi + 1)
                    single_mask = cv2.inRange(arr, lo, hi)
                    ch_sym = prof.short_name.replace("Kênh ", "").split(" ")[0]
                    th_desc = f"{ch_sym}: [{lo}..{hi}]"

                m_bool = single_mask > 0
                inter = int(np.count_nonzero(m_bool & target_bool))
                union = int(np.count_nonzero(m_bool | target_bool))
                t_iou = (float(inter) / float(union) * 100.0) if union > 0 else 0.0
            else:
                single_mask = prof.otsu_mask
                th_desc = f"Otsu T* = {prof.otsu_threshold}"
                t_iou = prof.otsu_eta

            fg_px = int(np.count_nonzero(single_mask))
            cov = (float(fg_px) / float(total_px) * 100.0) if total_px > 0 else 0.0
            n_lbl, _ = cv2.connectedComponents(single_mask)
            n_cc = max(0, int(n_lbl) - 1)
            single_res_rgb = cv2.bitwise_and(rgb_img, rgb_img, mask=single_mask)

            # Công thức chấm điểm chất lượng kênh tổng hợp (thang 100):
            # 45% khả năng bóc tách đúng mục tiêu đơn kênh + 30% độ tách biệt lớp Otsu η + 25% độ bất biến ánh sáng
            overall = 0.45 * t_iou + 0.30 * prof.otsu_eta + 0.25 * prof.illum_invariance

            ev = ChannelEvaluationResult(
                profile=prof,
                single_mask=single_mask,
                single_result_rgb=single_res_rgb,
                threshold_desc=th_desc,
                target_iou=t_iou,
                coverage_ratio=cov,
                pixel_count=fg_px,
                num_components=n_cc,
                overall_score=overall,
            )
            channel_results.append(ev)
            channel_map[prof.channel_id] = ev

        # Xếp hạng toàn bộ 13 kênh theo overall_score giảm dần
        ranked_channels = sorted(channel_results, key=lambda x: x.overall_score, reverse=True)
        for idx, item in enumerate(ranked_channels, start=1):
            item.rank = idx

        # --- Đánh giá đồng bộ cả 4 mô hình không gian màu (RGB, CMY, CMYK, HSV) ---
        # 1. CMY đối ngẫu tuyến tính với ngưỡng RGB: C = 255 - R, M = 255 - G, Y = 255 - B
        r_lo = np.minimum(np.array(rgb_bounds[0], dtype=np.int32), np.array(rgb_bounds[1], dtype=np.int32))
        r_hi = np.maximum(np.array(rgb_bounds[0], dtype=np.int32), np.array(rgb_bounds[1], dtype=np.int32))
        cmy_low = np.clip(255 - r_hi, 0, 255).astype(np.uint8)
        cmy_high = np.clip(255 - r_lo, 0, 255).astype(np.uint8)
        cmy_mask = cv2.inRange(cmy_img, cmy_low, cmy_high)
        cmy_seg = cls._compute_segmentation_metrics(cmy_mask, rgb_img, color_space="CMY")

        # 2. CMYK 4 kênh: trích xuất dải ngưỡng 4 kênh [C, M, Y, K] trên vùng mục tiêu
        if has_valid_target:
            cmyk_vals = cmyk_img[target_bool]
            cmyk_sub = cmyk_vals[::4] if cmyk_vals.shape[0] > 4000 else cmyk_vals
            cmyk_lo = np.percentile(cmyk_sub, 2, axis=0).astype(np.uint8)
            cmyk_hi = np.percentile(cmyk_sub, 98, axis=0).astype(np.uint8)
            cmyk_mask = cv2.inRange(cmyk_img, cmyk_lo, cmyk_hi)
        else:
            cmyk_mask = channel_map["CMYK_K"].single_mask
        cmyk_seg = cls._compute_segmentation_metrics(cmyk_mask, rgb_img, color_space="CMYK")

        def calc_iou_with_target(seg_mask: np.ndarray) -> float:
            if not has_valid_target:
                return 100.0
            mb = seg_mask > 0
            inter = int(np.count_nonzero(mb & target_bool))
            uni = int(np.count_nonzero(mb | target_bool))
            return (float(inter) / float(uni) * 100.0) if uni > 0 else 0.0

        model_specs = [
            (
                "HSV",
                "H, S, V (3 kênh)",
                hsv_seg,
                "Tách biệt hoàn toàn Sắc độ (H), Độ bão hòa (S) và Độ sáng (V); kháng bóng đổ 3D tốt nhất.",
            ),
            (
                "CMYK",
                "C, M, Y, K (4 kênh)",
                cmyk_seg,
                "Tách độ tối chung ra kênh K giúp 3 kênh sắc tố C, M, Y ổn định hơn hẳn RGB và CMY.",
            ),
            (
                "RGB",
                "R, G, B (3 kênh)",
                rgb_seg,
                "Trực quan cho màn hình hiển thị nhưng trộn lẫn màu sắc với độ sáng, dễ khuyết bóng tối.",
            ),
            (
                "CMY",
                "C, M, Y (3 kênh)",
                cmy_seg,
                "Đối ngẫu bù tuyến tính (255 - RGB) với hệ RGB; vẫn bị phụ thuộc mạnh vào cường độ sáng.",
            ),
        ]

        model_evals: List[ColorModelEvaluation] = []
        for m_name, ch_str, m_seg, summary in model_specs:
            m_channels = [c for c in channel_results if c.profile.model_name == m_name]
            best_ch = max(m_channels, key=lambda c: c.overall_score)
            avg_eta = float(np.mean([c.profile.otsu_eta for c in m_channels]))
            max_inv = float(max(c.profile.illum_invariance for c in m_channels))
            m_iou = calc_iou_with_target(m_seg.mask)
            m_score = 0.40 * m_iou + 0.30 * best_ch.overall_score + 0.15 * avg_eta + 0.15 * max_inv

            model_evals.append(
                ColorModelEvaluation(
                    model_name=m_name,
                    channels_str=ch_str,
                    best_channel_name=best_ch.profile.short_name,
                    best_channel_score=best_ch.overall_score,
                    avg_otsu_eta=avg_eta,
                    max_illum_invariance=max_inv,
                    multi_segmentation=m_seg,
                    multi_target_iou=m_iou,
                    model_score=m_score,
                    strength_summary=summary,
                )
            )

        ranked_models = sorted(model_evals, key=lambda m: m.model_score, reverse=True)
        for idx, m_ev in enumerate(ranked_models, start=1):
            m_ev.rank = idx

        return {
            "original_rgb": rgb_img,
            "rgb_segmentation": rgb_seg,
            "hsv_segmentation": hsv_seg,
            "iou_percent": (
                float(np.logical_and(rgb_seg.mask > 0, hsv_seg.mask > 0).sum())
                / float(max(1, np.logical_or(rgb_seg.mask > 0, hsv_seg.mask > 0).sum()))
                * 100.0
            ),
            "target_mode_label": target_mode_label,
            "channels_by_id": channel_map,
            "ranked_channels": ranked_channels,
            "ranked_models": ranked_models,
        }

    @staticmethod
    def explain_pair_comparison(
        ch_a: ChannelEvaluationResult,
        ch_b: ChannelEvaluationResult,
    ) -> Dict[str, object]:
        """
        Đối sánh định lượng trực tiếp 1–1 giữa Kênh A và Kênh B, tính độ giao thoa mặt nạ
        và sinh lời giải thích học thuật chi tiết: Kênh nào tốt hơn và vì sao.
        """
        pa, pb = ch_a.profile, ch_b.profile
        ma, mb = ch_a.single_mask > 0, ch_b.single_mask > 0
        inter = int(np.count_nonzero(ma & mb))
        union = int(np.count_nonzero(ma | mb))
        pair_iou = (float(inter) / float(union) * 100.0) if union > 0 else 0.0

        dual_pairs = {
            frozenset(("RGB_R", "CMY_C")),
            frozenset(("RGB_G", "CMY_M")),
            frozenset(("RGB_B", "CMY_Y")),
            frozenset(("HSV_V", "CMYK_K")),
        }
        score_diff = ch_a.overall_score - ch_b.overall_score

        def _tag(p: ChannelStaticProfile, prefix: str = "Hệ ") -> str:
            return p.short_name if f"({p.model_name})" in p.short_name else f"{p.short_name} ({prefix}{p.model_name})"

        if pa.channel_id == pb.channel_id:
            verdict = f"⚖️ Đang chọn cùng một kênh: {pa.display_name}"
            why = (
                f"Hãy chọn 2 kênh màu khác nhau trên thanh công cụ để hệ thống đối sánh trực tiếp. "
                f"Hiện tại <b>{_tag(pa)}</b> đạt điểm tổng hợp <b>{ch_a.overall_score:.1f}/100</b> "
                f"(Hạng <b>#{ch_a.rank}/13</b>)."
            )
            winner_tag = "TIE"
        elif frozenset((pa.channel_id, pb.channel_id)) in dual_pairs or abs(score_diff) < 0.25:
            winner_tag = "TIE"
            verdict = (
                f"⚖️ KẾT LUẬN ĐỐI SÁNH: {_tag(pa, '')} VÀ "
                f"{_tag(pb, '')} TƯƠNG ĐƯƠNG NHAU ({ch_a.overall_score:.1f} vs {ch_b.overall_score:.1f}/100)"
            )
            why = (
                f"• <b>Vì sao tương đương:</b> Đây là cặp kênh <b>đối ngẫu phần bù tuyến tính</b> "
                f"(<code>I₂ = 255 - I₁</code>). Do phép lấy phần bù chỉ đảo chiều sáng – tối mà không làm thay đổi "
                f"khoảng cách tương đối giữa các điểm ảnh, cả hai kênh có cùng độ tương phản "
                f"(<b>σ = {pa.std_val:.1f}</b>), cùng lượng thông tin Entropy (<b>{pa.entropy_bits:.2f} bits</b>), "
                f"cùng độ tách biệt Otsu (<b>η = {pa.otsu_eta:.1f}%</b>) và cùng độ chính xác tách mục tiêu "
                f"(<b>IoU = {ch_a.target_iou:.1f}%</b>).<br>"
                f"• <b>Khác biệt ứng dụng:</b> <b>{pa.model_name}</b> tối ưu cho phát xạ ánh sáng màn hình, còn "
                f"<b>{pb.model_name}</b> biểu diễn mức độ hấp thụ mực in trên giấy trắng."
            )
        else:
            if score_diff > 0:
                win, lose = ch_a, ch_b
                winner_tag = "A"
            else:
                win, lose = ch_b, ch_a
                winner_tag = "B"

            pw, pl = win.profile, lose.profile
            verdict = (
                f"🏆 KẾT LUẬN ĐỐI SÁNH: {_tag(pw)} TỐT HƠN "
                f"{_tag(pl)} — Điểm: {win.overall_score:.1f} vs {lose.overall_score:.1f}/100"
            )

            reasons: List[str] = []
            if win.target_iou - lose.target_iou >= 3.0:
                reasons.append(
                    f"khả năng tự bóc tách đúng vùng đối tượng mục tiêu cao vượt trội "
                    f"(<b>IoU đơn kênh đạt {win.target_iou:.1f}%</b> so với <b>{lose.target_iou:.1f}%</b> của {pl.short_name})"
                )
            if pw.illum_invariance - pl.illum_invariance >= 5.0:
                reasons.append(
                    f"độ bền vững trước bóng đổ và biến thiên chiếu sáng cao hơn hẳn "
                    f"(<b>bất biến sáng {pw.illum_invariance:.1f}%</b> so với <b>{pl.illum_invariance:.1f}%</b>)"
                )
            if pw.otsu_eta - pl.otsu_eta >= 3.0:
                reasons.append(
                    f"phân bố Histogram tách bạch vật thể – nền rõ nét hơn "
                    f"(<b>hệ số Otsu η = {pw.otsu_eta:.1f}%</b> so với <b>{pl.otsu_eta:.1f}%</b>)"
                )
            if not reasons:
                reasons.append(
                    f"cân bằng tốt hơn giữa độ tách biệt lớp (<b>η = {pw.otsu_eta:.1f}%</b>) và độ ổn định màu"
                )

            # Giải thích bản chất vật lý chuyên sâu theo từng loại kênh thắng
            if pw.channel_id == "HSV_H":
                physics_note = (
                    f"Bản chất: <b>Kênh H (Hue)</b> cô lập hoàn toàn góc pha sắc độ màu thuần khiết khỏi cường độ sáng. "
                    f"Khi bề mặt vật thể 3D bị đổ bóng tối, kênh <b>{pl.short_name}</b> bị suy giảm giá trị hoặc lẫn sang các màu tổ hợp khác, "
                    f"trong khi kênh <b>H</b> giữ nguyên giá trị giúp tách trọn vẹn biên dạng vật thể."
                )
            elif pw.channel_id == "HSV_S":
                physics_note = (
                    f"Bản chất: <b>Kênh S (Saturation)</b> đo độ tinh khiết sắc tố nên tách biệt gần như tuyệt đối "
                    f"(<b>η = {pw.otsu_eta:.1f}%</b>) toàn bộ các vật thể có màu rực rỡ ra khỏi phông nền xám/trắng vô sắc."
                )
            elif pw.model_name == "CMYK" and pw.channel_id != "CMYK_K":
                physics_note = (
                    f"Bản chất: Trong hệ <b>CMYK</b>, thành phần bóng tối chung đã được rút sang kênh <b>K</b> qua phép chia chuẩn hóa "
                    f"<code>(1 - K)</code>, giúp <b>{pw.short_name}</b> khử được nhiễu độ sáng tốt hơn hẳn kênh trộn màu-sáng <b>{pl.short_name}</b>."
                )
            elif pl.channel_id in ("HSV_V", "CMYK_K"):
                physics_note = (
                    f"Bản chất: <b>{pl.short_name}</b> chỉ biểu diễn cường độ sáng/tối thuần túy (bất biến sắc màu = 0%) nên không thể phân biệt "
                    f"các vật thể khác màu có cùng độ sáng, trong khi <b>{pw.short_name}</b> mang thông tin chọn lọc sắc thái màu."
                )
            else:
                physics_note = (
                    f"Bản chất: Đối với màu mục tiêu đang xét, phổ phản xạ trên <b>{pw.short_name}</b> có chênh lệch tương phản giữa đối tượng "
                    f"và phông nền lớn hơn so với <b>{pl.short_name}</b>."
                )

            why = (
                f"• <b>Vì sao {_tag(pw, '')} tốt hơn:</b> Vượt trội hơn <b>+{abs(score_diff):.1f} điểm</b> nhờ "
                + ", ".join(reasons)
                + f".<br>• <b>Giải thích toán học & quang học:</b> {physics_note}"
            )

        return {
            "winner": winner_tag,
            "pair_mask_iou": pair_iou,
            "verdict_headline": verdict,
            "why_html": why,
        }

