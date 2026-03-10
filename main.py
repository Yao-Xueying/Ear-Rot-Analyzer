import os
import sys
import csv
import numpy as np
import cv2
import onnxruntime as ort

# Check dependencies
try:
    import spectral.io.envi as envi
except ImportError:
    print("Error: Library 'spectral' not found.")
    sys.exit(1)

from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QListWidget, QFileDialog, QTableWidget,
    QTableWidgetItem, QStatusBar, QMessageBox, QFrame, QHeaderView,
    QSizePolicy
)
from PyQt5.QtGui import QPixmap, QImage, QIcon


# Numpy implementation of Savitzky-Golay filter
def savgol_filter_np(x, window_length=11, polyorder=2, axis=1):
    if window_length % 2 == 0 or window_length < 3:
        raise ValueError("window_length must be odd and >= 3")
    if polyorder >= window_length:
        raise ValueError("polyorder must be < window_length")

    half = window_length // 2
    t = np.arange(-half, half + 1, dtype=np.float32)
    A = np.vander(t, polyorder + 1, increasing=True)

    pinv = np.linalg.pinv(A)
    coeff = pinv[0].astype(np.float32)

    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (half, half)
    xpad = np.pad(x, pad_width, mode="reflect")

    xpad = np.moveaxis(xpad, axis, -1)
    L = xpad.shape[-1] - window_length + 1
    if L <= 0:
        raise ValueError("Input is too short for the specified window_length")

    strides = xpad.strides
    shape = xpad.shape[:-1] + (L, window_length)
    strd = strides[:-1] + (strides[-1], strides[-1])
    windows = np.lib.stride_tricks.as_strided(xpad, shape=shape, strides=strd)

    out = np.tensordot(windows, coeff, axes=([-1], [0])).astype(np.float32)
    out = np.moveaxis(out, -1, axis)
    return out


# Setup paths
if getattr(sys, 'frozen', False):
    BASE_DIR = os.path.dirname(sys.executable)
else:
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, 'models', 'Model_CNNLSTM_Epoch100.onnx')
APP_ICON_PATH = os.path.join(BASE_DIR, 'logo', 'icon.ico')


# Configuration
SELECTED_BANDS_LIST = [1, 3, 4, 7, 8, 11, 12, 14, 15, 17, 19, 20, 26, 27, 28, 31, 32, 33, 37, 39, 43, 47, 51, 53, 58, 61, 62, 65, 66, 67, 73, 74, 77, 79, 83, 84, 85, 91, 93, 94, 95, 96, 98, 102, 105, 106, 107, 110, 112, 114, 115, 116, 118, 119, 122, 124, 125, 129, 131, 132, 135, 138, 140, 145, 146, 152, 153, 154, 155, 156, 159, 160, 161, 162, 163, 164, 166, 167, 168, 171, 172, 178, 179, 181, 183, 185, 191, 192, 193, 195, 198, 199, 200, 202, 204, 205, 210, 212, 214, 215, 217, 219, 224, 225, 226, 227, 228, 229, 230, 232, 233, 234, 235, 236, 239, 243, 244, 246, 247, 249, 251, 252, 254, 256, 258, 260, 262, 263, 265, 266, 267, 269, 272, 274, 276, 281, 282, 283, 284, 285, 288, 289, 290, 291, 292, 294, 297, 299, 301, 302, 306, 307, 308, 309, 312, 313, 322, 325, 326, 327, 328, 331, 333, 336, 337, 339, 343, 344, 345, 347, 348, 349, 351, 352, 355, 356, 358, 361, 362, 364, 365, 368, 369, 370, 372, 374, 375, 376, 377, 380, 381, 382, 383, 385, 387, 388, 389, 391, 392, 393, 394, 397, 400, 402, 404, 405, 406, 412, 417, 418, 423, 425, 427, 428, 432, 435, 436, 437, 440, 443, 444, 445, 446, 447, 449, 456, 457, 459, 460, 462, 467, 468, 470, 473, 474, 475, 478, 479, 482, 483, 485, 490, 491, 492, 493, 495, 500, 504, 505, 506, 507, 509, 512]

SG_WINDOW = 11; SG_POLY = 2
DEFAULT_RGB_BANDS = [292, 169, 97]
T_CONSISTENCY = 0.65; ALPHA_VAL = 0.55
BLACK_THRESHOLD = 0.25 * 255; MIN_BLACK_HOLE = 400; MIN_DISEASE_AREA = 800


# Core inference model
class HSIDeepLearningModel:
    def __init__(self, model_path):
        self.session = None; self.selected_bands = np.array(SELECTED_BANDS_LIST) - 1

        try:
            available = ort.get_available_providers()
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if 'CUDAExecutionProvider' in available else ['CPUExecutionProvider']

            if os.path.exists(model_path):
                self.session = ort.InferenceSession(model_path, providers=providers)
                self.input_name = self.session.get_inputs()[0].name
                self.engine_name = self.session.get_providers()[0]
            else:
                self.engine_name = f"MISSING: {os.path.basename(model_path)}"
        except Exception as e:
            self.engine_name = "Engine Error (Check DLLs)"
            self.error_detail = str(e)

    def predict_proba(self, cube_raw):
        if self.session is None: raise RuntimeError("Model not loaded.")
        h, w, b = cube_raw.shape
        pixels = cube_raw.reshape(-1, b).astype(np.float32)

        pixels_sg = savgol_filter_np(pixels, window_length=SG_WINDOW, polyorder=SG_POLY, axis=1)

        p_max = pixels_sg.max(axis=1, keepdims=True) + 1e-7
        pixels_norm = pixels_sg / p_max
        x_in = pixels_norm[:, self.selected_bands].astype(np.float32)
        x_in = np.expand_dims(x_in, axis=2).transpose(1, 0, 2)

        batch_size = 4096; probs = []
        for i in range(0, x_in.shape[1], batch_size):
            batch = x_in[:, i:i+batch_size, :]
            out = self.session.run(None, {self.input_name: batch})[0]
            if out.ndim == 3: out = out[-1] if out.shape[0] == x_in.shape[0] else out[:, -1, :]
            exp_out = np.exp(out - np.max(out, axis=1, keepdims=True))
            softmax_out = exp_out / np.sum(exp_out, axis=1, keepdims=True)
            probs.append(softmax_out[:, 1])
        return np.concatenate(probs).reshape(h, w)


# Worker thread for background processing
class AnalysisWorker(QThread):
    progress_signal = pyqtSignal(str)
    result_signal = pyqtSignal(dict)
    finished_signal = pyqtSignal()
    error_signal = pyqtSignal(str)

    def __init__(self, model, file_paths, pixel_to_mm):
        super().__init__()
        self.model = model; self.file_paths = file_paths; self.pixel_to_mm = pixel_to_mm; self.is_running = True

    def orb_sliding_window_crop(self, img_bgr):
        try:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY); gray = cv2.medianBlur(gray, 5)
            _, mask = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
            H, W = gray.shape; win_w = max(120, int(0.12 * W))
            template = gray[:, 0:win_w]
            orb = cv2.ORB_create(nfeatures=1200, scaleFactor=1.2, nlevels=1)
            kp1, des1 = orb.detectAndCompute(template, None)
            if des1 is None: return W
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True); max_s, cut = -1, W
            for x in range(win_w, W - win_w, 10):
                if not self.is_running: return W
                roi = gray[:, x : x + win_w]; kp2, des2 = orb.detectAndCompute(roi, None)
                if des2 is None or len(kp2) < 4: continue
                matches = matcher.match(des1, des2)
                if len(matches) < 4: continue
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                _, m = cv2.estimateAffinePartial2D(pts2, pts1, method=cv2.RANSAC)
                if m is not None:
                    s = np.sum(m);
                    if s > max_s: max_s, cut = s, x
            return cut if max_s > 5 else W
        except: return img_bgr.shape[1]

    def _load_data(self, path):
        try:
            load_path = path
            if path.lower().endswith('.spe'):
                base = os.path.splitext(path)[0]
                if os.path.exists(base + '.hdr'): load_path = base + '.hdr'
            if load_path.lower().endswith('.hdr'):
                base = os.path.splitext(load_path)[0]; cube = None
                for ext in ['.spe', '.img', '.dat', '.raw', '']:
                    if os.path.exists(base + ext):
                        cube = envi.open(load_path, base + ext).open_memmap(); break
                if cube is None: cube = envi.open(load_path).open_memmap()
            if cube is None: return None, None, False, "Invalid Data"
            b_r, b_g, b_b = DEFAULT_RGB_BANDS
            def m2g(img): vmin, vmax = np.min(img), np.max(img); return (img - vmin) / (vmax - vmin + 1e-7)
            bgr = cv2.merge([m2g(cube[:,:,b_b]), m2g(cube[:,:,b_g]), m2g(cube[:,:,b_r])]); bgr = (bgr * 255).astype(np.uint8)
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY); _, th = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
            coords = np.column_stack(np.where(th > 0))
            needs_rot = (coords.max(axis=0)[0] - coords.min(axis=0)[0]) > (coords.max(axis=0)[1] - coords.min(axis=0)[1]) if len(coords)>0 else bgr.shape[0]>bgr.shape[1]
            if needs_rot: bgr = cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE)
            return cube, bgr, needs_rot, "OK"
        except Exception as e: return None, None, False, str(e)

    def run(self):
        for path in self.file_paths:
            if not self.is_running: break
            fname = os.path.basename(path).replace('.hdr', '')
            self.progress_signal.emit(f"Processing: {fname}...")
            cube, rgb_p, needs_rot, msg = self._load_data(path)
            if cube is None: continue
            try:
                cube_w = np.rot90(cube, k=-1, axes=(0, 1)) if needs_rot else cube
                cut = self.orb_sliding_window_crop(rgb_p)
                cube_c = cube_w[:, :cut, :]; rgb_c = rgb_p[:, :cut]
                prob = self.model.predict_proba(cube_c)
                gray = cv2.cvtColor(rgb_c, cv2.COLOR_BGR2GRAY)
                _, m_roi = cv2.threshold(gray, 5, 255, cv2.THRESH_BINARY)
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
                corn_hull = cv2.morphologyEx(m_roi, cv2.MORPH_CLOSE, k)
                cnts, _ = cv2.findContours(corn_hull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for c in cnts: cv2.drawContours(corn_hull, [c], -1, 255, thickness=cv2.FILLED)
                b, g, r = cv2.split(rgb_c)
                m_blk = (r < BLACK_THRESHOLD) & (g < BLACK_THRESHOLD) & (b < BLACK_THRESHOLD) & (corn_hull > 0)
                n, l, s, _ = cv2.connectedComponentsWithStats(m_blk.astype(np.uint8))
                for i in range(1, n):
                    if s[i, 4] >= MIN_BLACK_HOLE: prob[l == i] = 0.98
                prob = cv2.bilateralFilter(prob.astype(np.float32), 9, 0.1, 5)
                m_les = (prob >= T_CONSISTENCY) & (corn_hull > 0) & (gray < 230)
                m_les = m_les.astype(np.uint8)
                k2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
                m_les = cv2.morphologyEx(m_les, cv2.MORPH_CLOSE, k2); m_les = cv2.morphologyEx(m_les, cv2.MORPH_OPEN, k2)
                n_l, l_l, s_l, _ = cv2.connectedComponentsWithStats(m_les)
                m_final = np.zeros_like(m_les)
                for i in range(1, n_l):
                    if s_l[i, 4] >= MIN_DISEASE_AREA: m_final[l_l == i] = 1
                px_area = self.pixel_to_mm ** 2
                p_patch = rgb_c.shape[0]*rgb_c.shape[1]; p_ker = np.count_nonzero(corn_hull); p_les = np.count_nonzero(m_final)
                ov = rgb_c.copy(); ov_b, ov_g, ov_r = cv2.split(ov)
                ov_r[m_final.astype(bool)] = (ov_r[m_final.astype(bool)]*(1-ALPHA_VAL) + 255*ALPHA_VAL).astype(np.uint8)
                ov_img = cv2.merge([ov_b, ov_g, ov_r])
                res_data = {
                    "fname": fname,
                    "row_data": [
                        fname, f"{p_patch*px_area:.2f}", f"{(p_ker/p_patch*100):.2f}",
                        f"{p_ker*px_area:.2f}", f"{p_les*px_area:.2f}",
                        f"{(p_les/p_patch*100):.2f}", f"{(p_les/p_ker*100):.2f}"
                    ],
                    "imgs": (rgb_p, rgb_c, corn_hull, ov_img)
                }
                self.result_signal.emit(res_data)
            except Exception as e:
                self.error_signal.emit(f"Error processing {fname}: {e}")
        self.finished_signal.emit()


# Main GUI class
class EarRotAnalyzer(QMainWindow):
    def __init__(self):
        super().__init__()
        self.pixel_to_mm = 0.13; self.image_paths = []; self.results = []; self.image_cache = {}
        self.setWindowTitle("Ear Rot Analyzer")
        self.resize(1600, 1050)

        if os.path.exists(APP_ICON_PATH):
            self.setWindowIcon(QIcon(APP_ICON_PATH))

        self._build_ui(); self._apply_classic_style()
        self.model = HSIDeepLearningModel(MODEL_PATH)

        if "Error" in self.model.engine_name:
             QMessageBox.critical(self, "DLL Load Failed",
                                 f"System encountered a DLL error:\n{self.model.error_detail}\n\n"
                                 "Please install 'Microsoft Visual C++ Redistributable 2015-2022'.")

        self._set_status(f"System Ready. [Engine: {self.model.engine_name}]")
        self.worker = None

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        main_layout = QHBoxLayout(central); main_layout.setContentsMargins(0,0,0,0); main_layout.setSpacing(0)
        sidebar = QFrame(); sidebar.setObjectName("Sidebar"); sidebar.setFixedWidth(360)
        side_layout = QVBoxLayout(sidebar); side_layout.setContentsMargins(20,35,20,35); side_layout.setSpacing(15)
        title_box = QHBoxLayout(); title_box.addStretch()
        emoji = QLabel("🌽"); emoji.setStyleSheet("font-size: 24pt; background: transparent;")
        title_box.addWidget(emoji)
        title_lbl = QLabel("Ear Rot Analyzer"); title_lbl.setObjectName("SidebarTitle")
        title_box.addWidget(title_lbl); title_box.addStretch()
        side_layout.addLayout(title_box); side_layout.addSpacing(20)
        side_layout.addWidget(QLabel("1. Data Import", objectName="SidebarHeader"))
        btn_add = QPushButton("Add Data"); btn_add.setObjectName("BtnNormal"); btn_add.clicked.connect(self.on_add_files); side_layout.addWidget(btn_add)
        btn_fld = QPushButton("Add Folder..."); btn_fld.setObjectName("BtnNormal"); btn_fld.clicked.connect(self.on_add_folder); side_layout.addWidget(btn_fld)
        side_layout.addWidget(QLabel("2. File Queue", objectName="SidebarHeader"))
        self.list_files = QListWidget(); self.list_files.setObjectName("SidebarList"); side_layout.addWidget(self.list_files)
        self.list_files.itemSelectionChanged.connect(self.on_selection_changed)

        self.btn_run = QPushButton("Start Analysis")
        self.btn_run.setObjectName("BtnPrimary")
        self.btn_run.setMinimumHeight(50)
        self.btn_run.clicked.connect(self.on_start_analysis)
        side_layout.addWidget(self.btn_run)

        btn_clr = QPushButton("Clear Queue"); btn_clr.setObjectName("BtnSecondary"); btn_clr.clicked.connect(self.on_clear_queue); side_layout.addWidget(btn_clr)
        main_layout.addWidget(sidebar)
        content = QWidget(); content.setObjectName("ContentArea"); cl = QVBoxLayout(content); cl.setContentsMargins(30, 30, 30, 5); cl.setSpacing(20)
        viz_frame = QFrame(); viz_frame.setObjectName("GroupFrame"); vl = QVBoxLayout(viz_frame); vl.setContentsMargins(20,20,20,20)
        img_row = QHBoxLayout(); img_row.setSpacing(15); self.img_labels = []
        titles = ["Original Image", "Cropped Image", "Segmentation Mask", "Overlay Preview"]
        for t in titles:
            v = QVBoxLayout(); v.addWidget(QLabel(t, alignment=Qt.AlignCenter, objectName="LabelTextBold"))
            box = QLabel("No Data", alignment=Qt.AlignCenter, objectName="ImgBox"); box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            v.addWidget(box); img_row.addLayout(v, 1); self.img_labels.append(box)
        vl.addLayout(img_row); cl.addWidget(viz_frame, 3)
        tbl_frame = QFrame(); tbl_frame.setObjectName("GroupFrame"); tl = QVBoxLayout(tbl_frame); tl.setContentsMargins(20,15,20,20)
        hl = QHBoxLayout(); hl.setContentsMargins(0, 5, 0, 5)
        title_res = QLabel("Quantitative Analysis Results"); title_res.setObjectName("GroupTitleLarge"); hl.addWidget(title_res); hl.addStretch()
        btn_exp = QPushButton("Export Data (.csv)", objectName="BtnExport"); btn_exp.clicked.connect(self.on_export); hl.addWidget(btn_exp); tl.addLayout(hl)
        self.cols = ["Sample", "Patch area (mm²)", "Packing density (%)", "Patch kernel area (mm²)", "Patch lesion area (mm²)", "Lesion area ratio (%)", "Kernel damage rate (%)"]
        self.table = QTableWidget(0, len(self.cols)); self.table.setHorizontalHeaderLabels(self.cols); self.table.setObjectName("AcademicTable")
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch); self.table.verticalHeader().setDefaultSectionSize(45); tl.addWidget(self.table); cl.addWidget(tbl_frame, 2)
        sb = QStatusBar(); sb.setObjectName("StatusBar"); self.setStatusBar(sb); self.status_label = QLabel(" System Ready."); sb.addWidget(self.status_label)
        main_layout.addWidget(content)

    def _apply_classic_style(self):
        self.setStyleSheet("""
            QWidget { font-family: "Times New Roman", "SimSun", serif; font-size: 12pt; color: #2C3E50; }
            QFrame#Sidebar { background-color: #1A2B3C; border-right: 1px solid #15222E; }
            QLabel#SidebarTitle { font-size: 24pt; font-weight: bold; color: #FFFFFF; }
            QLabel#SidebarHeader { color: #AAB7C4; font-weight: bold; font-size: 18pt; border-bottom: 1px solid #34495E; padding-bottom: 3px; }
            QLabel#LabelTextBold { font-weight: bold; font-size: 18pt; color: #34495E; }
            QLabel#GroupTitleLarge { font-size: 18pt; font-weight: bold; color: #2C3E50; border-left: 6px solid #E67E22; padding-left: 18px; }
            QHeaderView::section { font-weight: bold; background-color: #F2F4F4; border: 1px solid #D5DBDB; padding: 4px; font-size:14pt; }
            QPushButton { border-radius: 6px; padding: 8px 15px; font-weight: bold; border: 1px solid transparent; font-size: 18pt; }
            QPushButton#BtnPrimary { background-color: #E67E22; color: white; font-size: 18pt; border: 1px solid #D35400; }
            QPushButton#BtnNormal { background-color: #34495E; color: #FFFFFF; border: 1px solid #2C3E50; }
            QPushButton#BtnSecondary { background-color: #FFFFFF; color: #2C3E50; border: 1px solid #BDC3C7; }
            QPushButton#BtnExport { background-color: #2980B9; color: white; border: none; font-size: 18pt; }
            QLabel#ImgBox { background-color: #F8F9F9; border: 2px dashed #BDC3C7; font-size: 20pt; color: #95A5A6; }
            QTableWidget#AcademicTable { border: none; background-color: #FFFFFF; font-size: 14pt; color: #2C3E50; }
        """)

    def _set_status(self, text): self.status_label.setText(f" {text}")
    def on_clear_queue(self):
        self.image_paths.clear(); self.list_files.clear(); self.table.setRowCount(0); self.image_cache.clear()
    def on_add_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Select Data", "", "HSI Header (*.hdr)")
        if files:
            for f in files:
                if f not in self.image_paths: self.image_paths.append(f); self.list_files.addItem(os.path.basename(f).replace('.hdr', ''))
    def on_add_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "Select Folder")
        if folder:
            for root, _, files in os.walk(folder):
                for f in files:
                    if f.lower().endswith('.hdr'):
                        full = os.path.join(root,f);
                        if full not in self.image_paths: self.image_paths.append(full); self.list_files.addItem(f.replace('.hdr', ''))
    def on_selection_changed(self):
        items = self.list_files.selectedItems()
        if not items or items[0].text() not in self.image_cache: return
        imgs = self.image_cache[items[0].text()]
        for i, img in enumerate(imgs): self._show_img(i, img)
    def _show_img(self, idx, img):
        lbl = self.img_labels[idx]
        if img is None: lbl.clear(); return
        dw, dh = lbl.width(), lbl.height(); img_contig = np.ascontiguousarray(img)
        if img.ndim == 2: qimg = QImage(img_contig.tobytes(), img.shape[1], img.shape[0], img.shape[1], QImage.Format_Grayscale8)
        else:
            img_rgb = cv2.cvtColor(img_contig, cv2.COLOR_BGR2RGB)
            qimg = QImage(img_rgb.tobytes(), img_rgb.shape[1], img_rgb.shape[0], img_rgb.shape[1]*3, QImage.Format_RGB888)
        lbl.setPixmap(QPixmap.fromImage(qimg).scaled(dw, dh, Qt.KeepAspectRatio, Qt.SmoothTransformation))
    def on_start_analysis(self):
        if not self.image_paths: QMessageBox.warning(self, "Warning", "Queue empty."); return
        self.table.setRowCount(0); self.results = []; self.image_cache.clear()
        self.btn_run.setEnabled(False); self.btn_run.setText("Processing...")
        self.worker = AnalysisWorker(self.model, self.image_paths, self.pixel_to_mm)
        self.worker.progress_signal.connect(self._set_status)
        self.worker.result_signal.connect(self.on_worker_result)
        self.worker.finished_signal.connect(self.on_worker_finished)
        self.worker.error_signal.connect(lambda e: QMessageBox.critical(self, "Error", e))
        self.worker.start()
    def on_worker_result(self, data):
        self.image_cache[data["fname"]] = data["imgs"]
        self.results.append(data["row_data"])
        r_idx = self.table.rowCount(); self.table.insertRow(r_idx)
        for c_idx, v in enumerate(data["row_data"]):
            it = QTableWidgetItem(str(v)); it.setTextAlignment(Qt.AlignCenter); self.table.setItem(r_idx, c_idx, it)
        for i, img in enumerate(data["imgs"]): self._show_img(i, img)
    def on_worker_finished(self):
        self.btn_run.setEnabled(True); self.btn_run.setText("Start Analysis")
        self._set_status("All Complete.")
    def on_export(self):
        p, _ = QFileDialog.getSaveFileName(self, "Save", "results.csv", "CSV (*.csv)")
        if p:
            with open(p, 'w', newline='', encoding='utf-8-sig') as f:
                csv.writer(f).writerow(self.cols); csv.writer(f).writerows(self.results)

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    app = QApplication(sys.argv); win = EarRotAnalyzer(); win.show(); sys.exit(app.exec_())