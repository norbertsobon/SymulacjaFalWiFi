import numpy as np
from src.optimization import Optimizer
from PyQt6.QtWidgets import QMessageBox, QApplication
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
    QComboBox, QFrame
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPainter, QPen, QColor, QMouseEvent, QBrush

import matplotlib

matplotlib.use('QtAgg')
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from src.models import Wall, Router, Point
from src.constants import (
    WallMaterial, RSSI_MIN, RSSI_MAX,
    FREQ_2_4_GHZ, FREQ_5_GHZ, GRID_RESOLUTION
)
from src.physics import SignalEngine


class HeatmapCanvas(FigureCanvasQTAgg):
    """Matplotlib Canvas for rendering the signal heatmap."""

    def __init__(self, width=5, height=4, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = self.fig.add_subplot(111)
        self.axes.set_axis_off()
        self.fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        super().__init__(self.fig)

    def update_plot(self, rssi_matrix, extent):
        self.axes.clear()
        self.axes.set_axis_off()
        self.axes.imshow(
            rssi_matrix,
            cmap='jet',  # 'jet' or 'RdYlGn'
            vmin=RSSI_MIN,
            vmax=RSSI_MAX,
            extent=extent,
            origin='lower',
            alpha=0.9,
            interpolation='bilinear'
        )
        self.draw()


class EditorOverlay(QWidget):
    """Transparent overlay for drawing walls and interacting."""

    def __init__(self, sim_w, sim_h, parent=None):
        super().__init__(parent)
        self.sim_w = sim_w
        self.sim_h = sim_h
        self.setMouseTracking(True)

        # Data
        self.walls = []
        self.router = Router(Point(sim_w / 2, sim_h / 2))

        # State
        self.is_drawing = False
        self.is_dragging_router = False
        self.start_pt = None
        self.end_pt = None
        self.current_material = WallMaterial.CONCRETE

        self.update_callback = None

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        scale_x = self.width() / self.sim_w
        scale_y = self.height() / self.sim_h

        # Draw Walls
        for wall in self.walls:
            self._draw_wall(painter, wall.start, wall.end, wall.material, scale_x, scale_y)

        # Draw Temp Wall
        if self.is_drawing and self.start_pt and self.end_pt:
            self._draw_wall(painter, self.start_pt, self.end_pt, self.current_material, scale_x, scale_y, is_temp=True)

        # Draw Router
        rx = int(self.router.location.x * scale_x)
        ry = int(self.height() - self.router.location.y * scale_y)

        painter.setBrush(QBrush(QColor(0, 0, 255)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(rx - 8, ry - 8, 16, 16)
        painter.setPen(QColor(255, 255, 255))
        painter.drawText(rx - 5, ry + 4, "AP")

    def _draw_wall(self, painter, p1, p2, mat, sx, sy, is_temp=False):
        color = QColor(50, 50, 50)
        if mat == WallMaterial.GLASS:
            color = QColor(100, 100, 255)
        elif mat == WallMaterial.BRICK:
            color = QColor(160, 60, 60)

        pen = QPen(color, 4)
        if is_temp: pen.setStyle(Qt.PenStyle.DashLine)

        painter.setPen(pen)
        painter.drawLine(
            int(p1.x * sx), int(self.height() - p1.y * sy),
            int(p2.x * sx), int(self.height() - p2.y * sy)
        )

    def mousePressEvent(self, event: QMouseEvent):
        mx, my = self._screen_to_sim(event.position())

        # Check Router Click
        dist = np.sqrt((mx - self.router.location.x) ** 2 + (my - self.router.location.y) ** 2)
        if dist < 0.8:
            self.is_dragging_router = True
            return

        # Start Wall
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = True
            self.start_pt = Point(mx, my)
            self.end_pt = Point(mx, my)

    def mouseMoveEvent(self, event: QMouseEvent):
        mx, my = self._screen_to_sim(event.position())

        if self.is_dragging_router:
            self.router.location.x = mx
            self.router.location.y = my
            self.update()  # Just redraw overlay
        elif self.is_drawing:
            self.end_pt = Point(mx, my)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent):
        if self.is_dragging_router:
            self.is_dragging_router = False
            if self.update_callback: self.update_callback()

        elif self.is_drawing:
            self.is_drawing = False
            if self.start_pt and self.end_pt:
                # Add Wall if length > 0
                if np.hypot(self.start_pt.x - self.end_pt.x, self.start_pt.y - self.end_pt.y) > 0.1:
                    self.walls.append(Wall(self.start_pt, self.end_pt, self.current_material))
                    if self.update_callback: self.update_callback()
            self.start_pt = None
            self.update()

    def _screen_to_sim(self, pos):
        sx = self.width() / self.sim_w
        sy = self.height() / self.sim_h
        return pos.x() / sx, (self.height() - pos.y()) / sy


class MainWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("WiFi Physics Simulator")
        self.resize(1100, 700)

        # Layouts
        main_layout = QHBoxLayout(self)
        sidebar_layout = QVBoxLayout()
        viz_layout = QVBoxLayout()

        # Sidebar Controls
        self._setup_sidebar(sidebar_layout)

        # Visualization Stack
        self.viz_container = QWidget()
        stack_layout = QVBoxLayout(self.viz_container)
        stack_layout.setContentsMargins(0, 0, 0, 0)

        # Sim Params
        self.sim_w, self.sim_h = 20.0, 15.0

        # 1. Heatmap (Bottom Layer)
        self.heatmap = HeatmapCanvas()
        stack_layout.addWidget(self.heatmap)

        # 2. Overlay (Top Layer - Absolute Positioning handled in resizeEvent)
        self.overlay = EditorOverlay(self.sim_w, self.sim_h, self.viz_container)
        self.overlay.update_callback = self.run_simulation

        main_layout.addLayout(sidebar_layout, 1)
        main_layout.addWidget(self.viz_container, 4)

        # Init
        self.run_simulation()

    def _setup_sidebar(self, layout):
        layout.addWidget(QLabel("<b>Settings</b>"))

        # Freq
        self.freq_combo = QComboBox()
        self.freq_combo.addItems(["2.4 GHz", "5 GHz"])
        self.freq_combo.currentIndexChanged.connect(self.run_simulation)
        layout.addWidget(QLabel("Frequency:"))
        layout.addWidget(self.freq_combo)

        # Material
        self.mat_combo = QComboBox()
        for m in WallMaterial:
            self.mat_combo.addItem(m.name, m)
        self.mat_combo.currentIndexChanged.connect(self._set_material)
        layout.addWidget(QLabel("Draw Material:"))
        layout.addWidget(self.mat_combo)

        # Clear
        btn_clr = QPushButton("Clear Walls")
        btn_clr.clicked.connect(self._clear)
        layout.addWidget(btn_clr)

        # Divider
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(line)

        # Optimization Controls
        layout.addWidget(QLabel("<b>AI Assistant</b>"))

        self.btn_optimize = QPushButton("Suggest Best Location")
        self.btn_optimize.clicked.connect(self._optimize_router_placement)
        # Style the button to make it stand out
        self.btn_optimize.setStyleSheet("""
                    QPushButton {
                        background-color: #2ecc71;
                        color: white;
                        font-weight: bold;
                        padding: 5px;
                    }
                    QPushButton:hover { background-color: #27ae60; }
                """)
        layout.addWidget(self.btn_optimize)

        layout.addStretch()

        # Legend
        layout.addWidget(QLabel("<b>Signal Strength:</b>"))
        layout.addWidget(QLabel("Red: -30 dBm (Strong)"))
        layout.addWidget(QLabel("Blue: -90 dBm (Weak)"))

    def _set_material(self):
        self.overlay.current_material = self.mat_combo.currentData()

    def _clear(self):
        self.overlay.walls.clear()
        self.run_simulation()
        self.overlay.update()

    def resizeEvent(self, event):
        self.overlay.resize(self.viz_container.size())
        super().resizeEvent(event)

    def run_simulation(self):
        # Config
        freq = FREQ_5_GHZ if "5" in self.freq_combo.currentText() else FREQ_2_4_GHZ
        self.overlay.router.frequency = freq

        # Compute
        rssi = SignalEngine.compute_heatmap(
            self.sim_w, self.sim_h, GRID_RESOLUTION,
            self.overlay.router, self.overlay.walls
        )

        # Render
        extent = [0, self.sim_w, 0, self.sim_h]
        self.heatmap.update_plot(rssi, extent)
        self.overlay.raise_()

    def _optimize_router_placement(self):
        """Runs the optimization grid search."""
        if not self.overlay.walls:
            QMessageBox.information(self, "Info", "Draw some walls first!")
            return

        # Change cursor to wait
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        self.btn_optimize.setEnabled(False)
        self.btn_optimize.setText("Calculating...")
        QApplication.processEvents()  # Force UI update

        try:
            current_freq = self.overlay.router.frequency

            # Run Optimizer
            best_pt, coverage = Optimizer.find_optimal_location(
                self.sim_w,
                self.sim_h,
                self.overlay.walls,
                current_freq
            )

            # Apply Result
            self.overlay.router.location = best_pt
            self.run_simulation()
            self.overlay.update()  # Redraw router position overlay

            QMessageBox.information(
                self,
                "Optimization Complete",
                f"Moved Router to ({best_pt.x:.1f}, {best_pt.y:.1f}).\n"
                f"Estimated Coverage (> -75dBm): {coverage:.1f}%"
            )

        finally:
            # Restore UI state
            QApplication.restoreOverrideCursor()
            self.btn_optimize.setEnabled(True)
            self.btn_optimize.setText("Suggest Best Location")