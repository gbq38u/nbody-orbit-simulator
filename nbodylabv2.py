import os
os.environ.setdefault("QT_API", "pyqt5")
os.environ.setdefault("QT_MAC_WANTS_LAYER", "1")
os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import math
import numpy as np
from collections import deque
from dataclasses import dataclass

import matplotlib as mpl
mpl.use("Qt5Agg", force=True)
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5 import QtWidgets, QtCore
from PyQt5.QtCore import Qt

# --- физика/масштабы ---
G_SI = 6.67430e-11
AU = 1.496e11
YEAR = 365.25 * 24.0 * 3600.0
EPSILON = 1e6          # смягчение гравитации, м

# базовый шаг и лимиты для адаптивного dt
BASE_DT = 1.0e4        # сек — базовый шаг (~2.8 ч)
DT_MAX  = 2.0e4        # максимальный подшаг, сек

# ограничение на угол поворота орбиты за подшаг (рад)
MAX_DTHETA = 0.003     # ~0.17°

INTERVAL_MS = 16       # ~60 FPS
DEFAULT_TAIL_LEN = 0   # 0 = бесконечный хвост
TAIL_LEN_MAX = 300000
MAX_POINTS_DRAWN = 20000
MAX_STEPS_PER_TICK = 2000   # ограничение нагрузки в одном кадре

# абстрактные планеты
ABSTRACT_PLANET_COUNT = 6
ABSTRACT_PLANET_MASS = 5.97237e24  # масса "одинаковой" планеты (как Земля)
ABSTRACT_POLYGON_RADIUS = 1.0 * AU

@dataclass
class Body:
    name: str
    m: float

CATALOG = [
    ("Солнце", 1.98847e30),
    ("Меркурий", 3.3011e23),
    ("Венера", 4.8675e24),
    ("Земля", 5.97237e24),
    ("Луна", 7.342e22),
    ("Марс", 6.4171e23),
    ("Юпитер", 1.8982e27),
    ("Сатурн", 5.6834e26),
    ("Уран", 8.6810e25),
    ("Нептун", 1.02413e26),
]

A_SOLAR = {
    "Меркурий": 0.3871 * AU,
    "Венера":   0.7233 * AU,
    "Земля":    1.0000 * AU,
    "Марс":     1.5237 * AU,
    "Юпитер":   5.2028 * AU,
    "Сатурн":   9.5388 * AU,
    "Уран":     19.191 * AU,
    "Нептун":   30.068 * AU,
}
MOON_R = 384_400_000.0

# ------------------ ФИЗИКА ------------------
class Physics:
    def __init__(self, bodies, r0, v0, epsilon=EPSILON, G=G_SI):
        self.names = [b.name for b in bodies]
        self.m = np.array([b.m for b in bodies], dtype=float)
        self.N = len(self.m)
        self.r = np.array(r0, dtype=float).reshape(self.N, 2)
        self.v = np.array(v0, dtype=float).reshape(self.N, 2)
        self.G = float(G)
        self.eps2 = float(epsilon) ** 2

    def _acc(self, r):
        diff = r[:, None, :] - r[None, :, :]
        dist2 = np.einsum('ijk,ijk->ij', diff, diff) + self.eps2
        inv_r3 = 1.0 / (dist2 * np.sqrt(dist2))
        np.fill_diagonal(inv_r3, 0.0)
        a = (-self.G) * (diff * inv_r3[..., None]) * self.m[None, :, None]
        return a.sum(axis=1)

    def step(self, dt):
        # velocity Verlet
        a0 = self._acc(self.r)
        v_half = self.v + 0.5 * dt * a0
        r_new = self.r + dt * v_half
        a1 = self._acc(r_new)
        v_new = v_half + 0.5 * dt * a1
        self.r, self.v = r_new, v_new

    def energy(self):
        K = 0.5 * np.sum(self.m * np.sum(self.v**2, axis=1))
        U = 0.0
        for i in range(self.N):
            for j in range(i+1, self.N):
                rij = self.r[j] - self.r[i]
                d2 = (rij * rij).sum() + self.eps2
                d = math.sqrt(d2)
                U += - self.G * self.m[i] * self.m[j] / d
        return K + U, K, U

    def momentum(self):
        P = (self.m[:, None] * self.v).sum(axis=0)
        return P, float(np.linalg.norm(P))

# ------------------ ОТРИСОВКА ------------------
class MplCanvas(FigureCanvas):
    def __init__(self, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.ax = fig.add_subplot(111)
        super().__init__(fig)

class PlotWindow(QtWidgets.QWidget):
    def __init__(self, title, ylabel):
        super().__init__()
        self.setWindowTitle(title)
        self.canvas = MplCanvas(width=5, height=3, dpi=100)
        self.value_label = QtWidgets.QLabel()
        self.value_label.setAlignment(Qt.AlignLeft)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(self.canvas)
        lay.addWidget(self.value_label)
        (self.line,) = self.canvas.ax.plot([], [], lw=1.2)
        self.canvas.ax.grid(True)
        self.canvas.ax.set_xlabel('t, годы')
        self.canvas.ax.set_ylabel(ylabel)
        self.xdata, self.ydata = [], []

    def clear(self):
        self.xdata.clear()
        self.ydata.clear()
        self.line.set_data([], [])
        self.canvas.ax.relim()
        self.canvas.ax.autoscale()
        self.value_label.setText("")
        self.canvas.draw_idle()

    def append(self, t_sec, y, label_text):
        # время в годах
        t_years = t_sec / YEAR
        self.xdata.append(t_years)
        self.ydata.append(y)
        self.line.set_data(self.xdata, self.ydata)
        self.canvas.ax.relim()
        self.canvas.ax.autoscale()
        self.value_label.setText(label_text)
        self.canvas.draw_idle()

class EnergyWindow(PlotWindow):
    """
    Окно относительной энергии ΔE/E0.
    Ось Y в процентах, диапазон ±0.1 %.
    """
    def __init__(self):
        super().__init__("Энергия системы", ylabel="ΔE/E₀, %")
        self.E0 = None
        self.ymin = -0.1   # -0.1 %
        self.ymax =  0.1   # +0.1 %
        self.canvas.ax.set_ylim(self.ymin, self.ymax)

    def reset_E0(self, E0):
        self.E0 = E0
        self.xdata.clear()
        self.ydata.clear()
        self.line.set_data([], [])
        self.canvas.ax.set_ylim(self.ymin, self.ymax)
        self.value_label.setText("")
        self.canvas.draw_idle()

    def append_energy(self, t_sec, E, K, U):
        if self.E0 is None:
            self.E0 = E

        rel = (E - self.E0) / self.E0 if self.E0 != 0.0 else 0.0
        rel_percent = rel * 100.0
        t_years = t_sec / YEAR

        self.value_label.setText(
            f"K={K:.3e}  U={U:.3e}  E={E:.3e}  "
            f"ΔE/E₀={rel:.3e}  ({rel_percent:.3e} %)"
        )

        self.xdata.append(t_years)
        self.ydata.append(rel_percent)
        self.line.set_data(self.xdata, self.ydata)

        self.canvas.ax.set_xlim(min(self.xdata), max(self.xdata))
        self.canvas.ax.set_ylim(self.ymin, self.ymax)
        self.canvas.draw_idle()

class NBodyCanvas(MplCanvas):
    def __init__(self):
        super().__init__(width=7, height=7, dpi=100)
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True)
        self.points = None
        self.trails, self.labels = [], []
        self.tail_x, self.tail_y = [], []
        self.tail_len = DEFAULT_TAIL_LEN  # 0 => бесконечный хвост
        self.draw_trails = True
        self.draw_labels = True
        self.unit_scale = 1.0
        self.unit_name = 'м'
        self.colors = None
        self.marker_sizes = None

    def reset_scene(self):
        self.ax.clear()
        self.ax.set_aspect('equal', adjustable='box')
        self.ax.grid(True)
        self.points = None
        self.trails, self.labels = [], []
        self.tail_x, self.tail_y = [], []
        self.marker_sizes, self.colors = None, None
        self.figure.canvas.draw_idle()

    def init_bodies(self, names, masses, R_current):
        N = len(names)
        self.colors = [f"C{i % 10}" for i in range(N)]
        m = np.asarray(masses, dtype=float)
        mmax = float(m.max()) if N > 0 else 1.0
        scale = np.cbrt(np.clip(m / (mmax if mmax > 0 else 1.0), 1e-6, None))
        self.marker_sizes = 50.0 * scale + 10.0

        xs0 = R_current[:, 0] / self.unit_scale
        ys0 = R_current[:, 1] / self.unit_scale

        for i in range(N):
            (ln,) = self.ax.plot([], [], lw=2.0, alpha=1.0, zorder=1,
                                 color=self.colors[i],
                                 solid_capstyle='round',
                                 solid_joinstyle='round',
                                 antialiased=True)
            self.trails.append(ln)

            if self.tail_len > 0:
                dqx = deque(maxlen=int(self.tail_len))
                dqy = deque(maxlen=int(self.tail_len))
            else:
                dqx = []
                dqy = []
            dqx.append(xs0[i])
            dqy.append(ys0[i])
            self.tail_x.append(dqx)
            self.tail_y.append(dqy)
            ln.set_data([xs0[i]], [ys0[i]])

        self.points = self.ax.scatter(xs0, ys0,
                                      s=self.marker_sizes,
                                      c=self.colors,
                                      zorder=2)

        if self.draw_labels:
            for i in range(N):
                self.labels.append(
                    self.ax.text(xs0[i], ys0[i], names[i],
                                 fontsize=8, color=self.colors[i])
                )

        if N > 0:
            self.ax.legend(self.trails, names,
                           loc='upper right', fontsize=8)

        self.figure.canvas.draw_idle()

    def _downsample(self, arr_x, arr_y):
        n = len(arr_x)
        if n <= MAX_POINTS_DRAWN:
            return list(arr_x), list(arr_y)
        idx = np.linspace(0, n - 1, MAX_POINTS_DRAWN, dtype=int)
        lx, ly = list(arr_x), list(arr_y)
        return [lx[i] for i in idx], [ly[i] for i in idx]

    def bulk_extend_trails(self, R_snapshots):
        if not R_snapshots:
            return
        N = len(self.trails)
        unit = self.unit_scale
        for snap in R_snapshots:
            xs = snap[:, 0] / unit
            ys = snap[:, 1] / unit
            for i in range(N):
                self.tail_x[i].append(xs[i])
                self.tail_y[i].append(ys[i])

    def update_artists(self, R, names):
        if self.points is None:
            return
        xs = R[:, 0] / self.unit_scale
        ys = R[:, 1] / self.unit_scale
        self.points.set_offsets(np.c_[xs, ys])

        if self.draw_trails and self.trails:
            for i in range(len(self.trails)):
                dx, dy = self._downsample(self.tail_x[i], self.tail_y[i])
                self.trails[i].set_data(dx, dy)
        elif self.trails:
            for ln in self.trails:
                ln.set_data([], [])

        if self.draw_labels and self.labels:
            for i, lb in enumerate(self.labels):
                lb.set_position((xs[i], ys[i]))
                lb.set_text(names[i])

        xmin, xmax = xs.min(), xs.max()
        ymin, ymax = ys.min(), ys.max()
        span = max(xmax - xmin, ymax - ymin) or 1.0
        cx, cy = 0.5 * (xmax + xmin), 0.5 * (ymax + ymin)
        margin = 0.15 * span
        self.ax.set_xlim(cx - span / 2 - margin, cx + span / 2 + margin)
        self.ax.set_ylim(cy - span / 2 - margin, cy + span / 2 + margin)
        self.ax.set_xlabel(f"x, {self.unit_name}")
        self.ax.set_ylabel(f"y, {self.unit_name}")

# ------------------ UI ------------------
class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("N-body 2D — визуализация, энергия, импульс (PyQt5)")
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        self.canvas = NBodyCanvas()

        self.side = QtWidgets.QFrame()
        self.side.setFrameShape(QtWidgets.QFrame.StyledPanel)
        side_layout = QtWidgets.QVBoxLayout(self.side)
        side_layout.setContentsMargins(8, 8, 8, 8)
        side_layout.setSpacing(6)

        # выбор реальных тел
        self.checkboxes_real = []
        group_real = QtWidgets.QGroupBox("Реальные тела (макс. 10)")
        gl_real = QtWidgets.QVBoxLayout(group_real)
        for name, mass in CATALOG:
            cb = QtWidgets.QCheckBox(f"{name} — {mass:.3e} кг")
            gl_real.addWidget(cb)
            self.checkboxes_real.append(cb)
        side_layout.addWidget(group_real)

        # абстрактные планеты
        self.checkboxes_abs = []
        group_abs = QtWidgets.QGroupBox("Абстрактные планеты (до 6)")
        gl_abs = QtWidgets.QVBoxLayout(group_abs)
        for i in range(ABSTRACT_PLANET_COUNT):
            cb = QtWidgets.QCheckBox(f"Планета {i+1}")
            gl_abs.addWidget(cb)
            self.checkboxes_abs.append(cb)
        side_layout.addWidget(group_abs)

        # пресеты абстрактных орбит
        presets_groupbox = QtWidgets.QGroupBox("Пресеты (абстрактные орбиты)")
        presets_layout = QtWidgets.QVBoxLayout(presets_groupbox)
        self.preset_group = QtWidgets.QButtonGroup(self)
        self.preset_group.setExclusive(True)

        rb_none = QtWidgets.QRadioButton("Нет (обычный N-угольник)")
        rb_none.setChecked(True)
        self.preset_group.addButton(rb_none, 0)
        presets_layout.addWidget(rb_none)

        rb_fig3 = QtWidgets.QRadioButton("3 тела — фигура-восьмёрка")
        self.preset_group.addButton(rb_fig3, 1)
        presets_layout.addWidget(rb_fig3)

        rb_4 = QtWidgets.QRadioButton("4 тела — дыхание квадрата")
        self.preset_group.addButton(rb_4, 2)
        presets_layout.addWidget(rb_4)

        rb_5 = QtWidgets.QRadioButton("5 тел — внутреннее ядро")
        self.preset_group.addButton(rb_5, 3)
        presets_layout.addWidget(rb_5)

        rb_6 = QtWidgets.QRadioButton("6 тел — два треугольника")
        self.preset_group.addButton(rb_6, 4)
        presets_layout.addWidget(rb_6)

        rb_tri = QtWidgets.QRadioButton("3 тела — хаос Трисоляриса")
        self.preset_group.addButton(rb_tri, 5)
        presets_layout.addWidget(rb_tri)

        side_layout.addWidget(presets_groupbox)

        # метаданные пресетов: id -> (код, требуемое N)
        self.preset_meta = {
            0: ("none",      None),
            1: ("fig8_3",    3),
            2: ("breath4",   4),
            3: ("core5",     5),
            4: ("twotri6",   6),
            5: ("trisolar3", 3),
        }

        # единицы
        units_row = QtWidgets.QHBoxLayout()
        units_row.addWidget(QtWidgets.QLabel("Единицы:"))
        self.units_combo = QtWidgets.QComboBox()
        self.units_combo.addItems(["СИ (м)", "AU"])
        units_row.addWidget(self.units_combo)
        side_layout.addLayout(units_row)

        # параметры отображения
        tail_row = QtWidgets.QHBoxLayout()
        self.cb_trails = QtWidgets.QCheckBox("Траектории")
        self.cb_trails.setChecked(True)
        tail_row.addWidget(self.cb_trails)
        tail_row.addWidget(QtWidgets.QLabel("Длина хвоста (0 = бесконечный)"))
        self.tail_spin = QtWidgets.QSpinBox()
        self.tail_spin.setRange(0, TAIL_LEN_MAX)
        self.tail_spin.setValue(DEFAULT_TAIL_LEN)   # 0 по умолчанию
        tail_row.addWidget(self.tail_spin)
        side_layout.addLayout(tail_row)

        lbl_row = QtWidgets.QHBoxLayout()
        self.cb_labels = QtWidgets.QCheckBox("Подписи тел")
        self.cb_labels.setChecked(True)
        lbl_row.addWidget(self.cb_labels)
        side_layout.addLayout(lbl_row)

        speed_row = QtWidgets.QHBoxLayout()
        speed_row.addWidget(QtWidgets.QLabel("Скорость симуляции (×)"))
        self.speed_spin = QtWidgets.QDoubleSpinBox()
        self.speed_spin.setDecimals(1)
        self.speed_spin.setRange(0.1, 2000.0)
        self.speed_spin.setValue(2000.0)           # начальная скорость 2000×
        self.speed_spin.setSingleStep(10.0)
        speed_row.addWidget(self.speed_spin)
        side_layout.addLayout(speed_row)

        # кнопки
        self.btn_start = QtWidgets.QPushButton("Старт")
        self.btn_pause = QtWidgets.QPushButton("Пауза")
        self.btn_reset = QtWidgets.QPushButton("Сброс")
        self.btn_pause.setEnabled(False)
        self.btn_reset.setEnabled(False)
        side_layout.addWidget(self.btn_start)
        side_layout.addWidget(self.btn_pause)
        side_layout.addWidget(self.btn_reset)
        side_layout.addStretch(1)

        lay = QtWidgets.QHBoxLayout(central)
        lay.addWidget(self.side)
        lay.addWidget(self.canvas, 1)

        # события
        self.btn_start.clicked.connect(self.on_start)
        self.btn_pause.clicked.connect(self.on_pause)
        self.btn_reset.clicked.connect(self.on_reset)

        self.timer = QtCore.QTimer(self)
        self.timer.setTimerType(QtCore.Qt.PreciseTimer)
        self.timer.timeout.connect(self.on_tick)

        self.phys = None
        self.time = 0.0

        self.win_energy = EnergyWindow()
        self.win_momentum = PlotWindow("Импульс системы", ylabel="|P|, kg·m/s")

    # ---- выбор тел ----
    def selected_real_bodies(self):
        bodies = []
        for cb, (name, mass) in zip(self.checkboxes_real, CATALOG):
            if cb.isChecked():
                bodies.append(Body(name, mass))
        return bodies

    def selected_abstract_bodies(self):
        bodies = []
        for i, cb in enumerate(self.checkboxes_abs):
            if cb.isChecked():
                name = f"P{i+1}"
                bodies.append(Body(name, ABSTRACT_PLANET_MASS))
        return bodies

    def current_abstract_preset(self):
        bid = self.preset_group.checkedId()
        code, n = self.preset_meta.get(bid, ("none", None))
        if code == "none":
            return None, None
        return code, n

    # ---- начальные условия (реальные тела) ----
    def _solar_initial_conditions(self, bodies):
        names = [b.name for b in bodies]
        masses = np.array([b.m for b in bodies])
        N = len(bodies)
        R = np.zeros((N, 2), float)
        V = np.zeros((N, 2), float)

        idx_sun = names.index("Солнце") if "Солнце" in names else None
        idx_earth = names.index("Земля") if "Земля" in names else None
        idx_moon = names.index("Луна") if "Луна" in names else None

        phases = {}
        k = 0
        cnt = len([nm for nm in names if nm not in ("Солнце", "Луна")])
        for nm in names:
            if nm in ("Солнце", "Луна"):
                continue
            phases[nm] = 2 * np.pi * (k / max(1, cnt))
            k += 1

        if idx_sun is not None:
            R[idx_sun] = 0.0
            V[idx_sun] = 0.0

        if idx_sun is not None:
            Ms = masses[idx_sun]
            for i, nm in enumerate(names):
                if i == idx_sun or nm == "Луна":
                    continue
                if nm in A_SOLAR:
                    r = A_SOLAR[nm]
                    th = phases[nm]
                    pos = np.array([r * math.cos(th), r * math.sin(th)])
                    vmag = math.sqrt(G_SI * (Ms + masses[i]) / r)
                    vel = vmag * np.array([-math.sin(th), math.cos(th)])
                    R[i] = pos
                    V[i] = vel

        if idx_earth is not None and idx_moon is not None:
            th = (phases.get("Земля", 0.0) + np.pi / 2.0) % (2 * np.pi)
            Re = R[idx_earth].copy()
            Ve = V[idx_earth].copy()
            r = MOON_R
            pos_rel = np.array([r * math.cos(th), r * math.sin(th)])
            vmag = math.sqrt(G_SI * (masses[idx_earth] + masses[idx_moon]) / r)
            vel_rel = vmag * np.array([-math.sin(th), math.cos(th)])
            R[idx_moon] = Re + pos_rel
            V[idx_moon] = Ve + vel_rel

        P = (masses[:, None] * V).sum(axis=0)
        V -= P / masses.sum()
        return R, V

    def _ring_initial_conditions(self, bodies):
        N = len(bodies)
        m = np.array([b.m for b in bodies])
        idx_max = int(np.argmax(m))
        R = np.zeros((N, 2), float)
        V = np.zeros((N, 2), float)
        radii = np.linspace(0.3 * AU, 3.0 * AU, max(N - 1, 1))
        angles = np.linspace(0, 2 * np.pi, max(N - 1, 1), endpoint=False)
        i_ring = 0
        for i in range(N):
            if i == idx_max:
                R[i] = 0.0
                V[i] = 0.0
            else:
                r = radii[i_ring]
                th = angles[i_ring]
                pos = np.array([r * math.cos(th), r * math.sin(th)])
                R[i] = pos
                v_circ = math.sqrt(G_SI * m[idx_max] / r)
                V[i] = v_circ * np.array([-math.sin(th), math.cos(th)])
                i_ring += 1
        P = (m[:, None] * V).sum(axis=0)
        V -= P / m.sum()
        return R, V

    # ---- базовый многоугольник для абстрактных тел ----
    def _polygon_initial_conditions(self, bodies):
        N = len(bodies)
        R = np.zeros((N, 2), float)
        V = np.zeros((N, 2), float)
        if N == 0:
            return R, V
        m = np.array([b.m for b in bodies])

        R0 = ABSTRACT_POLYGON_RADIUS
        thetas = np.linspace(0.0, 2.0 * np.pi, N, endpoint=False)

        for i, th in enumerate(thetas):
            R[i] = np.array([R0 * math.cos(th), R0 * math.sin(th)])

        # Примерно круговая скорость вокруг центра масс
        Mtot = m.sum()
        v_base = math.sqrt(G_SI * Mtot / (R0 * max(N, 1)))
        for i, th in enumerate(thetas):
            t_hat = np.array([-math.sin(th), math.cos(th)])
            V[i] = v_base * t_hat

        # центр масс в 0 и импульс = 0
        R_cm = (m[:, None] * R).sum(axis=0) / Mtot
        R -= R_cm
        P = (m[:, None] * V).sum(axis=0)
        V -= P / Mtot
        return R, V

    # ---- служебка для масштабирования хореографий ----
    def _scale_choreography(self, pos_dimless, vel_dimless, mass_single):
        N = pos_dimless.shape[0]
        R0 = ABSTRACT_POLYGON_RADIUS
        scale_r = R0
        scale_v = math.sqrt(G_SI * mass_single / R0)

        R = pos_dimless * scale_r
        V = vel_dimless * scale_v

        masses = np.full(N, mass_single, dtype=float)
        R_cm = (masses[:, None] * R).sum(axis=0) / masses.sum()
        R -= R_cm
        P = (masses[:, None] * V).sum(axis=0)
        V -= P / masses.sum()
        return R, V

    # ---- пресет 1: 3 тела, фигура-восьмёрка ----
    def _preset_fig8_3(self, bodies):
        # классические безразмерные условия для фигуры-восьмёрки (G=1, m=1)
        pos = np.array([
            [-0.97000436,  0.24308753],
            [ 0.97000436, -0.24308753],
            [ 0.0,         0.0]
        ], dtype=float)
        v3 = np.array([0.93240737, 0.86473146], dtype=float)
        v1 = -0.5 * v3
        v2 = -0.5 * v3
        vel = np.vstack([v1, v2, v3])
        return self._scale_choreography(pos, vel, bodies[0].m)

    # ---- пресет 2: 4 тела, "дышащий квадрат" ----
    def _preset_breath4(self, bodies):
        R, V = self._polygon_initial_conditions(bodies)
        m = np.array([b.m for b in bodies])
        for i in range(len(bodies)):
            r = R[i]
            v = V[i]
            rn = np.linalg.norm(r)
            vn = np.linalg.norm(v)
            if rn > 0 and vn > 0:
                r_hat = r / rn
                V[i] = v + 0.25 * vn * ((-1)**i) * r_hat
        # центр масс и импульс
        Mtot = m.sum()
        R_cm = (m[:, None] * R).sum(axis=0) / Mtot
        R -= R_cm
        P = (m[:, None] * V).sum(axis=0)
        V -= P / Mtot
        return R, V

    # ---- пресет 3: 5 тел, "внутреннее ядро" ----
    def _preset_core5(self, bodies):
        R, V = self._polygon_initial_conditions(bodies)
        m = np.array([b.m for b in bodies])
        if len(bodies) >= 1:
            R[0] *= 0.4
            V[0] *= 0.4
        if len(bodies) > 1:
            R[1:] *= 1.2
        # центр масс и импульс
        Mtot = m.sum()
        R_cm = (m[:, None] * R).sum(axis=0) / Mtot
        R -= R_cm
        P = (m[:, None] * V).sum(axis=0)
        V -= P / Mtot
        return R, V

    # ---- пресет 4: 6 тел, "два треугольника" ----
    def _preset_twotri6(self, bodies):
        R, V = self._polygon_initial_conditions(bodies)
        m = np.array([b.m for b in bodies])
        N = len(bodies)
        for i in range(N):
            r = R[i]
            rn = np.linalg.norm(r)
            if rn == 0:
                continue
            if i % 2 == 0:
                # внутренний "треугольник"
                R[i] *= 0.7
                V[i] *= 0.7
            else:
                # внешний "треугольник"
                R[i] *= 1.3
                V[i] *= 1.1
            rn2 = np.linalg.norm(R[i])
            if rn2 > 0:
                r_hat = R[i] / rn2
                vn = np.linalg.norm(V[i])
                V[i] += 0.15 * vn * ((-1)**i) * r_hat

        Mtot = m.sum()
        R_cm = (m[:, None] * R).sum(axis=0) / Mtot
        R -= R_cm
        P = (m[:, None] * V).sum(axis=0)
        V -= P / Mtot
        return R, V

    # ---- пресет 5: 3 тела, "хаос Трисоляриса" ----
    def _preset_trisolar3(self, bodies):
        """
        Три одинаковые "звезды":
        - две образуют плотную двойную систему,
        - третья издалека падает на них с небольшим боковым импульсом.
        Получается хаотичный тройной танец в духе "Задачи трёх тел".
        """
        assert len(bodies) == 3
        m = np.array([b.m for b in bodies], dtype=float)
        Mtot = m.sum()

        R = np.zeros((3, 2), float)
        V = np.zeros((3, 2), float)

        # Пара звёзд на оси X
        a = 0.6 * AU  # половина расстояния между двумя звёздами
        R[0] = np.array([-a, 0.0])
        R[1] = np.array([ a, 0.0])

        # Третья звезда выше по оси Y
        R[2] = np.array([0.0, 3.0 * AU])

        # Скорость для двойной системы (две равные массы на расстоянии 2a)
        # v^2 ≈ G m / (4 a)
        v_bin = math.sqrt(G_SI * m[0] / (4.0 * a))
        V[0] = np.array([0.0,  v_bin])
        V[1] = np.array([0.0, -v_bin])

        # Третья звезда: почти "падает" внутрь, но с небольшим боковым импульсом
        V[2] = np.array([0.3 * v_bin, 0.0])

        # Переводим в систему центра масс и обнуляем общий импульс
        R_cm = (m[:, None] * R).sum(axis=0) / Mtot
        R -= R_cm
        P = (m[:, None] * V).sum(axis=0)
        V -= P / Mtot

        return R, V

    def make_initial_conditions(self, bodies, abstract_mode: bool):
        if abstract_mode:
            preset_id, _ = self.current_abstract_preset()
            if preset_id == "fig8_3":
                return self._preset_fig8_3(bodies)
            elif preset_id == "breath4":
                return self._preset_breath4(bodies)
            elif preset_id == "core5":
                return self._preset_core5(bodies)
            elif preset_id == "twotri6":
                return self._preset_twotri6(bodies)
            elif preset_id == "trisolar3":
                return self._preset_trisolar3(bodies)
            # нет пресета — обычный многоугольник
            return self._polygon_initial_conditions(bodies)

        # обычный режим: реальные тела
        names = [b.name for b in bodies]
        if "Солнце" in names:
            return self._solar_initial_conditions(bodies)
        return self._ring_initial_conditions(bodies)

    # ---- адаптивный подшаг ----
    def _adaptive_substep_dt(self):
        """
        Оценка dt по максимальной относительной угловой скорости между ЛЮБЫМИ двумя телами.
        dt может становиться сколь угодно маленьким (но не больше DT_MAX).
        """
        if self.phys is None:
            return BASE_DT

        r = self.phys.r
        v = self.phys.v
        N = r.shape[0]
        if N < 2:
            return BASE_DT

        dr = r[:, None, :] - r[None, :, :]
        dv = v[:, None, :] - v[None, :, :]

        dist2 = np.einsum("ijk,ijk->ij", dr, dr) + self.phys.eps2
        dist = np.sqrt(dist2)
        vrel2 = np.einsum("ijk,ijk->ij", dv, dv)
        vrel = np.sqrt(vrel2)

        np.fill_diagonal(dist, np.inf)
        np.fill_diagonal(vrel, 0.0)

        omega = np.where(dist > 0.0, vrel / dist, 0.0)
        omega_max = float(np.max(omega))

        if omega_max <= 0.0:
            dt = BASE_DT
        else:
            dt_angle = MAX_DTHETA / omega_max
            dt = dt_angle

        if dt > DT_MAX:
            dt = DT_MAX
        if dt <= 0.0:
            dt = BASE_DT
        return float(dt)

    # ---- управление ----
    def on_start(self):
        real_bodies = self.selected_real_bodies()
        abs_bodies = self.selected_abstract_bodies()

        if len(real_bodies) > 0 and len(abs_bodies) > 0:
            QtWidgets.QMessageBox.information(
                self, "Выбор тел",
                "Нельзя одновременно выбирать реальные и абстрактные планеты.\n"
                "Оставьте что-то одно."
            )
            return

        if len(real_bodies) + len(abs_bodies) < 2:
            QtWidgets.QMessageBox.information(
                self, "Выбор тел", "Выберите как минимум 2 тела."
            )
            return

        abstract_mode = len(abs_bodies) > 0
        bodies = abs_bodies if abstract_mode else real_bodies

        if abstract_mode:
            preset_id, required_n = self.current_abstract_preset()
            if preset_id is not None and required_n is not None:
                if len(bodies) != required_n:
                    name = self.preset_group.checkedButton().text()
                    QtWidgets.QMessageBox.information(
                        self, "Пресет",
                        f"Пресет «{name}» требует {required_n} абстрактных планет.\n"
                        f"Сейчас выбрано: {len(bodies)}."
                    )
                    return

        R0, V0 = self.make_initial_conditions(bodies, abstract_mode)
        self.phys = Physics(bodies, R0, V0, epsilon=EPSILON)

        self.canvas.reset_scene()
        self.canvas.tail_len = self.tail_spin.value()  # 0 => бесконечный
        self.canvas.draw_trails = self.cb_trails.isChecked()
        self.canvas.draw_labels = self.cb_labels.isChecked()
        if self.units_combo.currentText() == 'AU':
            self.canvas.unit_scale = AU
            self.canvas.unit_name = 'AU'
        else:
            self.canvas.unit_scale = 1.0
            self.canvas.unit_name = 'м'
        self.canvas.init_bodies([b.name for b in bodies],
                                [b.m for b in bodies], self.phys.r)

        self.time = 0.0

        E0, K0, U0 = self.phys.energy()
        self.win_energy.reset_E0(E0)
        self.win_energy.show()

        self.win_momentum.clear()
        self.win_momentum.show()

        self.btn_pause.setEnabled(True)
        self.btn_reset.setEnabled(True)
        self.btn_pause.setText("Пауза")
        self.timer.start(INTERVAL_MS)

    def on_pause(self):
        if self.timer.isActive():
            self.timer.stop()
            self.btn_pause.setText("Продолжить")
        else:
            self.timer.start(INTERVAL_MS)
            self.btn_pause.setText("Пауза")

    def on_reset(self):
        self.timer.stop()
        self.btn_pause.setText("Пауза")
        self.btn_pause.setEnabled(False)
        self.btn_reset.setEnabled(False)
        self.canvas.reset_scene()
        self.phys = None
        self.time = 0.0
        for cb in self.checkboxes_real:
            cb.setChecked(False)
        for cb in self.checkboxes_abs:
            cb.setChecked(False)
        # сбрасываем пресет
        self.preset_group.button(0).setChecked(True)
        self.win_energy.clear()
        self.win_energy.hide()
        self.win_momentum.clear()
        self.win_momentum.hide()

    # ---- интегратор/отрисовка ----
    def on_tick(self):
        if self.phys is None:
            return

        target_dt = BASE_DT * self.speed_spin.value()
        t_left = float(target_dt)

        R_snapshots = []
        steps_done = 0

        while t_left > 0.0 and steps_done < MAX_STEPS_PER_TICK:
            dt_sub = min(self._adaptive_substep_dt(), t_left)
            self.phys.step(dt_sub)
            self.time += dt_sub
            t_left -= dt_sub
            steps_done += 1
            R_snapshots.append(self.phys.r.copy())

        self.canvas.bulk_extend_trails(R_snapshots)
        self.canvas.update_artists(self.phys.r, self.phys.names)
        self.canvas.figure.canvas.draw()

        E, K, U = self.phys.energy()
        P_vec, P_norm = self.phys.momentum()

        self.win_energy.append_energy(self.time, E, K, U)
        self.win_momentum.append(
            self.time,
            P_norm,
            f"Px={P_vec[0]:.3e}  Py={P_vec[1]:.3e}  |P|={P_norm:.3e}"
        )

if __name__ == "__main__":
    QtWidgets.QApplication.setAttribute(Qt.AA_UseSoftwareOpenGL, True)
    app = QtWidgets.QApplication(sys.argv)
    w = MainWindow()
    w.resize(1280, 760)
    w.show()
    sys.exit(app.exec_())
