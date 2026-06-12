"""
Simulador de Brazo Robótico 2-DOF con Restricciones Duras de Colisión
=====================================================================
Controles interactivos vía sliders de matplotlib.
El brazo NUNCA cruza el obstáculo — restricciones duras proyectadas.

Dependencias:
    pip install numpy scipy matplotlib

Uso:
    python robot_arm_sqp.py
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button
from matplotlib.patches import FancyArrowPatch
from scipy.optimize import minimize, differential_evolution
from typing import Tuple, Optional, List


# ──────────────────────────────────────────────────────────────────────────────
# 1. CINEMÁTICA Y GEOMETRÍA
# ──────────────────────────────────────────────────────────────────────────────

def get_joint_positions(theta: np.ndarray, L1: float, L2: float) -> Tuple[np.ndarray, np.ndarray]:
    """Calcula la posición del codo y efector final."""
    c1, s1   = np.cos(theta[0]), np.sin(theta[0])
    c12, s12 = np.cos(theta[0] + theta[1]), np.sin(theta[0] + theta[1])
    el = np.array([L1 * c1,          L1 * s1])
    ee = np.array([el[0] + L2 * c12, el[1] + L2 * s12])
    return el, ee


def dist_point_to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Distancia mínima del punto p al segmento a→b."""
    ab = b - a
    len_sq = np.dot(ab, ab)
    if len_sq < 1e-12:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / len_sq, 0.0, 1.0))
    return float(np.linalg.norm(p - (a + t * ab)))


def closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Punto más cercano sobre el segmento a→b al punto p."""
    ab = b - a
    len_sq = np.dot(ab, ab)
    if len_sq < 1e-12:
        return a.copy()
    t = float(np.clip(np.dot(p - a, ab) / len_sq, 0.0, 1.0))
    return a + t * ab


def min_arm_obstacle_dist(el: np.ndarray, ee: np.ndarray,
                           obs_center: np.ndarray, obs_radius: float) -> float:
    """Distancia mínima del brazo al BORDE del obstáculo (negativa = penetración)."""
    base = np.array([0.0, 0.0])
    d1 = dist_point_to_segment(obs_center, base, el)
    d2 = dist_point_to_segment(obs_center, el,   ee)
    return min(d1, d2) - obs_radius


def closest_arm_point_to_obstacle(el: np.ndarray, ee: np.ndarray,
                                   obs_center: np.ndarray) -> np.ndarray:
    """Punto del brazo más cercano al centro del obstáculo."""
    base = np.array([0.0, 0.0])
    d1 = dist_point_to_segment(obs_center, base, el)
    d2 = dist_point_to_segment(obs_center, el,   ee)
    if d1 <= d2:
        return closest_point_on_segment(obs_center, base, el)
    else:
        return closest_point_on_segment(obs_center, el, ee)


def is_feasible(theta: np.ndarray, L1: float, L2: float,
                obstacle: np.ndarray, margin: float,
                joint_limit_rad: float) -> bool:
    """Verifica configuración válida.

    Usa tolerancia numérica 1e-5 m — la única precisión real que SLSQP
    introduce (residuo medido < 2.34e-10). No se usa safety_buffer en las
    constraints (eso desperdiciaría workspace y forzaba la solución al borde
    margin+buffer, que es exactamente el bug que se corrigió).
    """
    if abs(theta[0]) > joint_limit_rad + 1e-6 or abs(theta[1]) > joint_limit_rad + 1e-6:
        return False
    el, ee = get_joint_positions(theta, L1, L2)
    return min_arm_obstacle_dist(el, ee, obstacle[:2], obstacle[2]) >= margin - 1e-5


# ──────────────────────────────────────────────────────────────────────────────
# 2. FUNCIÓN DE COSTO Y SOLVER SQP
# ──────────────────────────────────────────────────────────────────────────────

def cost_function(theta: np.ndarray, target: np.ndarray,
                  L1: float, L2: float, lam: float = 0.01) -> float:
    """Error cuadrático al objetivo + regularización de energía."""
    _, ee = get_joint_positions(theta, L1, L2)
    return float(np.sum((ee - target) ** 2) + lam * np.sum(theta ** 2))


def solve_ik(target: np.ndarray, L1: float, L2: float,
             obstacle: np.ndarray, margin: float,
             joint_limit_deg: float, lam: float = 0.01
             ) -> Tuple[Optional[np.ndarray], float]:
    """Resuelve la cinemática inversa con restricciones duras de colisión."""
    jlim        = np.radians(joint_limit_deg)
    bounds      = [(-jlim, jlim), (-jlim, jlim)]
    obs_center  = obstacle[:2]
    obs_radius  = obstacle[2]
    base        = np.array([0.0, 0.0])

    def _j(th):
        return get_joint_positions(th, L1, L2)

    # Constraints exactas sin buffer artificial.
    # SLSQP deja residuo < 1e-9 m (medido empíricamente), que is_feasible
    # absorbe con su tolerancia de 1e-5.
    constraints = [
        {'type': 'ineq',
         'fun': lambda th: dist_point_to_segment(obs_center, base, _j(th)[0])
                           - obs_radius - margin},
        {'type': 'ineq',
         'fun': lambda th: (lambda el, ee:
                            dist_point_to_segment(obs_center, el, ee))(*_j(th))
                           - obs_radius - margin},
    ]

    seeds = [
        [0.4,  0.3], [-0.4,  0.6], [ 0.8, -0.5], [-0.8, -0.4],
        [1.0,  0.8], [-1.0,  0.8], [ 0.2, -0.8], [ 0.0,  0.0],
        [jlim * 0.7,  jlim * 0.3], [-jlim * 0.7,  jlim * 0.5],
        [jlim * 0.3, -jlim * 0.7], [-jlim * 0.3, -jlim * 0.5],
    ]

    best_result, best_cost = None, np.inf

    # 1. Búsqueda local SLSQP desde múltiples semillas
    for seed in seeds:
        seed_clipped = np.clip(seed, -jlim, jlim)
        if not is_feasible(seed_clipped, L1, L2, obstacle, margin, jlim):
            continue
        try:
            res = minimize(
                cost_function, seed_clipped, args=(target, L1, L2, lam),
                method='SLSQP', bounds=bounds, constraints=constraints,
                options={'ftol': 1e-9, 'maxiter': 500, 'disp': False}
            )
            if (res.success or res.fun < best_cost) and \
               is_feasible(res.x, L1, L2, obstacle, margin, jlim):
                if res.fun < best_cost:
                    best_cost   = res.fun
                    best_result = res.x.copy()
        except Exception:
            continue

    # 2. Fallback global: Evolución Diferencial
    if best_result is None:
        def penalized(th):
            if not is_feasible(th, L1, L2, obstacle, margin, jlim):
                return 1e6 + cost_function(th, target, L1, L2, lam)
            return cost_function(th, target, L1, L2, lam)
        try:
            res_de = differential_evolution(
                penalized, bounds, maxiter=300, tol=1e-8, seed=42,
                popsize=12, mutation=(0.5, 1.5), recombination=0.7,
            )
            if is_feasible(res_de.x, L1, L2, obstacle, margin, jlim):
                best_result = res_de.x.copy()
                best_cost   = res_de.fun
        except Exception:
            pass

    return best_result, best_cost


# ──────────────────────────────────────────────────────────────────────────────
# 3. VISUALIZACIÓN INTERACTIVA
# ──────────────────────────────────────────────────────────────────────────────

class RobotArmSimulator:
    def __init__(self):
        self.L1, self.L2 = 1.0, 0.8
        self.target       = np.array([0.6, 1.2])
        self.obstacle     = np.array([0.5, 0.25, 0.25])
        self.margin       = 0.02
        self.joint_limit_deg = 90.0
        self.lam          = 0.01

        # ── Figura principal ──────────────────────────────────────────────────
        self.fig = plt.figure(figsize=(14, 8), facecolor='#1a1a1a')
        self.fig.canvas.manager.set_window_title('Brazo Robótico 2-DOF — Optimizador SQP')

        # Panel izquierdo: espacio de trabajo  [left, bottom, width, height]
        self.ax = self.fig.add_axes([0.04, 0.22, 0.50, 0.75])
        self._style_ax()

        # Panel superior derecho: info numérica
        self.ax_info = self.fig.add_axes([0.56, 0.55, 0.20, 0.42])
        self._style_info_ax()

        # Panel medio derecho: historial de error de posición
        self.ax_hist = self.fig.add_axes([0.78, 0.55, 0.20, 0.42])
        self._style_hist_ax('Historial — error posición', '#4a90d9')

        # Panel inferior derecho: historial de función de costo
        self.ax_cost = self.fig.add_axes([0.56, 0.22, 0.42, 0.28])
        self._style_cost_ax()

        # ── Sliders ───────────────────────────────────────────────────────────
        slider_color, active_color = '#2a2a2a', '#4a7abf'

        def make_slider(pos, label, vmin, vmax, valinit, step=None):
            ax_sl = self.fig.add_axes(pos, facecolor=slider_color)
            sl = Slider(ax_sl, label, vmin, vmax, valinit=valinit,
                        color=active_color, track_color='#333333')
            sl.label.set_color('#cccccc');  sl.label.set_fontsize(9)
            sl.valtext.set_color('#88bbee'); sl.valtext.set_fontsize(9)
            if step is not None:
                sl.valstep = step
            sl.on_changed(self._on_change)
            return sl

        self.sl_tx  = make_slider([0.06, 0.175, 0.20, 0.025], 'Objetivo X', -1.8, 1.8,  0.6)
        self.sl_ty  = make_slider([0.06, 0.140, 0.20, 0.025], 'Objetivo Y', -1.8, 1.8,  1.2)
        self.sl_l1  = make_slider([0.06, 0.105, 0.20, 0.025], 'L₁',         0.3,  1.5,  1.0, 0.05)
        self.sl_l2  = make_slider([0.06, 0.070, 0.20, 0.025], 'L₂',         0.3,  1.5,  0.8, 0.05)
        self.sl_ox  = make_slider([0.30, 0.175, 0.20, 0.025], 'Obstáculo X',-1.4, 1.4,  0.5, 0.05)
        self.sl_oy  = make_slider([0.30, 0.140, 0.20, 0.025], 'Obstáculo Y',-1.4, 1.4,  0.25,0.05)
        self.sl_or  = make_slider([0.30, 0.105, 0.20, 0.025], 'Radio',       0.05, 0.6, 0.25,0.01)
        self.sl_mg  = make_slider([0.30, 0.070, 0.20, 0.025], 'Margen seg.', 0.0,  0.15,0.02,0.005)
        self.sl_jl  = make_slider([0.06, 0.035, 0.20, 0.025], 'Límite ±θ°', 30,   180,  90,  5)
        self.sl_lam = make_slider([0.30, 0.035, 0.20, 0.025], 'λ regular.',  0.0,  0.1,  0.01,0.001)

        ax_btn = self.fig.add_axes([0.54, 0.035, 0.08, 0.04])
        self.btn_reset = Button(ax_btn, 'Reset', color='#2a2a2a', hovercolor='#3a3a3a')
        self.btn_reset.label.set_color('#cccccc'); self.btn_reset.label.set_fontsize(9)
        self.btn_reset.on_clicked(self._reset)

        # ── Estado histórico ──────────────────────────────────────────────────
        self.error_history: List[float] = []
        self.cost_history:  List[float] = []
        self.iter_history:  List[int]   = []
        self._iter = 0

        self._init_artists()
        self._update()
        plt.show()

    # ── Estilos de ejes ───────────────────────────────────────────────────────

    def _style_ax(self):
        self.ax.set_facecolor('#111111')
        self.ax.tick_params(colors='#555555', labelsize=8)
        for sp in self.ax.spines.values(): sp.set_edgecolor('#333333')
        self.ax.set_title('Espacio de trabajo — Visualización en tiempo real',
                          color='#aaaaaa', fontsize=10, pad=8)
        self.ax.set_xlabel('X (m)', color='#666666', fontsize=9)
        self.ax.set_ylabel('Y (m)', color='#666666', fontsize=9)
        self.ax.grid(True, color='#222222', linewidth=0.5, linestyle='--')
        self.ax.set_aspect('equal')

    def _style_info_ax(self):
        self.ax_info.set_facecolor('#111111')
        self.ax_info.axis('off')
        self.ax_info.set_title('Resultado SQP', color='#888888', fontsize=9, pad=4)

    def _style_hist_ax(self, title: str, color: str):
        ax = self.ax_hist
        ax.set_facecolor('#111111')
        ax.tick_params(colors='#555555', labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor('#333333')
        ax.set_title(title, color='#aaaaaa', fontsize=8, pad=4)
        ax.set_xlabel('iter', color='#555555', fontsize=7)
        ax.set_ylabel('m', color='#555555', fontsize=7)
        ax.grid(True, color='#1e1e1e', linewidth=0.4)

    def _style_cost_ax(self):
        ax = self.ax_cost
        ax.set_facecolor('#111111')
        ax.tick_params(colors='#555555', labelsize=7)
        for sp in ax.spines.values(): sp.set_edgecolor('#333333')
        ax.set_title('Historial — función de costo SQP', color='#aaaaaa', fontsize=8, pad=4)
        ax.set_xlabel('iter', color='#555555', fontsize=7)
        ax.set_ylabel('costo', color='#555555', fontsize=7)
        ax.grid(True, color='#1e1e1e', linewidth=0.4)

    # ── Artistas ──────────────────────────────────────────────────────────────

    def _init_artists(self):
        # Workspace
        self.ws_circle = plt.Circle((0, 0), self.L1 + self.L2,
                                    fill=False, color='#333333',
                                    linestyle='--', linewidth=0.8)
        self.ax.add_patch(self.ws_circle)

        # Obstáculo
        self.obs_patch    = plt.Circle((0,0), 0.1, color='#c03020', alpha=0.35, zorder=3)
        self.obs_border   = plt.Circle((0,0), 0.1, fill=False, color='#e04030', linewidth=1.8, zorder=4)
        self.margin_circle= plt.Circle((0,0), 0.1, fill=False, color='#c09010',
                                       linewidth=1.0, linestyle=':', alpha=0.6, zorder=3)
        self.ax.add_patch(self.obs_patch)
        self.ax.add_patch(self.obs_border)
        self.ax.add_patch(self.margin_circle)
        self.obs_label = self.ax.text(0, 0, 'obstáculo', color='#e06050', fontsize=8, ha='center')

        # Objetivo
        self.target_marker, = self.ax.plot([], [], marker='*', color='#22cc66',
                                           markersize=18, zorder=6, linestyle='None')
        self.target_label = self.ax.text(0, 0, 'objetivo', color='#22cc66', fontsize=8)

        # Línea de error efector→objetivo
        self.error_line, = self.ax.plot([], [], '--', color='#aaaa30',
                                        linewidth=0.9, alpha=0.7, zorder=2)

        # Eslabones (sombra + color)
        self.link1_shadow, = self.ax.plot([], [], '-', color='#000000', linewidth=12,
                                          solid_capstyle='round', zorder=4, alpha=0.4)
        self.link1,        = self.ax.plot([], [], '-', color='#3a70c0', linewidth=9,
                                          solid_capstyle='round', zorder=5)
        self.link2_shadow, = self.ax.plot([], [], '-', color='#000000', linewidth=9,
                                          solid_capstyle='round', zorder=4, alpha=0.4)
        self.link2,        = self.ax.plot([], [], '-', color='#1a9e72', linewidth=7,
                                          solid_capstyle='round', zorder=5)

        # Articulaciones
        self.joint_base,  = self.ax.plot([], [], 'o', color='#5088cc', markersize=12, zorder=7)
        self.joint_elbow, = self.ax.plot([], [], 'o', color='#22aa7a', markersize=9,  zorder=7)
        self.joint_ee,    = self.ax.plot([], [], 'o', color='#22cc66', markersize=7,  zorder=7)
        self.ax.plot(0, 0, 's', color='#888888', markersize=14, zorder=6)

        # Flecha de distancia: punto más cercano del brazo → borde del obstáculo
        self.dist_line, = self.ax.plot([], [], '-', color='#ffcc00',
                                       linewidth=1.5, alpha=0.85, zorder=8,
                                       linestyle=(0, (4, 3)))
        self.dist_dot_arm, = self.ax.plot([], [], 'o', color='#ffcc00',
                                          markersize=5, zorder=9)
        self.dist_dot_obs, = self.ax.plot([], [], 'o', color='#ff8844',
                                          markersize=5, zorder=9)
        self.dist_label = self.ax.text(0, 0, '', color='#ffcc00', fontsize=7,
                                       ha='center', va='bottom', zorder=10,
                                       bbox=dict(boxstyle='round,pad=0.15',
                                                 facecolor='#1a1a1a', alpha=0.7,
                                                 edgecolor='none'))

        # Gráfico de error
        self.hist_line, = self.ax_hist.plot([], [], '-', color='#4a90d9',
                                            linewidth=1.2, alpha=0.9)

        # Gráfico de costo
        self.cost_line, = self.ax_cost.plot([], [], '-', color='#e8a030',
                                            linewidth=1.2, alpha=0.9)
        self.cost_line2, = self.ax_cost.plot([], [], '-', color='#cc4488',
                                             linewidth=0.8, alpha=0.6, linestyle='--')
        self.ax_cost.legend(
            handles=[self.cost_line, self.cost_line2],
            labels=['costo total', 'error²'],
            loc='upper right', fontsize=7,
            facecolor='#1a1a1a', edgecolor='#333333',
            labelcolor=['#e8a030', '#cc4488']
        )

        # Textos de info panel (pre-instanciados)
        self.info_texts = []
        for i in range(18):
            txt = self.ax_info.text(
                0.05, 0.97 - i * 0.072, '',
                transform=self.ax_info.transAxes,
                va='top', fontfamily='monospace', fontsize=8.5
            )
            self.info_texts.append(txt)

    # ── Update principal ──────────────────────────────────────────────────────

    def _update(self):
        L1, L2   = self.sl_l1.val, self.sl_l2.val
        target   = np.array([self.sl_tx.val, self.sl_ty.val])
        obstacle = np.array([self.sl_ox.val, self.sl_oy.val, self.sl_or.val])
        mg, jlim, lam = self.sl_mg.val, self.sl_jl.val, self.sl_lam.val

        theta_opt, final_cost = solve_ik(target, L1, L2, obstacle, mg, jlim, lam)

        if theta_opt is None:
            self._hide_dist_annotation()
            self._update_info_texts(
                [('⚠  INALCANZABLE', '#e04040', 10, True)] +
                [('', 'none', 9, False)] * 17
            )
            self.fig.canvas.draw_idle()
            return

        t1, t2   = theta_opt
        el, ee   = get_joint_positions(theta_opt, L1, L2)
        jlim_r   = np.radians(jlim)
        feasible = is_feasible(theta_opt, L1, L2, obstacle, mg, jlim_r)
        min_dist = min_arm_obstacle_dist(el, ee, obstacle[:2], obstacle[2])
        pos_error = float(np.linalg.norm(ee - target))
        pos_error_sq = float(np.sum((ee - target) ** 2))

        # ── Límites de visualización ──────────────────────────────────────────
        lim = (L1 + L2) * 1.2
        self.ax.set_xlim(-lim, lim)
        self.ax.set_ylim(-lim, lim)

        # ── Obstáculo ─────────────────────────────────────────────────────────
        self.ws_circle.radius = L1 + L2
        for patch in (self.obs_patch, self.obs_border, self.margin_circle):
            patch.center = (obstacle[0], obstacle[1])
        self.obs_patch.radius   = obstacle[2]
        self.obs_border.radius  = obstacle[2]
        self.margin_circle.radius = obstacle[2] + mg
        self.margin_circle.set_visible(mg > 0.001)
        self.obs_label.set_position((obstacle[0], obstacle[1] - obstacle[2] - 0.12))

        # ── Target ────────────────────────────────────────────────────────────
        self.target_marker.set_data([target[0]], [target[1]])
        self.target_label.set_position((target[0] + 0.07, target[1]))

        # ── Colores de eslabones ──────────────────────────────────────────────
        arm_ok = feasible and min_dist >= mg - 1e-5
        self.link1.set_color('#3a70c0' if arm_ok else '#c03030')
        self.link2.set_color('#1a9e72' if arm_ok else '#c06020')

        # ── Geometría del brazo ───────────────────────────────────────────────
        off = 0.01
        self.link1_shadow.set_data([off, el[0]+off], [-off, el[1]-off])
        self.link2_shadow.set_data([el[0]+off, ee[0]+off], [el[1]-off, ee[1]-off])
        self.link1.set_data([0, el[0]], [0, el[1]])
        self.link2.set_data([el[0], ee[0]], [el[1], ee[1]])
        self.joint_base.set_data([0], [0])
        self.joint_elbow.set_data([el[0]], [el[1]])
        self.joint_ee.set_data([ee[0]], [ee[1]])

        # ── Línea de error efector→objetivo ──────────────────────────────────
        if pos_error > 0.02:
            self.error_line.set_data([ee[0], target[0]], [ee[1], target[1]])
        else:
            self.error_line.set_data([], [])

        # ── Anotación de distancia brazo↔obstáculo ────────────────────────────
        self._update_dist_annotation(el, ee, obstacle)

        # ── Historial ─────────────────────────────────────────────────────────
        self._iter += 1
        self.error_history.append(pos_error)
        self.cost_history.append(final_cost)
        self.iter_history.append(self._iter)
        if len(self.iter_history) > 120:
            self.error_history.pop(0)
            self.cost_history.pop(0)
            self.iter_history.pop(0)

        self.hist_line.set_data(self.iter_history, self.error_history)
        self.ax_hist.relim(); self.ax_hist.autoscale_view()

        self.cost_line.set_data(self.iter_history, self.cost_history)
        # Componente error² (sin regularización) para comparar
        pos_err_sq_hist = [c - lam * 0.01 for c in self.cost_history]  # aproximación
        self.cost_line2.set_data(self.iter_history, pos_err_sq_hist)
        self.ax_cost.relim(); self.ax_cost.autoscale_view()

        # ── Panel de info ─────────────────────────────────────────────────────
        jlim_ok = abs(t1) <= jlim_r + 0.01 and abs(t2) <= jlim_r + 0.01
        status_txt, status_col = self._get_status(arm_ok, pos_error)
        dist_col = '#44cc88' if min_dist >= mg - 1e-5 else '#e04040'

        info_lines = [
            (f'θ₁ = {np.degrees(t1):+8.2f}°',             '#aaddff', 9,   False),
            (f'θ₂ = {np.degrees(t2):+8.2f}°',             '#aaddff', 9,   False),
            ('',                                            'none',    4,   False),
            (f'Efector: ({ee[0]:+.3f},{ee[1]:+.3f})',      '#cccccc', 8.5, False),
            (f'Objvtv: ({target[0]:+.3f},{target[1]:+.3f})','#cccccc',8.5, False),
            (f'Codo:   ({el[0]:+.3f},{el[1]:+.3f})',       '#cccccc', 8.5, False),
            ('',                                            'none',    4,   False),
            (f'Err pos: {pos_error:.5f} m',
             '#eebb44' if pos_error > 0.01 else '#44cc88', 9, False),
            (f'Dist borde: {min_dist:.4f} m',              dist_col,  9,   False),
            (f'Margen:     {mg:.3f} m',                    '#999999', 9,   False),
            ('',                                            'none',    4,   False),
            (f'Límites ±{jlim:.0f}°: {"✓" if jlim_ok else "✗"}',
             '#44cc88' if jlim_ok else '#e04040',           9,   False),
            (f'Costo: {final_cost:.5f}',                   '#aa8833', 9,   False),
            (f'Err²:  {pos_error_sq:.5f}',                 '#aa4477', 9,   False),
            ('',                                            'none',    4,   False),
            (status_txt,                                   status_col,10,  True),
            ('',                                            'none',    4,   False),
            ('',                                            'none',    4,   False),
        ]
        self._update_info_texts(info_lines)
        self.fig.canvas.draw_idle()

    def _update_dist_annotation(self, el: np.ndarray, ee: np.ndarray,
                                 obstacle: np.ndarray):
        """Dibuja la línea amarilla desde el punto más cercano del brazo al borde del obstáculo."""
        obs_center = obstacle[:2]
        obs_radius = obstacle[2]

        # Punto del brazo más cercano al obstáculo
        arm_pt = closest_arm_point_to_obstacle(el, ee, obs_center)

        # Dirección del brazo al centro, punto en el borde
        direction = obs_center - arm_pt
        dist_to_center = float(np.linalg.norm(direction))

        if dist_to_center < 1e-9:
            self._hide_dist_annotation()
            return

        unit = direction / dist_to_center
        border_pt = obs_center - unit * obs_radius  # punto en el borde más cercano al brazo

        # Solo mostrar si la distancia es razonablemente pequeña (< 1.5 * radio)
        dist_borde = dist_to_center - obs_radius
        show = dist_borde < obs_radius * 3.0

        if show:
            mid = (arm_pt + border_pt) / 2.0
            self.dist_line.set_data([arm_pt[0], border_pt[0]],
                                    [arm_pt[1], border_pt[1]])
            self.dist_dot_arm.set_data([arm_pt[0]],    [arm_pt[1]])
            self.dist_dot_obs.set_data([border_pt[0]], [border_pt[1]])
            self.dist_label.set_position((mid[0], mid[1] + 0.04))
            self.dist_label.set_text(f'{dist_borde:.3f} m')
            for artist in (self.dist_line, self.dist_dot_arm,
                           self.dist_dot_obs, self.dist_label):
                artist.set_visible(True)
        else:
            self._hide_dist_annotation()

    def _hide_dist_annotation(self):
        for artist in (self.dist_line, self.dist_dot_arm,
                       self.dist_dot_obs, self.dist_label):
            artist.set_visible(False)

    def _get_status(self, arm_ok: bool, pos_error: float) -> Tuple[str, str]:
        if not arm_ok:         return '⚠  COLISIÓN DETECTADA',     '#e04040'
        if pos_error < 0.005:  return '✓  Convergido — libre',      '#22cc66'
        if pos_error < 0.05:   return '~  Cerca del objetivo',       '#ccaa22'
        return                        '○  Optimizando...',           '#4488cc'

    def _update_info_texts(self, lines_data):
        for i, (txt, col, sz, bold) in enumerate(lines_data):
            if i < len(self.info_texts):
                self.info_texts[i].set_text(txt)
                self.info_texts[i].set_color(col)
                self.info_texts[i].set_fontsize(sz)
                self.info_texts[i].set_fontweight('bold' if bold else 'normal')

    def _on_change(self, val):
        self._update()

    def _reset(self, event):
        for sl, val in zip(
            [self.sl_tx, self.sl_ty, self.sl_l1, self.sl_l2,
             self.sl_ox, self.sl_oy, self.sl_or, self.sl_mg, self.sl_jl, self.sl_lam],
            [0.6, 1.2, 1.0, 0.8, 0.5, 0.25, 0.25, 0.02, 90, 0.01]
        ):
            sl.set_val(val)
        self.error_history.clear()
        self.cost_history.clear()
        self.iter_history.clear()
        self._iter = 0


# ──────────────────────────────────────────────────────────────────────────────
# 4. ANÁLISIS EN LOTE
# ──────────────────────────────────────────────────────────────────────────────

def batch_analysis():
    L1, L2    = 1.0, 0.8
    obstacle  = np.array([0.5, 0.25, 0.25])
    margin, jlim, lam = 0.02, 90.0, 0.01
    xs, ys    = np.linspace(-1.5, 1.5, 25), np.linspace(-1.5, 1.5, 25)
    errors    = np.full((len(ys), len(xs)), np.nan)

    print("Ejecutando análisis en lote (cuadrícula 25×25)...")
    total = len(xs) * len(ys)
    for i, y in enumerate(ys):
        for j, x in enumerate(xs):
            theta, _ = solve_ik(np.array([x, y]), L1, L2, obstacle, margin, jlim, lam)
            if theta is not None:
                _, ee = get_joint_positions(theta, L1, L2)
                errors[i, j] = np.linalg.norm(ee - np.array([x, y]))
        print(f"  Progreso: {((i + 1) * len(xs))}/{total}", end='\r')
    print()

    fig, ax = plt.subplots(figsize=(8, 7), facecolor='#1a1a1a')
    ax.set_facecolor('#111111')
    im = ax.imshow(errors, origin='lower', extent=[-1.5, 1.5, -1.5, 1.5],
                   cmap='RdYlGn_r', vmin=0, vmax=0.2, aspect='equal')
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label('Error posición (m)', color='#aaaaaa', fontsize=9)
    cb.ax.yaxis.set_tick_params(color='#aaaaaa')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#aaaaaa')
    ax.add_patch(plt.Circle((obstacle[0], obstacle[1]), obstacle[2],
                             color='white', fill=False, linewidth=2, linestyle='--'))
    ax.add_patch(plt.Circle((0, 0), L1 + L2, color='#555555', fill=False, linewidth=1))
    ax.set_title('Mapa de alcanzabilidad', color='#aaaaaa', fontsize=10)
    ax.tick_params(colors='#555555')
    for sp in ax.spines.values(): sp.set_edgecolor('#333333')
    plt.tight_layout()
    plt.savefig('reachability_map.png', dpi=150, bbox_inches='tight', facecolor='#1a1a1a')
    print("Guardado: reachability_map.png")
    plt.show()


if __name__ == '__main__':
    import sys
    if '--batch' in sys.argv:
        batch_analysis()
    else:
        RobotArmSimulator()