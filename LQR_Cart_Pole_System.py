import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle
from scipy.linalg import solve_continuous_are


# --- 物理参数 ---
M, m, L, g = 1.0, 0.2, 1.0, 9.81
dt = 0.01

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class CartPoleLQR:
    def __init__(self):
        # 状态格式: [x, x_dot, theta, theta_dot]
        # theta = 0 表示直立平衡点
        self.state = np.array([0.0, 0.0, 0.3, 0.0], dtype=float)
        self.K = self._compute_lqr_gain()
        self.sim_time = 0.0
        self.stable_time = None
        self.stable_duration = 0.0
        self.compute_times = []

    def _compute_lqr_gain(self):
        # 在 theta = 0 附近做线性化，得到连续时间状态空间模型
        A = np.zeros((4, 4))
        B = np.zeros((4, 1))

        A[0, 1] = 1.0
        A[1, 2] = -(m * g) / M
        A[2, 3] = 1.0
        A[3, 2] = g * (M + m) / (L * M)

        B[1, 0] = 1.0 / M
        B[3, 0] = -1.0 / (M * L)

        # 角度和位置权重更高，表示更关心倒立与小车居中
        Q = np.diag([10.0, 1.0, 120.0, 10.0])
        R = np.array([[0.1]])

        P = solve_continuous_are(A, B, Q, R)
        return np.linalg.inv(R) @ (B.T @ P)

    def dynamics(self, state, u):
        x, x_dot, theta, theta_dot = state
        sin_theta, cos_theta = np.sin(theta), np.cos(theta)

        total_mass = M + m
        polemass_length = m * L
        theta_acc_num = g * sin_theta - cos_theta * (u + polemass_length * theta_dot**2 * sin_theta) / total_mass
        theta_acc_den = L * (4.0 / 3.0 - m * cos_theta**2 / total_mass)
        theta_acc = theta_acc_num / theta_acc_den

        x_acc = (u + polemass_length * (theta_dot**2 * sin_theta - theta_acc * cos_theta)) / total_mass

        return np.array([x_dot, x_acc, theta_dot, theta_acc], dtype=float)

    def _is_stable(self):
        x, x_dot, theta, theta_dot = self.state
        return (
            abs(theta) < 0.05
            and abs(theta_dot) < 0.2
            and abs(x) < 0.25
            and abs(x_dot) < 0.5
        )

    def step(self):
        start = time.perf_counter()

        error = self.state.copy()
        u = -float(self.K @ error)
        u = np.clip(u, -100.0, 100.0)

        # 标准 RK4 积分
        k1 = self.dynamics(self.state, u)
        k2 = self.dynamics(self.state + 0.5 * dt * k1, u)
        k3 = self.dynamics(self.state + 0.5 * dt * k2, u)
        k4 = self.dynamics(self.state + dt * k3, u)
        self.state = self.state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        self.state[2] = wrap_angle(self.state[2])

        elapsed = time.perf_counter() - start
        self.compute_times.append(elapsed)

        self.sim_time += dt
        if self._is_stable():
            self.stable_duration += dt
            if self.stable_time is None and self.stable_duration >= 1.0:
                self.stable_time = self.sim_time
                print(f"[LQR] 稳定时间达到: {self.stable_time:.2f} s")
        else:
            self.stable_duration = 0.0

        return self.state, u, elapsed


def update_view(ax, x):
    view_center = np.clip(x, -1.6, 1.6)
    ax.set_xlim(view_center - 2.0, view_center + 2.0)


def build_scene():
    env = CartPoleLQR()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(-2.2, 1.8)
    ax.set_ylim(-1.2, 1.2)
    ax.set_facecolor("white")

    # 使用 PID 脚本同款小车样式: 黑色矩形车体
    cart = Rectangle((0.0, -0.1), 0.4, 0.2, facecolor="black", edgecolor="black", linewidth=1.0)
    ax.add_patch(cart)

    pole_line, = ax.plot([], [], "o-", lw=4, color="green")
    info_text = ax.text(
        0.02,
        0.98,
        "",
        transform=ax.transAxes,
        fontsize=11,
        va="top",
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "black"},
    )

    step_counter = {"i": 0}

    def update(_):
        step_counter["i"] += 1
        state, _, elapsed = env.step()
        x, _, theta, _ = state

        update_view(ax, x)

        cart.set_xy((x - 0.2, -0.1))
        pole_line.set_data([x, x + L * np.sin(theta)], [0, L * np.cos(theta)])

        stable_label = f"稳定时间: {env.stable_time:.2f} s" if env.stable_time is not None else "稳定时间: 未达到"
        info_text.set_text(
            f"x: {x:.2f}, theta: {theta:.2f}\n"
            f"实时 theta: {theta:.3f} rad\n"
            f"{stable_label}\n"
            f"单步计算开销: {elapsed * 1000:.3f} ms"
        )

        if step_counter["i"] % 50 == 0:
            avg_cost = np.mean(env.compute_times[-50:]) * 1000.0
            print(f"[LQR] 第 {step_counter['i']} 帧，最近 50 步平均计算开销: {avg_cost:.3f} ms")

        return cart, pole_line, info_text

    return env, fig, ax, update


if __name__ == "__main__":
    env, fig, ax, update = build_scene()
    ani = FuncAnimation(fig, update, frames=1000, interval=20, blit=False)
    plt.show()

    if env.compute_times:
        avg_cost = np.mean(env.compute_times) * 1000.0
        print(f"[LQR] 全局平均单步计算开销: {avg_cost:.3f} ms")
        if env.stable_time is not None:
            print(f"[LQR] 首次稳定时间: {env.stable_time:.2f} s")
        else:
            print("[LQR] 未在当前仿真时长内达到稳定状态")