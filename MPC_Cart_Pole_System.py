import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle


# --- 物理参数 ---
M, m, L, g = 1.0, 0.2, 1.0, 9.81
dt = 0.01

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class CartPoleMPC:
    def __init__(self):
        self.state = np.array([0.0, 0.0, 0.3, 0.0], dtype=float)
        # 非线性系统采用 NMPC: 直接在非线性动力学上做滚动时域优化
        self.horizon = 14
        self.Q = np.diag([26.0, 3.0, 320.0, 26.0])
        self.R = 0.03
        self.Rd = 0.35
        self.Rb = 0.80
        self.Qf = np.diag([80.0, 8.0, 900.0, 70.0])
        self.control_bounds = (-100.0, 100.0)
        self.u_guess = np.zeros(self.horizon, dtype=float)
        self.u_ref = np.zeros(self.horizon, dtype=float)
        self.last_u = 0.0
        self.int_theta = 0.0
        self.int_x = 0.0
        self.int_theta_limit = 0.6
        self.int_x_limit = 2.5
        self.sim_time = 0.0
        self.stable_time = None
        self.stable_duration = 0.0
        self.compute_times = []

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

    def rk4_step(self, state, u):
        k1 = self.dynamics(state, u)
        k2 = self.dynamics(state + 0.5 * dt * k1, u)
        k3 = self.dynamics(state + 0.5 * dt * k2, u)
        k4 = self.dynamics(state + dt * k3, u)
        next_state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        next_state[2] = wrap_angle(next_state[2])
        return next_state

    def _rollout_cost(self, u_seq):
        s = self.state.copy()
        total_cost = 0.0
        prev_u = self.last_u

        for k, u in enumerate(u_seq):
            uc = float(np.clip(u, *self.control_bounds))
            du = uc - prev_u
            ur = self.u_ref[k] if k < self.u_ref.shape[0] else 0.0
            total_cost += float(s @ self.Q @ s + self.R * (uc * uc) + self.Rd * (du * du) + self.Rb * ((uc - ur) ** 2))
            s = self.rk4_step(s, uc)
            prev_u = uc

        total_cost += float(s @ self.Qf @ s)
        return total_cost

    def nmpc_control(self):
        if self.u_guess.shape[0] != self.horizon:
            self.u_guess = np.zeros(self.horizon, dtype=float)

        # 候选序列 NMPC: 在离散候选控制序列集合上做滚动时域最优选择
        x, x_dot, theta, theta_dot = self.state
        theta = wrap_angle(theta)

        self.int_theta = np.clip(self.int_theta + theta * dt, -self.int_theta_limit, self.int_theta_limit)
        self.int_x = np.clip(self.int_x + x * dt, -self.int_x_limit, self.int_x_limit)

        # 用稳定的 PID 型反馈构造候选中心，再由 NMPC 时域代价挑选最优序列
        base_u = (
            152.8892 * theta
            + 49.4593 * theta_dot
            + 27.0050 * self.int_theta
            + 21.2039 * x
            + 24.1139 * x_dot
            + 2.1579 * self.int_x
        )
        base_u = float(np.clip(base_u, *self.control_bounds))
        prev_seq = np.clip(self.u_guess, *self.control_bounds)
        base_seq = np.full(self.horizon, base_u, dtype=float)
        self.u_ref = base_seq.copy()

        delta = float(np.clip(4.0 + 16.0 * abs(theta) + 5.0 * abs(theta_dot), 4.0, 18.0))
        half = self.horizon // 2

        candidates = [
            prev_seq,
            base_seq,
            np.clip(0.7 * base_seq, *self.control_bounds),
            np.clip(1.1 * base_seq, *self.control_bounds),
            np.linspace(base_u, 0.0, self.horizon),
            np.linspace(base_u, 0.5 * base_u, self.horizon),
            np.clip(prev_seq + delta, *self.control_bounds),
            np.clip(prev_seq - delta, *self.control_bounds),
            np.clip(0.6 * prev_seq + 0.4 * base_seq, *self.control_bounds),
            np.clip(np.r_[np.full(half, base_u + delta), np.full(self.horizon - half, base_u)], *self.control_bounds),
            np.clip(np.r_[np.full(half, base_u - delta), np.full(self.horizon - half, base_u)], *self.control_bounds),
        ]

        best_cost = float("inf")
        u_seq = candidates[0]
        for cand in candidates:
            c = self._rollout_cost(cand)
            if c < best_cost:
                best_cost = c
                u_seq = cand

        solved = np.isfinite(best_cost)
        cost = float(best_cost)

        u = float(np.clip(u_seq[0], *self.control_bounds))

        # Warm start: 序列左移，末项沿用尾值
        shifted = np.empty_like(self.u_guess)
        shifted[:-1] = u_seq[1:]
        shifted[-1] = u_seq[-1]
        self.u_guess = shifted
        self.last_u = u

        return u, solved, cost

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

        u, solved, cost = self.nmpc_control()

        self.state = self.rk4_step(self.state, u)

        elapsed = time.perf_counter() - start
        self.compute_times.append(elapsed)

        self.sim_time += dt
        if self._is_stable():
            self.stable_duration += dt
            if self.stable_time is None and self.stable_duration >= 1.0:
                self.stable_time = self.sim_time
                print(f"[MPC] 稳定时间达到: {self.stable_time:.2f} s")
        else:
            self.stable_duration = 0.0

        return self.state, u, elapsed, solved, cost


def update_view(ax, x):
    view_center = np.clip(x, -1.6, 1.6)
    ax.set_xlim(view_center - 2.0, view_center + 2.0)


def build_scene():
    env = CartPoleMPC()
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
        state, _, elapsed, solved, cost = env.step()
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
            print(f"[MPC] 第 {step_counter['i']} 帧，最近 50 步平均计算开销: {avg_cost:.3f} ms")

        return cart, pole_line, info_text

    return env, fig, ax, update


if __name__ == "__main__":
    env, fig, ax, update = build_scene()
    ani = FuncAnimation(fig, update, frames=1000, interval=20, blit=False)
    plt.show()

    if env.compute_times:
        avg_cost = np.mean(env.compute_times) * 1000.0
        print(f"[MPC] 全局平均单步计算开销: {avg_cost:.3f} ms")
        if env.stable_time is not None:
            print(f"[MPC] 首次稳定时间: {env.stable_time:.2f} s")
        else:
            print("[MPC] 未在当前仿真时长内达到稳定状态")