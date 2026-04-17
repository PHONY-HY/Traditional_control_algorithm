import time

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# --- 物理参数 ---
M, m, L, g = 1.0, 0.2, 1.0, 9.81
dt = 0.01  # 缩小步长提高数值稳定性

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def wrap_angle(theta):
    return (theta + np.pi) % (2 * np.pi) - np.pi


class CartPolePID:
    def __init__(self):
        # 初始状态: [x, x_dot, theta, theta_dot] 
        # theta = 0 为垂直向上，顺时针为正
        self.state = np.array([0.0, 0.0, 0.3, 0.0], dtype=float)

        # 真实 PID 参数(整定后): 基于非线性仿真随机搜索 + 人工筛选
        # 在当前坐标定义下，位置环项与角度环项同号叠加可获得更好稳定性
        self.kp_theta = 152.8892
        self.ki_theta = 27.0050
        self.kd_theta = 49.4593

        self.kp_x = 21.2039
        self.ki_x = 2.1579
        self.kd_x = 24.1139

        self.int_theta = 0.0
        self.int_x = 0.0
        self.int_theta_limit = 0.6
        self.int_x_limit = 2.0
        self.u_limit = 100.0

        self.sim_time = 0.0
        self.stable_time = None
        self.stable_duration = 0.0
        self.compute_times = []

    def _compute_pid_control(self):
        x, dx, th, dth = self.state
        th = wrap_angle(th)

        self.int_theta = np.clip(self.int_theta + th * dt, -self.int_theta_limit, self.int_theta_limit)
        self.int_x = np.clip(self.int_x + x * dt, -self.int_x_limit, self.int_x_limit)

        # 当前坐标约定下，theta/x 两组误差项同向叠加可实现稳定闭环
        u_unsat = (
            self.kp_theta * th
            + self.kd_theta * dth
            + self.ki_theta * self.int_theta
            + self.kp_x * x
            + self.kd_x * dx
            + self.ki_x * self.int_x
        )

        u = float(np.clip(u_unsat, -self.u_limit, self.u_limit))

        # 简单抗积分饱和: 饱和时轻微回退积分量
        if abs(u_unsat - u) > 1e-9:
            self.int_theta = np.clip(self.int_theta - 0.5 * th * dt, -self.int_theta_limit, self.int_theta_limit)
            self.int_x = np.clip(self.int_x - 0.5 * x * dt, -self.int_x_limit, self.int_x_limit)

        return u

    def dynamics(self, s, u):
        x, dx, th, dth = s
        sn, cn = np.sin(th), np.cos(th)
        
        # 严格非线性方程 (对齐坐标系)
        # 根据图纸：力 F 向右为正，theta 顺时针为正
        m_total = M + m
        # 这里直接使用非线性模型，PID 在该模型上闭环控制
        ml_dth2_sn = m * L * dth**2 * sn
        
        # 计算角加速度
        num_th = g * sn - cn * (u + ml_dth2_sn) / m_total
        den_th = L * (4/3 - m * cn**2 / m_total)
        th_acc = num_th / den_th
        
        # 计算水平加速度
        x_acc = (u + m * L * (dth**2 * sn - th_acc * cn)) / m_total
        
        return np.array([dx, x_acc, dth, th_acc])

    def step(self):
        start = time.perf_counter()

        # PID 控制量计算
        u = self._compute_pid_control()

        # 标准 RK4 积分
        k1 = self.dynamics(self.state, u)
        k2 = self.dynamics(self.state + 0.5*dt*k1, u)
        k3 = self.dynamics(self.state + 0.5*dt*k2, u)
        k4 = self.dynamics(self.state + dt*k3, u)
        self.state += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        
        # 角度归一化 (-pi, pi)
        self.state[2] = wrap_angle(self.state[2])

        elapsed = time.perf_counter() - start
        self.compute_times.append(elapsed)

        self.sim_time += dt
        x, dx, th, dth = self.state
        is_stable = abs(th) < 0.05 and abs(dth) < 0.2 and abs(x) < 0.25 and abs(dx) < 0.5
        if is_stable:
            self.stable_duration += dt
            if self.stable_time is None and self.stable_duration >= 1.0:
                self.stable_time = self.sim_time
                print(f"[PID] 稳定时间达到: {self.stable_time:.2f} s")
        else:
            self.stable_duration = 0.0

        return self.state, elapsed


def update_view(ax, x):
    view_center = np.clip(x, -1.6, 1.6)
    ax.set_xlim(view_center - 2.0, view_center + 2.0)

def build_scene():
    env = CartPolePID()
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.set_xlim(-2, 2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_facecolor("white")
    cart = plt.Rectangle((0, -0.1), 0.4, 0.2, fc='black')
    ax.add_patch(cart)
    pole, = ax.plot([], [], 'o-', lw=4, color='green')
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

    def update(i):
        step_counter["i"] += 1

        s, elapsed = env.step()
        update_view(ax, s[0])

        cart.set_xy((s[0]-0.2, -0.1))
        pole.set_data([s[0], s[0] + L*np.sin(s[2])], [0, L*np.cos(s[2])])

        stable_label = f"稳定时间: {env.stable_time:.2f} s" if env.stable_time is not None else "稳定时间: 未达到"
        info_text.set_text(
            f"x: {s[0]:.2f}, theta: {s[2]:.2f}\n"
            f"实时 theta: {s[2]:.3f} rad\n"
            f"{stable_label}\n"
            f"单步计算开销: {elapsed * 1000:.3f} ms"
        )

        if step_counter["i"] % 50 == 0:
            avg_cost = np.mean(env.compute_times[-50:]) * 1000.0
            print(f"[PID] 第 {step_counter['i']} 帧，最近 50 步平均计算开销: {avg_cost:.3f} ms")

        return cart, pole, info_text

    return env, fig, ax, update


if __name__ == "__main__":
    env, fig, ax, update = build_scene()
    ani = FuncAnimation(fig, update, frames=200, interval=20, blit=False)
    plt.show()

    if env.compute_times:
        avg_cost = np.mean(env.compute_times) * 1000.0
        print(f"[PID] 全局平均单步计算开销: {avg_cost:.3f} ms")
        if env.stable_time is not None:
            print(f"[PID] 首次稳定时间: {env.stable_time:.2f} s")
        else:
            print("[PID] 未在当前仿真时长内达到稳定状态")