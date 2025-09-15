import numpy as np
import matplotlib.pyplot as plt

# （可选）为中文标签设置字体；如果你的环境没有这些字体，可注释掉
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Noto Sans CJK SC', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ---- 数据（来自你的表）----
y_knob = np.array([27, 26, 25, 23.5, 22, 20.5, 19, 17.5, 16, 14.5, 13, 11.5, 10, 8.5, 7, 5, 4, 2.5, 1, 0], dtype=float)
y_dbm  = np.array([-37.69, -34.96, -32.56, -30.55, -29.69, -28.39, -28.07, -28.19, -28.56, -29.13, -30.38, -31.05, -31.68, -32.64, -33.52, -34.46, -36.05, -36.69, -37.29, -37.62], dtype=float)

z_knob = np.array([9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22], dtype=float)
z_dbm  = np.array([-36.85, -33.95, -30.64, -29.41, -28.44, -27.97, -28.07, -28.99, -29.97, -32.03, -33.60, -35.36, -38.38, -39.93], dtype=float)

# ---- 简单的局部多项式平滑（Savitzky-Golay 思想）----
def smooth_polyfit(x, y, window=5, deg=2):
    n = len(y)
    if window % 2 == 0:
        window += 1
    window = max(min(window, n if n % 2 == 1 else n-1), deg+1 if (deg+1) % 2 == 1 else deg+2)
    half = window // 2
    ys = np.empty_like(y, dtype=float)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        if hi - lo < window:
            if lo == 0:
                hi = min(n, window)
            elif hi == n:
                lo = max(0, n - window)
        xx = x[lo:hi]
        yy = y[lo:hi]
        x0 = x[i]
        coef = np.polyfit(xx - x0, yy, deg)
        ys[i] = np.polyval(coef, 0.0)
    return ys

y_s = smooth_polyfit(y_knob, y_dbm, window=5, deg=2)
z_s = smooth_polyfit(z_knob, z_dbm, window=5, deg=2)

# ---- 两个 subplot 作图 ----
plt.figure(figsize=(11, 4.5))

# 子图1：Y方向
plt.subplot(1, 2, 1)
plt.scatter(y_knob, y_dbm)
plt.plot(y_knob, y_s, '-')
plt.xlabel("Y方向旋钮示数")
plt.ylabel("输出光功率 (dBm)")
plt.grid(True)

# 子图2：Z方向
plt.subplot(1, 2, 2)
plt.scatter(z_knob, z_dbm)
plt.plot(z_knob, z_s, '-')
j = int(np.argmax(z_s))
plt.xlabel("Z方向旋钮示数")
plt.ylabel("输出光功率 (dBm)")
plt.grid(True)

plt.tight_layout()
# 可选：保存
# plt.savefig("YZ_subplot.png", dpi=200, bbox_inches="tight")
plt.show()
