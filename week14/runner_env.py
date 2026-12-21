# -*- coding: utf-8 -*-
"""長腿賽跑（原創）：2D 雙腿小人，自己寫的簡化物理，可以一次跑很多個環境（numpy 向量化）。

身體：軀幹（有質量、會轉）＋兩條腿（大腿、小腿、腳掌，質量很小），每條腿 3 個關節：髖、膝、踝。
腳掌有腳跟、腳尖兩個接觸點。
感測器（觀測 21 個數字）：
  IMU 4 個：軀幹傾斜角、角速度、往前速度、往上速度
  關節編碼器 12 個：左髖、左膝、左踝、右髖、右膝、右踝的角度；同樣 6 個的角速度（×0.1）
  腳底開關 2 個：左腳、右腳有沒有踩地
  任務標記 3 個：往前跑 [1,0,0]、冰面往前跑 [0,1,0]、倒退跑 [0,0,1]
動作 6 個：6 個關節的目標角度，範圍 −1～1（馬達用 PD 控制去追）
獎勵：往目標方向跑 1 公尺 +10，每步扣一點點出力；跌倒 −5 並結束；最多 1000 步（20 秒）
任務（task）：0 往前跑（平地）、1 冰面往前跑（摩擦 0.15）、2 倒退跑（平地，往左跑才加分；小人面向右，所以是倒退）
"""
import numpy as np

DT, SUB = 0.02, 10
H_T, L1, L2 = 0.25, 0.42, 0.42          # 半個軀幹長、大腿、小腿
HEEL, TOE, FOOT_H = 0.06, 0.16, 0.06    # 腳跟往後、腳尖往前、踝到地的高度
M, I_T = 8.0, 8.0 * 0.5 ** 2 / 12
I_J = np.array([0.3, 0.15, 0.05])       # 髖、膝、踝帶動的轉動慣量
B_J = np.array([3.0, 3.0, 1.0])
TAU = np.array([60.0, 40.0, 20.0])
LO = np.array([-1.2, -2.4, -0.8]); HI = np.array([1.2, 0.0, 0.8])
G = 9.8
KP, KD = np.array([150.0, 150.0, 60.0]), np.array([8.0, 8.0, 3.0])
KG, CG, KT, CT = 1.0e4, 300.0, 1.0e4, 150.0
FRICTION = [1.0, 0.15, 1.0]
DIRECTION = [1.0, 1.0, -1.0]
OBS_DIM, ACT_DIM, MAX_STEPS = 21, 6, 1000
NJ = 3


def targets(a):
    """動作（−1～1）→ 目標角度：髖 −1.1～1.1、膝 0～−2.2、踝 −0.7～0.7"""
    return np.stack([a[:, 0] * 1.1, -(a[:, 1] + 1) * 1.1, a[:, 2] * 0.7], 1)


class Runner:
    def __init__(self, n=1, task=0, seed=0):
        self.n, self.rng = n, np.random.default_rng(seed)
        self.task = np.full(n, task, np.int64)
        z = lambda: np.zeros(n)
        self.x, self.y, self.th, self.vx, self.vy, self.w = z(), z(), z(), z(), z(), z()
        self.q, self.dq = np.zeros((n, 2, NJ)), np.zeros((n, 2, NJ))
        self.anchor, self.cont = np.zeros((n, 2, 2)), np.zeros((n, 2, 2), bool)   # 每條腿：腳跟、腳尖
        self.t = np.zeros(n, np.int64)
        self.reset(np.ones(n, bool))

    def reset(self, m):
        k = int(m.sum())
        if k == 0: return
        self.x[m] = 0.0; self.y[m] = H_T + L1 + L2 + FOOT_H - 0.004
        self.th[m] = self.rng.uniform(-0.03, 0.03, k)
        self.vx[m] = 0; self.vy[m] = 0; self.w[m] = 0
        q0 = np.zeros((k, 2, NJ)); q0[:, 0, 0] = 0.15; q0[:, 1, 0] = -0.15
        q0[:, :, 0] += self.rng.uniform(-0.05, 0.05, (k, 2))
        q0[:, 0, 2] = -0.15; q0[:, 1, 2] = 0.15                # 腳掌平貼地面
        self.q[m] = q0; self.dq[m] = 0; self.cont[m] = False; self.t[m] = 0

    def points(self):
        """髖；每條腿的膝、踝、腳跟、腳尖座標（給畫圖、接觸用）"""
        hx = self.x + H_T * np.sin(self.th); hy = self.y - H_T * np.cos(self.th)
        legs = []
        for l in range(2):
            a1 = self.th + self.q[:, l, 0]; a2 = a1 + self.q[:, l, 1]; a3 = a2 + self.q[:, l, 2]
            kx = hx + L1 * np.sin(a1); ky = hy - L1 * np.cos(a1)
            ax = kx + L2 * np.sin(a2); ay = ky - L2 * np.cos(a2)
            # 腳掌：從踝往下 FOOT_H，再沿腳掌方向前後伸
            bx = ax + FOOT_H * np.sin(a3); by = ay - FOOT_H * np.cos(a3)
            ux, uy = np.cos(a3), np.sin(a3)
            legs.append(dict(k=(kx, ky), a=(ax, ay), heel=(bx - HEEL * ux, by - HEEL * uy), toe=(bx + TOE * ux, by + TOE * uy), ang=(a1, a2, a3)))
        return hx, hy, legs

    def obs(self):
        o = np.zeros((self.n, OBS_DIM), np.float32)
        o[:, 0], o[:, 1], o[:, 2], o[:, 3] = self.th, self.w * 0.1, self.vx, self.vy
        o[:, 4:10] = self.q.reshape(self.n, 6); o[:, 10:16] = self.dq.reshape(self.n, 6) * 0.1
        o[:, 16:18] = self.cont.any(2)
        o[np.arange(self.n), 18 + self.task] = 1
        return o

    def step(self, a):
        a = np.clip(np.asarray(a, np.float64), -1, 1).reshape(self.n, 2, NJ)
        x0 = self.x.copy()
        mu = np.array(FRICTION)[self.task]
        h = DT / SUB
        tg = np.stack([targets(a[:, 0]), targets(a[:, 1])], 1)
        for _ in range(SUB):
            hx, hy, legs = self.points()
            Fx, Fy, Tt = np.zeros(self.n), -M * G * np.ones(self.n), np.zeros(self.n)
            ddq = np.zeros((self.n, 2, NJ))
            # 速度：用身體與關節角速度推出每個點的速度
            hvx = self.vx + H_T * np.cos(self.th) * self.w; hvy = self.vy + H_T * np.sin(self.th) * self.w
            for l in range(2):
                L = legs[l]; a1, a2, a3 = L['ang']
                w1 = self.w + self.dq[:, l, 0]; w2 = w1 + self.dq[:, l, 1]; w3 = w2 + self.dq[:, l, 2]
                kvx = hvx + L1 * np.cos(a1) * w1; kvy = hvy + L1 * np.sin(a1) * w1
                avx = kvx + L2 * np.cos(a2) * w2; avy = kvy + L2 * np.sin(a2) * w2
                ax_, ay_ = L['a']; kx, ky = L['k']
                tq = np.zeros((self.n, NJ))                          # 地面力對 髖、膝、踝 的力矩
                for ci, (px, py) in enumerate((L['heel'], L['toe'])):
                    pvx = avx - (py - ay_) * w3; pvy = avy + (px - ax_) * w3
                    c = py < 0
                    new = c & ~self.cont[:, l, ci]
                    self.anchor[new, l, ci] = px[new]
                    self.cont[:, l, ci] = c
                    N = np.where(c, np.maximum(KG * (-py) - CG * pvy, 0), 0)
                    ft = -KT * (px - self.anchor[:, l, ci]) - CT * pvx
                    lim = mu * N
                    slip = np.abs(ft) > lim
                    ft = np.where(slip, np.sign(ft) * lim, ft)
                    self.anchor[:, l, ci] = np.where(slip & c, px + ft / KT, self.anchor[:, l, ci])
                    ft = np.where(c, ft, 0)
                    tq[:, 0] += (px - hx) * N - (py - hy) * ft
                    tq[:, 1] += (px - kx) * N - (py - ky) * ft
                    tq[:, 2] += (px - ax_) * N - (py - ay_) * ft
                    Fx += ft; Fy += N
                    Tt += (hx - self.x) * N - (hy - self.y) * ft
                qq, dd = self.q[:, l], self.dq[:, l]
                lim_t = np.where(qq < LO, (LO - qq) * 400 - dd * 8, 0) + np.where(qq > HI, (HI - qq) * 400 - dd * 8, 0)
                mot = np.clip(KP * (tg[:, l] - qq) - KD * dd, -TAU, TAU)
                seg = (mot + tq + lim_t - B_J * dd) / I_J          # 大腿、小腿、腳掌的轉動加速度
                ddq[:, l, 0] = seg[:, 0]; ddq[:, l, 1] = seg[:, 1] - seg[:, 0]; ddq[:, l, 2] = seg[:, 2] - seg[:, 1]
                Tt += -mot[:, 0] - lim_t[:, 0]
            alpha = Tt / I_T
            self.vx += Fx / M * h; self.vy += Fy / M * h; self.w += alpha * h
            ddq[:, :, 0] -= alpha[:, None]
            self.dq = np.clip(self.dq + ddq * h, -30, 30)
            self.x += self.vx * h; self.y += self.vy * h; self.th += self.w * h
            self.q += self.dq * h
        self.t += 1
        fell = (self.y < 0.6) | (np.abs(self.th) > 1.0)
        r = (self.x - x0) * np.array(DIRECTION)[self.task] * 10 - 0.01 * (a.reshape(self.n, -1) ** 2).sum(1) + np.where(fell, -5.0, 0.0)
        trunc = (self.t >= MAX_STEPS) & ~fell
        return self.obs(), r.astype(np.float32), fell, trunc
