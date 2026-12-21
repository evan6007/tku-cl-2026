# -*- coding: utf-8 -*-
"""貪食蛇環境（持續學習 RL 三週共用）。網站評分用的 TypeScript 版（snake.ts）跟這份逐步一致。

規則（rule）：
  0 classic   撞牆會死（第 1 週）
  1 wrap      牆變傳送門：從右邊出去從左邊回來（第 2 週夜晚）
  2 night     反向操控（按上往下走、按左往右走）＋ 4 顆固定的石頭 (2,2) (2,5) (6,2) (6,5)，撞石頭會死（第 14 週夜晚）
  3–7         第 3 週闖關用，之後再加

觀測：長度 328 的 float32 向量
  5 張 8×8 平面（頭、身體、蘋果、障礙物、毒蘋果）攤平 = 320
  + 8 維規則 one-hot（畫面上那一關的標記）
動作：0 上、1 右、2 下、3 左（往正後方走視為無效，繼續原方向）
獎勵：吃到蘋果 +1；死掉 −1；其他 0
結束：死掉（terminated）；連續 100 步沒吃到、或滿 1000 步（truncated）
"""
import numpy as np

N = 8                     # 場地 8×8
OBS_DIM = 5 * N * N + 8   # 328
N_ACTIONS = 4
MOVES = [(-1, 0), (0, 1), (1, 0), (0, -1)]   # 上右下左 (row, col)
HUNGER = 100
ROCKS = [(2, 2), (2, 5), (6, 2), (6, 5)]   # 夜晚的 4 顆石頭（列, 行），固定不動
MAX_STEPS = 1000


class Rng:
    """mulberry32：32 位元整數運算，TypeScript 版用同一個公式，兩邊抽到的蘋果位置完全一樣"""
    def __init__(self, seed):
        self.s = seed & 0xFFFFFFFF

    def random(self):
        self.s = (self.s + 0x6D2B79F5) & 0xFFFFFFFF
        t = self.s
        t = ((t ^ (t >> 15)) * (t | 1)) & 0xFFFFFFFF
        t = (t ^ (t + (((t ^ (t >> 7)) * (t | 61)) & 0xFFFFFFFF))) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296.0

    def randint(self, n):
        return int(self.random() * n)


class SnakeEnv:
    def __init__(self, rule=0, seed=0):
        self.rule = rule
        self.rng = Rng(seed)
        self.reset()

    def reset(self, seed=None):
        if seed is not None:
            self.rng = Rng(seed)
        r = N // 2
        self.body = [(r, 3), (r, 2), (r, 1)]       # 頭在最前面，一開始長 3 格、往右
        self.dir = 1
        self.obstacles = set()
        self.poison = set()
        self.food = None
        if self.rule == 2:                         # 夜晚：4 顆固定的石頭
            self.obstacles = set(ROCKS)
        self._place_food()
        self.steps = 0
        self.hunger = 0
        self.score = 0
        return self.obs()

    def _free_cells(self):
        taken = set(self.body) | self.obstacles | self.poison
        if self.food is not None:
            taken.add(self.food)
        return [(i, j) for i in range(N) for j in range(N) if (i, j) not in taken]

    def _place_food(self):
        free = self._free_cells()
        self.food = free[self.rng.randint(len(free))] if free else None

    def obs(self):
        g = np.zeros((5, N, N), np.float32)
        g[0][self.body[0]] = 1
        for c in self.body[1:]:
            g[1][c] = 1
        if self.food is not None:
            g[2][self.food] = 1
        for c in self.obstacles:
            g[3][c] = 1
        for c in self.poison:
            g[4][c] = 1
        rule = np.zeros(8, np.float32)
        rule[self.rule] = 1
        return np.concatenate([g.ravel(), rule])

    def step(self, action):
        """回傳 obs, reward, terminated, truncated"""
        if self.rule == 2:                         # 夜晚：反向操控
            action = (action + 2) % 4
        if len(self.body) > 1 and action == (self.dir + 2) % 4:
            action = self.dir                      # 不能直接掉頭
        self.dir = action
        di, dj = MOVES[action]
        hi, hj = self.body[0][0] + di, self.body[0][1] + dj
        self.steps += 1
        self.hunger += 1
        if self.rule == 1:                         # 傳送門
            hi, hj = hi % N, hj % N
        elif not (0 <= hi < N and 0 <= hj < N):
            return self.obs(), -1.0, True, False   # 撞牆
        head = (hi, hj)
        eat = head == self.food
        body_hit = self.body if eat else self.body[:-1]   # 沒吃到時尾巴會移走
        if head in body_hit or head in self.obstacles:
            return self.obs(), -1.0, True, False
        self.body.insert(0, head)
        reward = 0.0
        if eat:
            reward = 1.0
            self.score += 1
            self.hunger = 0
            self.food = None
            self._place_food()
            if self.food is None:                  # 整個場地都是蛇：贏了
                return self.obs(), reward, True, False
        else:
            self.body.pop()
        truncated = self.hunger >= HUNGER or self.steps >= MAX_STEPS
        return self.obs(), reward, False, truncated


# ---- policy 檔：CSV，每一列是某一層的一個神經元：layer, unit, bias, weights（空白隔開）
def save_policy(layers, path):
    """layers = [(W, b), ...]，W 形狀 (out, in)；隱藏層用 ReLU，最後一層輸出 4 個 Q 值"""
    with open(path, 'w', encoding='utf-8') as f:
        f.write('layer,unit,bias,weights\n')
        for k, (W, b) in enumerate(layers):
            for u in range(W.shape[0]):
                f.write(f'{k},{u},{float(b[u]):.9g},' + ' '.join(f'{float(w):.9g}' for w in W[u]) + '\n')


def load_policy(path):
    rows = {}
    with open(path, encoding='utf-8') as f:
        next(f)
        for line in f:
            k, u, b, w = line.rstrip('\n').split(',')
            rows.setdefault(int(k), []).append((int(u), float(b), np.array(w.split(), np.float64)))
    layers = []
    for k in sorted(rows):
        r = sorted(rows[k], key=lambda t: t[0])
        layers.append((np.stack([t[2] for t in r]), np.array([t[1] for t in r])))
    return layers


def act(layers, x):
    """前向計算（float64，跟網站一樣）；同分取編號小的動作"""
    h = np.asarray(x, np.float64)
    for k, (W, b) in enumerate(layers):
        h = W @ h + b
        if k < len(layers) - 1:
            h = np.maximum(h, 0)
    return int(np.argmax(h))


def evaluate(layers, rule=0, seeds=range(30)):
    """每個種子玩一局，回傳平均吃到幾顆（網站用隱藏的種子算同一件事）"""
    total = 0
    for sd in seeds:
        env = SnakeEnv(rule, sd)
        x = env.obs()
        while True:
            x, r, term, trunc = env.step(act(layers, x))
            if term or trunc:
                break
        total += env.score
    return total / len(seeds)
