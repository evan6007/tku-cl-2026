# -*- coding: utf-8 -*-
"""長腿賽跑抗撞比賽的計分（參考版，網站用同樣的規則）
用法：python score_runner.py runner_policy.csv [局數] [種子]
規則：往前跑、冰面往前跑、倒退跑三個場地，全程奶鼠干擾（push=True），每個場地各跑 N 局（預設 30）。
  每局跑到跌倒（軀幹高度 < 0.6 或傾斜 > 1.0）或 1000 步（20 秒）為止，記錄往目標方向跑了幾公尺。
  每個場地取平均（往錯的方向算 0），分數＝三個場地的平均（公尺）。
  動作不加雜訊：策略輸出直接夾在 −1～1。
policy.csv：第一行 #hidden=tanh|relu out=clip|tanh；之後 layer,unit,bias,weights。
  第一層輸入 21 個（看不到奶鼠）或 26 個（看得到奶鼠，runner_env 的 see=True）。"""
import sys, numpy as np
import runner_env as R


def load_policy(path):
    hidden, out, L = 'tanh', 'clip', {}
    for ln in open(path, encoding='utf-8').read().strip().splitlines():
        if ln.startswith('#'):
            for kv in ln[1:].split():
                k, _, v = kv.partition('=')
                if k == 'hidden': hidden = v
                if k == 'out': out = v
            continue
        if ln.startswith('layer'): continue
        li, u, b, w = ln.split(',')
        L.setdefault(int(li), []).append((float(b), np.array(w.split(), float)))
    layers = [(np.stack([w for b, w in L[k]]), np.array([b for b, w in L[k]])) for k in sorted(L)]
    n_in = layers[0][0].shape[1]
    assert n_in in (21, 26), f'第一層輸入要 21 或 26 個，這個檔是 {n_in}'
    assert layers[-1][0].shape[0] >= 6, '最後一層至少要 6 個輸出'

    def act(o):
        h = o[:, :n_in]
        for k, (W, b) in enumerate(layers):
            h = h @ W.T + b
            if k < len(layers) - 1: h = np.maximum(h, 0) if hidden == 'relu' else np.tanh(h)
        h = h[:, :6]
        return np.tanh(h) if out == 'tanh' else np.clip(h, -1, 1)
    return act, n_in == 26


def score(path, n=30, seed=20270105):
    act, see = load_policy(path); res = []
    for task in range(3):
        e = R.Runner(n, task, seed=seed + task, push=True, see=True)    # 觀測一律給 26 個，21 個的策略只讀前 21 個
        o = e.obs(); done = np.zeros(n, bool); dist = np.zeros(n)
        for t in range(R.MAX_STEPS):
            o, r, f, tr = e.step(act(o)); dist = np.where(done, dist, e.x); done |= f | tr
            if done.all(): break
        res.append(max(0.0, float(dist.mean()) * R.DIRECTION[task]))
    return sum(res) / 3, res, see


if __name__ == '__main__':
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 30
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 20270105
    s, res, see = score(sys.argv[1], n, seed)
    print(f'{"看得到" if see else "看不到"}奶鼠｜往前 {res[0]:.1f} m、冰面 {res[1]:.1f} m、倒退 {res[2]:.1f} m → 分數 {s:.1f}')
