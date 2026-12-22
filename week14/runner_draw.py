# -*- coding: utf-8 -*-
"""把長腿賽跑畫成奶娃的樣子（跟網頁一樣的貼圖），給 Notebook 播動畫用。
用法：frames = render_run(policy, task, push)；圖檔放在 assets/（Notebook 會自動下載）"""
import math, os
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance
from runner_env import Runner, H_T, DIRECTION, PUSH_DIRS

W, H, S = 1040, 440, 150
GY = H - 92; LANE = 26; FOOT_BACK = 0.30
_IMG = {}


def img(name):
    if name not in _IMG:
        base = name.replace('_dk', '')
        im = Image.open(os.path.join('assets', base + ('.jpg' if base.startswith('bg_') else '.png'))).convert('RGBA')
        if name.endswith('_dk'):
            a = im.split()[3]; im = ImageEnhance.Brightness(im.convert('RGB')).enhance(0.82).convert('RGBA'); im.putalpha(a)
        _IMG[name] = im
    return _IMG[name]


def _font(size):
    import matplotlib
    try: return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), 'fonts', 'ttf', 'DejaVuSans-Bold.ttf'), size)
    except Exception: return ImageFont.load_default()


def paste_rot(cv, im, cx, cy, w, h, ang):
    """把圖縮成 w×h、轉 ang（弧度，畫布座標 y 向下、順時針為正），中心放在 (cx, cy)"""
    if w < 1 or h < 1: return
    r = im.resize((max(1, int(w)), max(1, int(h))), Image.BILINEAR).rotate(-math.degrees(ang), resample=Image.BICUBIC, expand=True)
    cv.paste(r, (int(cx - r.width / 2), int(cy - r.height / 2)), r)


def bone(cv, im, p1, p2, wpx=None, ext=0.12):
    dx, dy = p2[0] - p1[0], p2[1] - p1[1]; L = math.hypot(dx, dy); h = L * (1 + 2 * ext)
    w = wpx if wpx else h * im.width / im.height
    paste_rot(cv, im, (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2, w, h, math.atan2(dy, dx) - math.pi / 2)


def background(cv, task, cam):
    bg = img(['bg_stadium', 'bg_ice', 'bg_sunset'][task])
    h = int((GY + 6) / 0.8); w = int(h * bg.width / bg.height); b = bg.resize((w, h)); bf = b.transpose(Image.FLIP_LEFT_RIGHT)
    par = cam * 0.3
    for k in range(int(par // w) - 1, int((par + W) // w) + 2):
        cv.paste(b if k % 2 == 0 else bf, (int(k * w - par), 0))
    d = ImageDraw.Draw(cv)
    d.rectangle([0, GY, W, H], fill=(201, 87, 58) if task != 1 else (176, 214, 238))
    for y in (GY + 2, GY + 40, H - 8): d.line([0, y, W, y], fill=(255, 255, 255), width=3)
    f = _font(16)
    for m in range(int(cam // S) - 1, int((cam + W) // S) + 2):
        px = m * S - cam
        d.line([px, GY + 2, px, GY + (38 if m % 5 == 0 else 14)], fill=(255, 255, 255), width=2)
        if m % 5 == 0: d.text((px - 12, GY + 50), f'{abs(m)} m', fill=(255, 255, 255), font=f)


def draw_frame(st, task, act=None, mouse=None):
    """st：一個時刻的狀態（x, y, th, points）；act：6 個動作（顯示按鍵）；mouse：('fly'|'hit', x, y, ang, flip)"""
    cam = st['x'] * S - W * (0.62 if task == 2 else 0.38)
    cv = Image.new('RGBA', (W, H)); background(cv, task, cam)
    P = lambda x, y: (x * S - cam, GY + LANE - y * S)
    d = ImageDraw.Draw(cv, 'RGBA')
    sx = st['x'] * S - cam; sh = Image.new('RGBA', (W, H)); ImageDraw.Draw(sh).ellipse([sx - 64, GY + LANE - 6, sx + 64, GY + LANE + 12], fill=(0, 0, 0, 46)); cv.alpha_composite(sh)
    hx, hy, legs = st['hx'], st['hy'], st['legs']
    for L, near in ((legs[1], False), (legs[0], True)):
        F = '' if near else '_dk'
        hl, tp = P(*L['heel']), P(*L['toe']); fl = math.hypot(tp[0] - hl[0], tp[1] - hl[1])
        foot = img('user_foot' + F); fw = fl * 1.55; fh = fw * foot.height / foot.width; ang = math.atan2(tp[1] - hl[1], tp[0] - hl[0])
        ox, oy = -fw * FOOT_BACK + fw / 2, -fh * 0.8 + fh / 2
        mx, my = (hl[0] + tp[0]) / 2, (hl[1] + tp[1]) / 2
        paste_rot(cv, foot, mx + ox * math.cos(ang) - oy * math.sin(ang), my + ox * math.sin(ang) + oy * math.cos(ang), fw, fh, ang)
        bone(cv, img('user_shin' + F), P(*L['k']), P(*L['a']), 30, 0.12)
        k = P(*L['k']); c = (221, 164, 67) if near else (181, 134, 55)
        ImageDraw.Draw(cv).ellipse([k[0] - 10.5, k[1] - 10.5, k[0] + 10.5, k[1] + 10.5], fill=c)
        bone(cv, img('user_thigh' + F), P(hx, hy), k, 38, 0.14)
    ux, uy = -math.sin(st['th']), math.cos(st['th'])
    hip = (hx - 0.16 * ux, hy - 0.16 * uy); top = (st['x'] + (H_T + 0.62) * ux, st['y'] + (H_T + 0.62) * uy)
    bone(cv, img('user_body'), P(*top), P(*hip), None, 0.0)
    if mouse:
        kind, mxw, myw, ang, flip = mouse
        im = img('naishu_fly' if kind == 'fly' else 'naishu_hit')
        if flip: im = im.transpose(Image.FLIP_LEFT_RIGHT)
        h = 88 if kind == 'fly' else 121; paste_rot(cv, im, *P(mxw, myw), h * im.width / im.height, h, ang)
    ov = Image.new('RGBA', (W, H)); d = ImageDraw.Draw(ov); f = _font(24)
    d.rounded_rectangle([14, 14, 300, 58], 12, fill=(255, 255, 255, 230))
    d.text((28, 22), f"{st['x'] * DIRECTION[task]:5.1f} m   {st['t'] * 0.02:4.1f} s", fill=(27, 36, 48), font=f)
    if act is not None:   # AI 的動作換成按鍵（亮度＝差多少）
        hip_, knee = (act[0] - act[3]) / 1.6, (act[1] - act[4]) / 1.6
        keys = {'A': max(hip_, 0), 'S': max(-hip_, 0), 'K': max(knee, 0), 'L': max(-knee, 0)}
        x0 = W - 4 * 50 - 16; d.rounded_rectangle([x0 - 8, H - 70, x0 + 4 * 50 + 4, H - 8], 10, fill=(14, 14, 13, 200))
        for i, (kk, v) in enumerate(keys.items()):
            v = min(v, 1); x = x0 + i * 50
            d.rounded_rectangle([x, H - 60, x + 42, H - 18], 8, fill=(int(32 + 199 * v), int(32 + 154 * v), int(30 + 95 * v)))
            d.text((x + 13, H - 53), kk, fill=(26, 20, 8) if v > 0.5 else (237, 232, 224), font=f)
    cv.alpha_composite(ov); return cv.convert('RGB')


def render_run(policy, task=0, steps=400, push=False, seed=7, every=2, out_w=624):
    """跑一局，回傳 PIL 影格清單"""
    import torch
    e = Runner(1, task, seed=seed, push=push); o = e.obs(); frames = []; last = None
    for t in range(steps):
        with torch.no_grad(): a = policy(torch.from_numpy(o)).numpy()
        nh = int(e.next_hit[0]); ndir = int(e.next_dir[0])
        o, r, f, tr = e.step(a)
        if push and int(e.next_hit[0]) != nh: last = (t, ndir, float(e.x[0] - math.sin(e.th[0]) * 0.15), float(e.y[0] + math.cos(e.th[0]) * 0.15))
        if t % every == 0:
            hx, hy, legs = e.points()
            st = dict(x=float(e.x[0]), y=float(e.y[0]), th=float(e.th[0]), t=t + 1, hx=float(hx[0]), hy=float(hy[0]),
                      legs=[{k: (float(L[k][0][0]), float(L[k][1][0])) for k in ('k', 'a', 'heel', 'toe')} for L in legs])
            mouse = None
            k = int(e.next_hit[0]) - (t + 1)
            if push and 0 <= k <= 30:                      # 奶鼠飛過來
                dx, dy = PUSH_DIRS[int(e.next_dir[0])]; bx = st['x'] - math.sin(st['th']) * 0.15; by = st['y'] + math.cos(st['th']) * 0.15
                flip = dx < 0; mouse = ('fly', bx - dx * (0.1 * k + 0.3), by - dy * (0.1 * k + 0.3), (math.atan2(dy, -dx) if flip else math.atan2(-dy, dx)), flip)
            elif last and t - last[0] < 40:                 # 撞到後彈開
                j = t - last[0]; dx, dy = PUSH_DIRS[last[1]]; tt = j * 0.02
                mouse = ('hit', last[2] - dx * (0.45 + 3.5 * tt), last[3] - dy * 0.45 + 2.2 * tt - 4.9 * tt * tt, j * 0.3 * (-1 if dx < 0 else 1), dx < 0)
            fr = draw_frame(st, task, a[0], mouse)
            frames.append(fr.resize((out_w, int(out_w * H / W)), Image.LANCZOS))
        if f[0] or tr[0]: break
    for _ in range(12): frames.append(frames[-1])     # 結尾停一下
    return frames
