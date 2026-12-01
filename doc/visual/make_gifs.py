"""GIF backup of the 2MM baseline animations (same steps as doc/visual/2mm_anim.js).

usage: python3 make_gifs.py OUT_DIR
Writes OUT_DIR/2mm_baseline_{6..12}.gif and OUT_DIR/2mm_reg_4x3.gif. Keep the step logic in sync with 2mm_anim.js.
"""
import os
import sys

import matplotlib
from PIL import Image, ImageDraw, ImageFont

N = 8
COL = {0: "#ecebe6", 1: "#5dcaa5", 2: "#ef9f27", 5: "#fac775", 6: "#97c459"}
GRID = "#b4b2a9"
OUTER = "#d85a30"
TEXT = "#2c2c2a"
MUTED = "#5f5e5a"
LEG = [(1, "read"), (2, "write"), (5, "partial"), (6, "complete")]
SCALE = 1.5
W = 680


def R(M, r, c, h, w):
    return (M, r, c, h, w)


def gen(bid):
    S = []

    def ev():
        return {"read": [], "write": [], "add": [], "box": []}

    if bid == 6:
        mats, outs = ["A", "B", "temp"], ["temp"]
        for ib in range(0, N, 4):
            for kb in range(0, N, 4):
                e = ev()
                e["read"] += [R("A", ib, kb, 4, 4), R("B", kb, 0, 4, N)]
                e["write"].append(R("temp", ib, 0, 4, N)); e["add"].append(R("temp", ib, 0, 4, N) + (4,))
                S.append(e)
    if bid == 7:
        mats, outs = ["A", "B", "temp"], ["temp"]
        for i in range(N):
            for k in range(0, N, 4):
                e = ev()
                e["read"] += [R("A", i, k, 1, 4), R("B", k, 0, 4, N)]
                e["write"].append(R("temp", i, 0, 1, N)); e["add"].append(R("temp", i, 0, 1, N) + (4,))
                S.append(e)
    if bid == 8:
        mats, outs = ["A", "B", "temp"], ["temp"]
        for ib in range(0, N, 4):
            for kb in range(0, N, 4):
                for r in range(ib, ib + 4, 2):
                    for k in range(kb, kb + 4, 2):
                        for j in range(0, N, 2):
                            e = ev()
                            e["read"] += [R("A", r, k, 2, 2), R("B", k, j, 2, 2)]
                            e["write"].append(R("temp", r, j, 2, 2)); e["add"].append(R("temp", r, j, 2, 2) + (2,))
                            e["box"] += [R("A", ib, kb, 4, 4), R("B", kb, 0, 4, N), R("temp", ib, 0, 4, N)]
                            S.append(e)
    if bid == 9:
        mats, outs = ["A", "Bᵀ", "temp", "C", "D"], ["temp", "D"]
        for r in range(0, N, 2):
            for j in range(0, N, 2):
                e = ev()
                e["read"] += [R("A", r, 0, 2, N), R("Bᵀ", j, 0, 2, N)]
                e["write"].append(R("temp", r, j, 2, 2)); e["add"].append(R("temp", r, j, 2, 2) + (N,))
                S.append(e)
                e = ev()
                e["read"] += [R("temp", r, j, 2, 2), R("C", j, 0, 2, N)]
                e["write"].append(R("D", r, 0, 2, N)); e["add"].append(R("D", r, 0, 2, N) + (2,))
                S.append(e)
    if bid == 10:
        mats, outs = ["A", "Bᵀ", "temp", "Cᵀ", "D"], ["temp", "D"]
        for ib in range(0, N, 4):
            for jb in range(0, N, 4):
                bx = [R("A", ib, 0, 4, N), R("Bᵀ", jb, 0, 4, N), R("temp", ib, jb, 4, 4),
                      R("Cᵀ", 0, jb, N, 4), R("D", ib, 0, 4, N)]
                for r in range(ib, ib + 4, 2):
                    for jt in range(jb, jb + 4, 2):
                        e = ev()
                        e["read"] += [R("A", r, 0, 2, N), R("Bᵀ", jt, 0, 2, N)]
                        e["write"].append(R("temp", r, jt, 2, 2)); e["add"].append(R("temp", r, jt, 2, 2) + (N,))
                        e["box"] += bx
                        S.append(e)
                for r in range(ib, ib + 4, 2):
                    for jj in range(0, N, 2):
                        e = ev()
                        e["read"] += [R("temp", r, jb, 2, 4), R("Cᵀ", jj, jb, 2, 4)]
                        e["write"].append(R("D", r, jj, 2, 2)); e["add"].append(R("D", r, jj, 2, 2) + (4,))
                        e["box"] += bx
                        S.append(e)
    if bid in (11, 12):
        t = bid == 12
        Bn, Cn = ("Bᵀ", "Cᵀ") if t else ("B", "C")
        mats, outs = ["A", Bn, "temp", Cn, "D"], ["temp", "D"]
        MC = NC = 4

        def cols(M, j, w):
            return R(M, j, 0, w, N) if t else R(M, 0, j, N, w)

        for i0 in range(0, N, MC):
            for jb in range(0, N, NC):
                for r in range(i0, i0 + MC, 2):
                    for j in range(jb, jb + NC, 2):
                        e = ev()
                        e["read"] += [R("A", r, 0, 2, N), cols(Bn, j, 2)]
                        e["write"].append(R("temp", r, j, 2, 2)); e["add"].append(R("temp", r, j, 2, 2) + (N,))
                        e["box"] += [R("A", i0, 0, MC, N), cols(Bn, jb, NC), R("temp", i0, jb, MC, NC)]
                        S.append(e)
            for jb in range(0, N, NC):
                for r in range(i0, i0 + MC, 2):
                    for j in range(jb, jb + NC, 2):
                        e = ev()
                        e["read"] += [R("temp", r, 0, 2, N), cols(Cn, j, 2)]
                        e["write"].append(R("D", r, j, 2, 2)); e["add"].append(R("D", r, j, 2, 2) + (N,))
                        e["box"] += [R("temp", i0, 0, MC, N), cols(Cn, jb, NC), R("D", i0, jb, MC, NC)]
                        S.append(e)

    cnt = {m: [0] * (N * N) for m in outs}
    snaps = []
    for e in S:
        for M, r, c, h, w, v in e["add"]:
            for i in range(r, r + h):
                for j in range(c, c + w):
                    cnt[M][i * N + j] += v
        s = {}
        for m in mats:
            s[m] = [0] * (N * N)
            if m in cnt:
                s[m] = [0 if v == 0 else (6 if v >= N else 5) for v in cnt[m]]
        for key, st in (("read", 1), ("write", 2)):
            for M, r, c, h, w in e[key]:
                for i in range(r, r + h):
                    for j in range(c, c + w):
                        s[M][i * N + j] = st
        snaps.append((s, e["box"]))
    return mats, snaps


def font(size):
    path = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf")
    return ImageFont.truetype(path, size)


def dashed_rect(d, x0, y0, x1, y1, color, width, dash=6, gap=4.5):
    def seg(xa, ya, xb, yb):
        length = abs(xb - xa) + abs(yb - ya)
        pos = 0.0
        while pos < length:
            end = min(pos + dash, length)
            fa, fb = pos / length, end / length
            d.line([(xa + (xb - xa) * fa, ya + (yb - ya) * fa),
                    (xa + (xb - xa) * fb, ya + (yb - ya) * fb)], fill=color, width=width)
            pos += dash + gap
    seg(x0, y0, x1, y0); seg(x1, y0, x1, y1); seg(x1, y1, x0, y1); seg(x0, y1, x0, y0)


def render(mats, snap, k, total, f_label, f_small, f_op):
    s, boxes = snap
    five = len(mats) == 5
    cs = (14 if five else 22) * SCALE
    mw = cs * N
    opw = (28 if five else 56) * SCALE
    ops = ["×", "→", "×", "→"] if five else ["×", "→"]
    width = W * SCALE
    tot = len(mats) * mw + len(ops) * opw
    x0 = (width - tot) / 2
    y0 = 30 * SCALE
    leg_y = y0 + mw + 16 * SCALE
    height = int(leg_y + 22 * SCALE)
    img = Image.new("RGB", (int(width), height), "white")
    d = ImageDraw.Draw(img)
    X = {}
    for mi, m in enumerate(mats):
        x = x0 + mi * (mw + opw)
        X[m] = x
        base, sup = (m[:-1], "T") if m.endswith("ᵀ") else (m, "")
        bw = d.textlength(base, font=f_label)
        sw = d.textlength(sup, font=f_small) if sup else 0
        tx = x + mw / 2 - (bw + sw) / 2
        d.text((tx, 6 * SCALE), base, fill=TEXT, font=f_label)
        if sup:
            d.text((tx + bw + 1, 3 * SCALE), sup, fill=TEXT, font=f_small)
        for i in range(N):
            for j in range(N):
                d.rectangle([x + j * cs, y0 + i * cs, x + (j + 1) * cs, y0 + (i + 1) * cs],
                            fill=COL[s[m][i * N + j]], outline=GRID, width=1)
        if mi < len(ops):
            d.text((x + mw + opw / 2, y0 + mw / 2), ops[mi], fill=MUTED, font=f_op, anchor="mm")
    for M, r, c, h, w in boxes:
        dashed_rect(d, X[M] + c * cs, y0 + r * cs, X[M] + (c + w) * cs, y0 + (r + h) * cs,
                    OUTER, int(2 * SCALE))
    lx = x0
    sq = 12 * SCALE
    for st, name in LEG:
        d.rectangle([lx, leg_y, lx + sq, leg_y + sq], fill=COL[st])
        d.text((lx + sq + 6, leg_y + sq / 2), name, fill=MUTED, font=f_small, anchor="lm")
        lx += sq + 12 + d.textlength(name, font=f_small) + 14 * SCALE
    dashed_rect(d, lx, leg_y, lx + sq, leg_y + sq, OUTER, int(2 * SCALE), dash=4, gap=3)
    d.text((lx + sq + 6, leg_y + sq / 2), "outer block", fill=MUTED, font=f_small, anchor="lm")
    d.text((x0 + tot, leg_y + sq / 2), f"{k + 1} / {total}", fill=MUTED, font=f_small, anchor="rm")
    return img


def gen_reg():
    """4x3 micro kernel of Baseline 12, one k step (same steps as genReg in 2mm_anim.js)."""
    A = [[r + 1 + l for l in range(4)] for r in range(4)]
    B = [[(j + l) % 3 + 1 for l in range(4)] for j in range(3)]
    acc = [f"s{r}{j}" for r in range(4) for j in range(3)]
    regs = ["y", "x0", "x1", "x2"] + acc
    val = {n: None for n in regs}
    snaps = []

    def snap(rd, wr, mem):
        snaps.append(({n: (list(x) if x is not None else None) for n, x in val.items()}, rd, wr, mem))

    for n in acc:
        val[n] = [0] * 4
    snap([], acc, [])
    for j in range(3):
        val[f"x{j}"] = list(B[j])
    snap([], ["x0", "x1", "x2"], [("B", 0), ("B", 1), ("B", 2)])
    for r in range(4):
        val["y"] = list(A[r])
        snap([], ["y"], [("A", r)])
        for j in range(3):
            n, x = f"s{r}{j}", val[f"x{j}"]
            val[n] = [s + val["y"][l] * x[l] for l, s in enumerate(val[n])]
            snap(["y", f"x{j}"], [n], [])
    return A, B, regs, snaps


def render_reg(A, B, regs, snap, k, total, f_label, f_small, f_val):
    v, rd, wr, mem = snap
    S = SCALE
    cs, lw, nw, gap = 22 * S, 26 * S, 40 * S, 18 * S
    rw = nw + 4 * lw
    width = W * S
    rx0 = (width - (4 * rw + 3 * gap)) / 2
    my, ry, rgap = 26 * S, 136 * S, 12 * S
    ax = (width - (8 * cs + 80 * S)) / 2
    bx = ax + 4 * cs + 80 * S
    pos = {"y": (0, 0), "x0": (0, 1), "x1": (0, 2), "x2": (0, 3)}
    for r in range(4):
        for j in range(3):
            pos[f"s{r}{j}"] = (r + 1, j + 1)
    leg_y = ry + 5 * cs + 4 * rgap + 16 * S
    height = int(leg_y + 22 * S)
    img = Image.new("RGB", (int(width), height), "white")
    d = ImageDraw.Draw(img)
    f_sup = f_val.font_variant(size=int(9 * S))

    def cell(st, x, y, w, t):
        d.rectangle([x, y, x + w, y + cs], fill=COL[st], outline=GRID, width=1)
        if t is not None:
            d.text((x + w / 2, y + cs / 2), str(t), fill=TEXT, font=f_val, anchor="mm")

    for key, M, x in (("A", A, ax), ("B", B, bx)):
        cx = x + 2 * cs
        if key == "A":
            d.text((cx, 6 * S), "A", fill=TEXT, font=f_label, anchor="mt")
        else:
            bw, sw = d.textlength("B", font=f_label), d.textlength("T", font=f_small)
            tx = cx - (bw + sw) / 2
            d.text((tx, 6 * S), "B", fill=TEXT, font=f_label)
            d.text((tx + bw + 1, 3 * S), "T", fill=TEXT, font=f_small)
        for i, row in enumerate(M):
            on = (key, i) in mem
            for l, t in enumerate(row):
                cell(1 if on else 0, x + l * cs, my + i * cs, cs, t)
    for n in regs:
        pr, pc = pos[n]
        x, y = rx0 + pc * (rw + gap), ry + pr * (cs + rgap)
        st = 2 if n in wr else (1 if n in rd else 0)
        rx = x + nw - 6 * S
        if n == "y":
            d.text((rx, y + cs / 2), "A", fill=MUTED, font=f_val, anchor="rm")
        elif n[0] == "x":
            # "B" + superscript T + "j"
            tail = n[1:]
            tw, sw = d.textlength(tail, font=f_val), d.textlength("T", font=f_sup)
            d.text((rx - tw, y + cs / 2), tail, fill=MUTED, font=f_val, anchor="lm")
            d.text((rx - tw - sw, y + cs / 2 - 4 * S), "T", fill=MUTED, font=f_sup, anchor="lm")
            d.text((rx - tw - sw - 1, y + cs / 2), "B", fill=MUTED, font=f_val, anchor="rm")
        else:
            d.text((rx, y + cs / 2), n, fill=MUTED, font=f_val, anchor="rm")
        for l in range(4):
            cell(st, x + nw + l * lw, y, lw, v[n][l] if v[n] is not None else None)
    lx, sq = rx0, 12 * S
    for st, name in ((1, "read"), (2, "write")):
        d.rectangle([lx, leg_y, lx + sq, leg_y + sq], fill=COL[st])
        d.text((lx + sq + 6, leg_y + sq / 2), name, fill=MUTED, font=f_small, anchor="lm")
        lx += sq + 12 + d.textlength(name, font=f_small) + 14 * S
    d.text((rx0 + 4 * rw + 3 * gap, leg_y + sq / 2), f"{k + 1} / {total}", fill=MUTED, font=f_small, anchor="rm")
    return img


def main():
    # usage: make_gifs.py OUT_DIR [all|baselines|reg]
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gifs")
    only = sys.argv[2] if len(sys.argv) > 2 else "all"
    os.makedirs(out, exist_ok=True)
    f_label, f_small, f_op = font(int(14 * SCALE)), font(int(12 * SCALE)), font(int(16 * SCALE))
    if only in ("all", "reg"):
        f_val = ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSansMono.ttf"),
                                   int(12 * SCALE))
        A, B, regs, snaps = gen_reg()
        frames = [render_reg(A, B, regs, sn, k, len(snaps), f_label, f_small, f_val) for k, sn in enumerate(snaps)]
        frames = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
        durations = [700] * (len(frames) - 1) + [2000]
        path = os.path.join(out, "2mm_reg_4x3.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
        print(f"{path}: {len(frames)} frames, {os.path.getsize(path) // 1024} KB", flush=True)
    for bid in (range(6, 13) if only in ("all", "baselines") else []):
        mats, snaps = gen(bid)
        frames = [render(mats, sn, k, len(snaps), f_label, f_small, f_op) for k, sn in enumerate(snaps)]
        frames = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
        durations = [450] * (len(frames) - 1) + [2000]
        path = os.path.join(out, f"2mm_baseline_{bid}.gif")
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations, loop=0, optimize=True)
        print(f"{path}: {len(frames)} frames, {os.path.getsize(path) // 1024} KB", flush=True)


if __name__ == "__main__":
    main()
