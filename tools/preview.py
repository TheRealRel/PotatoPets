# Preview a baked pet statue: LOD mesh + diffuse (point-sampled like the game) + object-space normals (from the bake),
# sun from upper left plus sky fill. python3 preview.py outdir name out.png [lod] [size]
import sys, numpy as np
from PIL import Image
d, name, outp = sys.argv[1:4]
import os
CEN = list(map(float, os.environ.get("PCEN", "0,0.45,0").split(",")))
ZOOM = float(os.environ.get("PZOOM", "1"))
lod = sys.argv[4] if len(sys.argv) > 4 else '0'; S = int(sys.argv[5]) if len(sys.argv) > 5 else 400
z = np.load(f'{d}/{name}_lod.npz')
V, F, UV = (z['V0'], z['F0'].reshape(-1, 3), z['UV0']) if lod == '0' else (z['V1'], z['F1'], z['UV1'])
dif = np.asarray(Image.open(f'{d}/{name}_d.png').convert('RGB')).astype(float) / 255
osn = np.load(f'{d}/{name}_osn.npy').astype(float)
def srgb2lin(c): return c ** 2.2
def view(yaw, elev=12, sun=(-0.5, 0.8, 0.6)):
    a = np.radians(yaw); e = np.radians(elev)
    R1 = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    R2 = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    M = R2 @ R1
    P = (V - CEN) @ M.T
    sc = S * 0.95 * ZOOM
    xs = P[:, 0] * sc + S / 2; ys = -P[:, 1] * sc + S / 2; zs = P[:, 2]
    img = np.ones((S, S, 3)) * np.array([0.62, 0.66, 0.7]); zb = np.full((S, S), -1e9)
    L = np.array(sun, float); L /= np.linalg.norm(L)
    FN = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    for f in F[FN[:, 2] > 0]:
        x = xs[f]; y = ys[f]
        x0, x1 = int(max(0, np.floor(x.min()))), int(min(S - 1, np.ceil(x.max())))
        y0, y1 = int(max(0, np.floor(y.min()))), int(min(S - 1, np.ceil(y.max())))
        if x1 < x0 or y1 < y0: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
        dd = (y[1] - y[2]) * (x[0] - x[2]) + (x[2] - x[1]) * (y[0] - y[2])
        if abs(dd) < 1e-12: continue
        w0 = ((y[1] - y[2]) * (gx - x[2]) + (x[2] - x[1]) * (gy - y[2])) / dd
        w1 = ((y[2] - y[0]) * (gx - x[2]) + (x[0] - x[2]) * (gy - y[2])) / dd
        w2 = 1 - w0 - w1
        m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0)
        if not m.any(): continue
        zz = w0 * zs[f[0]] + w1 * zs[f[1]] + w2 * zs[f[2]]
        sub = zb[y0:y1 + 1, x0:x1 + 1]; upd = m & (zz > sub)
        if not upd.any(): continue
        sub[upd] = zz[upd]
        u = w0 * UV[f[0], 0] + w1 * UV[f[1], 0] + w2 * UV[f[2], 0]
        v = w0 * UV[f[0], 1] + w1 * UV[f[1], 1] + w2 * UV[f[2], 1]
        H, W, _ = dif.shape
        col = dif[np.clip(((1 - v) * H).astype(int), 0, H - 1), np.clip((u * W).astype(int), 0, W - 1)]
        H2, W2, _ = osn.shape
        n = osn[np.clip(((1 - v) * H2).astype(int), 0, H2 - 1), np.clip((u * W2).astype(int), 0, W2 - 1)]
        ndl = np.clip(n @ L, 0, 1); sky = 0.6 + 0.4 * n[..., 1]
        lin = srgb2lin(col) * (ndl[..., None] * np.array([1.0, 0.95, 0.85]) * 1.25 + sky[..., None] * np.array([0.35, 0.4, 0.5]))
        img[y0:y1 + 1, x0:x1 + 1][upd] = (np.clip(lin, 0, 1) ** (1 / 2.2))[upd]
    return Image.fromarray((img * 255).astype(np.uint8))
ims = [view(y, float(os.environ.get("PELEV", "12"))) for y in (0, 35, 90, 180, 270)]
W = Image.new('RGB', (S * len(ims), S)); [W.paste(im, (i * S, 0)) for i, im in enumerate(ims)]; W.save(outp)
