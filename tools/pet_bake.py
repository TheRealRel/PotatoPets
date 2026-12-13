# Meshy pet glb -> PotatoPets statue: low-poly PTM1 mesh (+ LOD1), baked tangent normal map (carving from the
# hi-res model) and a stone diffuse: the game's rock_med (the vanilla corgi statue's texture) projected at the
# corgi's density (~51 px/m) and tinted per pet.
# python3 pet_bake.py in.glb outdir name height faces lod1faces difsize nrmsize tintmode [yaw]
#   tintmode: plain | pet (from the model's colour texture) | r,g,b (one colour multiplier)
import sys, os, struct, numpy as np, trimesh, pymeshlab, xatlas
from PIL import Image
from scipy.spatial import cKDTree
from scipy import ndimage
src, out, name = sys.argv[1:4]
H = float(sys.argv[4]); NF = int(sys.argv[5]); NF1 = int(sys.argv[6]); DS = int(sys.argv[7]); NS_ = int(sys.argv[8])
TINT = sys.argv[9]; yaw = float(sys.argv[10]) if len(sys.argv) > 10 else 0.0
HERE = os.path.dirname(os.path.abspath(__file__))
ROCK = np.asarray(Image.open(os.environ.get('ROCK', '/tmp/petsw/rock_med.png')).convert('RGB')).astype(np.float32) / 255
ROCK_PX_PER_M = 51.5  # vanilla StatueCorgi: rock_med 256 px over its UVs

# Raw glTF arrays, so the model's own normal map (its fine carving: eyes, nose, fur) can be baked in too.
sys.path.insert(0, HERE)
from gltf_raw import load as gload
V, VN, TG, UV, F, SRCN = gload(src)
tex = None
_tm = list(trimesh.load(src).geometry.values())[0].visual.material
if getattr(_tm, 'baseColorTexture', None) is not None:
    tex = np.asarray(_tm.baseColorTexture.convert('RGB')).astype(np.float32) / 255
if TG is None:
    # tangents from the UVs (per face, summed per vertex)
    e1 = V[F[:, 1]] - V[F[:, 0]]; e2 = V[F[:, 2]] - V[F[:, 0]]
    d1 = UV[F[:, 1]] - UV[F[:, 0]]; d2 = UV[F[:, 2]] - UV[F[:, 0]]
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(np.abs(r) < 1e-12, 1e-12, r)
    ft = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]; fb = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / r[:, None]
    t3 = np.zeros_like(V); b3 = np.zeros_like(V)
    for k in range(3): np.add.at(t3, F[:, k], ft); np.add.at(b3, F[:, k], fb)
    t3 -= VN * (t3 * VN).sum(1, keepdims=True); t3 /= np.linalg.norm(t3, axis=1, keepdims=True) + 1e-12
    w = np.sign((np.cross(VN, t3) * b3).sum(1)); w[w == 0] = 1
    TG = np.c_[t3, w]
VB = np.cross(VN, TG[:, :3]) * TG[:, 3:4]; VT = TG[:, :3].copy()
VT[:, 0] *= -1; VB[:, 0] *= -1
USE_SRCN = SRCN is not None and os.environ.get('SRCN', '1') == '1'
print('model normal map', None if SRCN is None else SRCN.shape, 'used', USE_SRCN)
# glTF -> Unity: mirror x, reverse winding
V[:, 0] *= -1; VN[:, 0] *= -1; F = F[:, ::-1].copy()
a = np.radians(yaw); R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
V = V @ R.T; VN = VN @ R.T; VT = VT @ R.T; VB = VB @ R.T
lo, hi = V.min(0), V.max(0); sc = H / (hi[1] - lo[1])
V = (V - [(lo[0] + hi[0]) / 2, lo[1], (lo[2] + hi[2]) / 2]) * sc
print('hi-res', len(V), len(F), 'size', V.max(0) - V.min(0))
# Floating bits (loose fur shards in the Meshy model) show as specks: drop parts under MINPART faces (claws are 24+).
MINPART = int(os.environ.get('MINPART', '10'))
_m = trimesh.Trimesh(V, F, process=False); _m.merge_vertices(merge_tex=True, merge_norm=True)  # seams split the glTF
_cc = trimesh.graph.connected_components(_m.face_adjacency, min_len=1)
_keep = np.zeros(len(F), bool)
for c in _cc:
    if len(c) >= MINPART: _keep[c] = True
if (~_keep).any():
    F = F[_keep]; print('dropped', (~_keep).sum(), 'faces in', sum(1 for c in _cc if len(c) < MINPART), 'loose bits')

# decimate (LOD0), unwrap, then LOD1 decimated from LOD0 keeping its UVs
ms = pymeshlab.MeshSet(); ms.add_mesh(pymeshlab.Mesh(vertex_matrix=V, face_matrix=F.astype(np.int32)))
ms.apply_filter('meshing_merge_close_vertices')
if len(F) > NF:
    ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=NF, preserveboundary=True,
                    preservenormal=True, planarquadric=True, qualitythr=0.5, preservetopology=True)
REMESH = float(os.environ.get('REMESH', '0'))
if REMESH > 0:
    # Even triangles (no slivers: a sliver gets almost no texels, so its colour and normal come from a neighbour in
    # the atlas and show as a speck), REMESH metres per edge.
    ms.apply_filter('meshing_isotropic_explicit_remeshing', iterations=6, targetlen=pymeshlab.PureValue(REMESH), featuredeg=60)
    ms.apply_filter('meshing_decimation_quadric_edge_collapse', targetfacenum=NF, preserveboundary=True,
                    preservenormal=True, planarquadric=True, qualitythr=1.0, preservetopology=True)
    print('remeshed, then back to', ms.current_mesh().face_number())
ms.apply_filter('meshing_remove_unreferenced_vertices')
ms.apply_filter('meshing_repair_non_manifold_edges')
ms.apply_filter('meshing_repair_non_manifold_vertices')
ms.apply_filter('meshing_close_holes', maxholesize=60)
lm = ms.current_mesh(); LV = lm.vertex_matrix().copy(); LF = lm.face_matrix()
# Spikes (thin fur shards left by the decimation catch the light as specks): a vertex whose faces meet in a sharp
# point (face angles there summing under SPIKE degrees; flat = 360) is pulled back to its neighbours' middle.
SPIKE = float(os.environ.get('SPIKE', '0'))
if SPIKE > 0:
    for it in range(4):
        _t = trimesh.Trimesh(LV, LF, process=False)
        asum = np.zeros(len(LV)); np.add.at(asum, LF.reshape(-1), np.degrees(_t.face_angles).reshape(-1))
        sharp = np.where(asum < SPIKE)[0]
        nbs = _t.vertex_neighbors
        for i in sharp:
            if len(nbs[i]) >= 2: LV[i] = LV[nbs[i]].mean(0)
        print('despike pass', it, 'moved', len(sharp))
        if not len(sharp): break
_t = trimesh.Trimesh(LV, LF, process=False)
if not _t.is_watertight:
    trimesh.repair.fill_holes(_t); LV = np.array(_t.vertices); LF = np.array(_t.faces)
_t = trimesh.Trimesh(LV, LF, process=False); print('LOD0 watertight', _t.is_watertight)
print('LOD0', len(LV), len(LF))
LN = np.array(trimesh.Trimesh(LV, LF, process=False).vertex_normals)
_po = xatlas.PackOptions(); _po.padding = 2; _po.resolution = 256
_at = xatlas.Atlas(); _at.add_mesh(LV, LF); _at.generate(pack_options=_po); vmap, IDX, AUV = _at[0]
PV = LV[vmap]; PN = LN[vmap]
print('atlas verts', len(PV))

# hi-res samples: position, normal, pet colour
A = V[F[:, 0]]; B = V[F[:, 1]]; C = V[F[:, 2]]
area = np.linalg.norm(np.cross(B - A, C - A), axis=1) / 2
NSMP = 6000000
rng = np.random.default_rng(1)
fi = rng.choice(len(F), NSMP, p=area / area.sum())
r = rng.random((NSMP, 2)).astype(np.float32); k = r.sum(1) > 1; r[k] = 1 - r[k]
w0 = 1 - r[:, 0] - r[:, 1]
P = (A[fi] * w0[:, None] + B[fi] * r[:, :1] + C[fi] * r[:, 1:]).astype(np.float32)
def interp(A): return A[F[fi, 0]] * w0[:, None] + A[F[fi, 1]] * r[:, :1] + A[F[fi, 2]] * r[:, 1:]
N = interp(VN); N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
NG = N.copy()  # shape only (for telling the two sides of thin parts apart)
U = interp(UV)  # glTF UVs: row = v * height
if USE_SRCN:
    sh_, sw_ = SRCN.shape[:2]
    sn = SRCN[np.clip((U[:, 1] % 1) * sh_, 0, sh_ - 1).astype(int), np.clip((U[:, 0] % 1) * sw_, 0, sw_ - 1).astype(int)]
    NS0 = interp(VT) * sn[:, :1] + interp(VB) * sn[:, 1:2] + N * sn[:, 2:3]
    NS0 /= np.linalg.norm(NS0, axis=1, keepdims=True) + 1e-12
    if os.environ.get('SRCNFACE') and os.environ.get('FACE'):
        # the model's own fine detail only on the face (eyes, nose); the body keeps the plain carved shape
        fx_, fy_, fz_, fr_ = map(float, os.environ['FACE'].split(','))
        wf = np.clip(1 - (np.linalg.norm(P - [fx_, fy_, fz_], axis=1) - fr_) / (0.5 * fr_), 0, 1)[:, None]
        NS0 = N * (1 - wf) + NS0 * wf; NS0 /= np.linalg.norm(NS0, axis=1, keepdims=True) + 1e-12
    N = NS0; del NS0
    del sn
col = None
if tex is not None:
    th, tw = tex.shape[:2]
    col = tex[np.clip((U[:, 1] % 1) * th, 0, th - 1).astype(int), np.clip((U[:, 0] % 1) * tw, 0, tw - 1).astype(int)]
del U
tree = cKDTree(P)

def raster(TS):
    pos = np.zeros((TS, TS, 3), np.float32); nrm = np.zeros_like(pos); tan = np.zeros_like(pos); bit = np.zeros_like(pos)
    mask = np.zeros((TS, TS), bool)
    # Pass 0: texels whose centre is inside a triangle. Pass 1: texels up to GROW px outside any triangle, from the
    # nearest point of the triangle, so thin triangles that cover no texel centre still get their own texels
    # (otherwise they show a neighbour's colour and normal: specks).
    for ps in (0, 1):
        for t in IDX:
            uv = AUV[t] * TS; p = PV[t]; n = PN[t]
            g = 1 if ps else 0
            x0, y0 = np.floor(uv.min(0)).astype(int) - g; x1, y1 = np.ceil(uv.max(0)).astype(int) + g
            x0 = max(x0, 0); y0 = max(y0, 0); x1 = min(x1, TS - 1); y1 = min(y1, TS - 1)
            if x1 < x0 or y1 < y0: continue
            X, Y = np.meshgrid(np.arange(x0, x1 + 1) + .5, np.arange(y0, y1 + 1) + .5)
            (ax, ay), (bx, by), (cx, cy) = uv
            den = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(den) < 1e-12: continue
            l0 = ((by - cy) * (X - cx) + (cx - bx) * (Y - cy)) / den; l1 = ((cy - ay) * (X - cx) + (ax - cx) * (Y - cy)) / den; l2 = 1 - l0 - l1
            if ps == 0:
                ins = (l0 >= -1e-3) & (l1 >= -1e-3) & (l2 >= -1e-3)
            else:
                A2 = abs(den)
                h = [A2 / max(np.hypot(bx - cx, by - cy), 1e-9), A2 / max(np.hypot(cx - ax, cy - ay), 1e-9), A2 / max(np.hypot(ax - bx, ay - by), 1e-9)]
                ins = (l0 * h[0] >= -1.0) & (l1 * h[1] >= -1.0) & (l2 * h[2] >= -1.0) & ~mask[y0:y1 + 1, x0:x1 + 1]
                l0 = np.clip(l0, 0, 1); l1 = np.clip(l1, 0, 1); l2 = np.clip(l2, 0, 1); sm = l0 + l1 + l2 + 1e-12
                l0, l1, l2 = l0 / sm, l1 / sm, l2 / sm
            if not ins.any(): continue
            e1 = p[1] - p[0]; e2 = p[2] - p[0]; du1, dv1 = AUV[t[1]] - AUV[t[0]]; du2, dv2 = AUV[t[2]] - AUV[t[0]]
            det = du1 * dv2 - du2 * dv1
            if abs(det) < 1e-14: continue
            T = (e1 * dv2 - e2 * dv1) / det; Bv = (e2 * du1 - e1 * du2) / det
            yy, xx = np.nonzero(ins); py = yy + y0; px_ = xx + x0
            L = np.stack([l0[ins], l1[ins], l2[ins]], 1)
            pos[py, px_] = L @ p; nn = L @ n; nrm[py, px_] = nn / np.linalg.norm(nn, axis=1, keepdims=True)
            tan[py, px_] = T; bit[py, px_] = Bv
            if ps == 0: mask[py, px_] = True
            else: mask[py, px_] = True
    return pos, nrm, tan, bit, mask

def fill(img, mask):
    near = ndimage.distance_transform_edt(~mask, return_distances=False, return_indices=True)
    return img[near[0], near[1]]

# Samples from the far side of thin parts (ears, tail) face the other way: keep only those facing like the low surface.
def facing(ii, d, ln):
    w = 1 / (d + 1e-4)
    ok = (NG[ii] * ln[:, None, :]).sum(2) > 0.1
    w = w * ok + 1e-9 * (~ok)
    return w / w.sum(1, keepdims=True)

# ---- normal map ----
pos, nrm, tan, bit, mask = raster(NS_)
ys, xs = np.nonzero(mask)
# Softened in 3D (not across the atlas, where neighbouring charts would bleed into seams): samples within NSIG metres.
NSIG = float(os.environ.get('NSIG', '0'))
def soft_normals(q, ln, sig):
    if sig <= 0:
        d, ii = tree.query(q, k=12, workers=8); wq = facing(ii, d, ln)
    else:
        sub = rng.choice(len(P), int(min(len(P), area.sum() * 96 / (np.pi * (2 * sig) ** 2))), replace=False)
        d, ii = cKDTree(P[sub]).query(q, k=96, workers=8); ii = sub[ii]
        wq = facing(ii, d, ln) * np.exp(-(d / sig) ** 2 / 2); wq /= wq.sum(1, keepdims=True) + 1e-12
    h = (N[ii] * wq[..., None]).sum(1); return h / (np.linalg.norm(h, axis=1, keepdims=True) + 1e-12)
hn = soft_normals(pos[ys, xs], nrm[ys, xs], NSIG)
# FACE "x,y,z,r": keep the face's fine carving (eyes, nose) sharp, calm the fur elsewhere (BODYSIG metres).
if os.environ.get('FACE'):
    fx, fy, fz, fr = map(float, os.environ['FACE'].split(','))
    body = soft_normals(pos[ys, xs], nrm[ys, xs], float(os.environ.get('BODYSIG', '0.008')))
    t = np.clip((np.linalg.norm(pos[ys, xs] - [fx, fy, fz], axis=1) - fr) / (0.5 * fr), 0, 1)[:, None]
    hn = hn * (1 - t) + body * t; hn /= np.linalg.norm(hn, axis=1, keepdims=True) + 1e-12
# DESPECK c: a texel whose normal turns away from its 8 nearest texels (in 3D) by more than acos(c) is a lone
# fur fleck that reads as a dark dot: replace it with the neighbours' mean. Body only when FACE is set.
DESPECK = float(os.environ.get('DESPECK', '0'))
if DESPECK > 0:
    q_ = pos[ys, xs]; dd, jj = cKDTree(q_).query(q_, k=9, workers=8)
    mn = hn[jj[:, 1:]].mean(1); mn /= np.linalg.norm(mn, axis=1, keepdims=True) + 1e-12
    bad = (hn * mn).sum(1) < DESPECK
    if os.environ.get('FACE'): bad &= t[:, 0] >= 1
    hn[bad] = mn[bad]; print('despeck', int(bad.sum()))
# DESPECKIMG c: object-space normals turned away from their 3x3 atlas median by more than acos(c) read as dark
# dots in the fur: take the median there (the face core keeps its carving when FACE is set).
if float(os.environ.get('DESPECKIMG', '0')) > 0:
    H_ = np.zeros((NS_, NS_, 3), np.float32); H_[ys, xs] = hn; H_ = fill(H_, mask)
    md = ndimage.median_filter(H_, size=(3, 3, 1))[ys, xs]; md /= np.linalg.norm(md, axis=1, keepdims=True) + 1e-9
    bad = (hn * md).sum(1) < float(os.environ['DESPECKIMG'])
    if os.environ.get('FACE'): bad &= t[:, 0] > 0
    hn[bad] = md[bad]; print('despeck img', int(bad.sum()))
n_ = nrm[ys, xs]; t_ = tan[ys, xs]; t_ -= n_ * (t_ * n_).sum(1, keepdims=True); t_ /= np.linalg.norm(t_, axis=1, keepdims=True) + 1e-12
b_ = bit[ys, xs]; b_ -= n_ * (b_ * n_).sum(1, keepdims=True) + t_ * (b_ * t_).sum(1, keepdims=True); b_ /= np.linalg.norm(b_, axis=1, keepdims=True) + 1e-12
ts = np.stack([(hn * t_).sum(1), (hn * b_).sum(1), (hn * n_).sum(1)], 1); ts[:, 2] = np.clip(ts[:, 2], 0.05, 1); ts /= np.linalg.norm(ts, axis=1, keepdims=True)
# Fur too fine for the texture flickers as specks: limit the tilt (softening is NSIG above).
TILT = float(os.environ.get('TILT', '0.55'))
nm = np.zeros((NS_, NS_, 3), np.float32); nm[ys, xs] = ts; nm = fill(nm, mask)
nm[..., 2] = np.maximum(nm[..., 2], TILT); nm /= np.linalg.norm(nm, axis=2, keepdims=True) + 1e-9
nm = nm[::-1]
ts2 = ts.copy(); ts2[:, 2] = np.maximum(ts2[:, 2], TILT); ts2 /= np.linalg.norm(ts2, axis=1, keepdims=True)
hn = ts2[:, :1] * t_ + ts2[:, 1:2] * b_ + ts2[:, 2:] * n_  # preview sees what the game sees (tilt-limited)
osn = np.zeros((NS_, NS_, 3), np.float32); osn[ys, xs] = hn; osn = fill(osn, mask)[::-1]  # object-space, preview only
n8 = (nm + 1) * 127.5
Image.fromarray(np.dstack([np.full(n8.shape[:2], 255.), n8[..., 1], n8[..., 2], n8[..., 0]]).round().clip(0, 255).astype(np.uint8), 'RGBA').save(f'{out}/{name}_n.png')
np.save(f'{out}/{name}_osn.npy', osn.astype(np.float16))
print('normal texels', mask.sum(), 'of', NS_ * NS_, 'px/m', NS_ * np.sqrt(mask.sum() / NS_ ** 2 / (area.sum())))

# ---- diffuse ----
pos, nrm, tan, bit, mask = raster(DS)
ys, xs = np.nonzero(mask)
p_ = pos[ys, xs]
d, ii = tree.query(p_, k=12, workers=8)
wq = facing(ii, d, nrm[ys, xs])
hn = (N[ii] * wq[..., None]).sum(1); hn /= np.linalg.norm(hn, axis=1, keepdims=True) + 1e-12
# rock: triplanar in object space at the vanilla density, blended by the normal
rh, rw = ROCK.shape[:2]
def samp(u, v):
    return ROCK[np.floor(v * ROCK_PX_PER_M).astype(int) % rh, np.floor(u * ROCK_PX_PER_M).astype(int) % rw]
wgt = np.abs(hn) ** 4; wgt /= wgt.sum(1, keepdims=True)
rock = samp(p_[:, 2] + 1.3, p_[:, 1] + .7) * wgt[:, :1] + samp(p_[:, 0] + .4, p_[:, 2] + 2.1) * wgt[:, 1:2] + samp(p_[:, 0] + 3.3, p_[:, 1] + 1.9) * wgt[:, 2:3]
rgb_ = rock / 0.4987
rock = np.repeat((rock @ [0.299, 0.587, 0.114] / 0.4987)[:, None], 3, 1)
RH_ = float(os.environ.get('ROCKHUE', '0'))  # ROCKHUE: share of the game stone's own colour mottling (0 = grain only)
if RH_ > 0: rock = rock * (1 - RH_) + rgb_ * RH_  # rock brightness relative to its mean: grain only, no moss/rust hues
rock = 1 + (rock - 1) * float(os.environ.get('GRAIN', '1.6'))
rock = np.clip(rock, float(os.environ.get('GRAINLO', '0')), float(os.environ.get('GRAINHI', '9')))  # GRAINLO: no dark blotches below this  # a bit more grain than the corgi: it is a smooth carving
if TINT == 'plain':
    tint = np.tile([[0.509, 0.499, 0.459]], (len(p_), 1))
elif TINT == 'pet':
    pc = (col[ii] * wq[..., None]).sum(1)
    # smooth the coat colour over ~2 cm so fur strands don't show as paint
    img = np.zeros((DS, DS, 3), np.float32); img[ys, xs] = pc; img = fill(img, mask)
    img = ndimage.median_filter(img, size=(3, 3, 1))  # lone bright texels (eye highlights in the paint) go
    img = ndimage.gaussian_filter(img, (DS / 256 * 1.2, DS / 256 * 1.2, 0))
    pc = img[ys, xs]
    lum = pc @ [0.299, 0.587, 0.114]
    sat = float(os.environ.get('SAT', '0.45'))
    c = lum[:, None] + (pc - lum[:, None]) * sat  # stone: much less saturated than fur
    # brightness squeezed into stone's range: darkest coat ~0.36, white chest ~0.78
    lo_, hi_ = float(os.environ.get('LO', '0.36')), float(os.environ.get('HI', '0.78'))
    l2 = lo_ + (hi_ - lo_) * np.clip(lum, 0, 1) ** 0.7
    tint = c * (l2 / np.maximum(lum, 1e-3))[:, None]
    if os.environ.get('RAMP'):
        # coat brightness only, on a stone ramp: dark brown-grey stone to pale cream stone
        d0 = np.array(list(map(float, os.environ.get('RAMP0', '0.34,0.29,0.25').split(','))))
        d1 = np.array(list(map(float, os.environ.get('RAMP1', '0.80,0.77,0.70').split(','))))
        tt = np.clip((lum - float(os.environ.get('RL', '0.12'))) / (float(os.environ.get('RH', '0.75')) - float(os.environ.get('RL', '0.12'))), 0, 1)[:, None]
        if os.environ.get('PAWY'):  # paws below this height take the coat colour (no pale toes)
            py_, pv_ = map(float, os.environ['PAWY'].split(','))
            pw = np.clip((py_ - p_[:, 1]) / 0.02 + 0.5, 0, 1)[:, None]
            tt = tt * (1 - pw) + np.minimum(tt, pv_) * pw
        if os.environ.get('BLAZE'):
            # Pancho: the forehead is brown, only a narrow white stripe (blaze) runs down the middle of the head
            # to the nose. BLAZE = crown x,y,z , nose x,y,z , half-width at crown, half-width at nose, head radius
            bz = list(map(float, os.environ['BLAZE'].split(',')))
            cr, ns = np.array(bz[:3]), np.array(bz[3:6]); w0, w1, hr = bz[6:9]
            fwd = ns - cr; ln = np.linalg.norm(fwd); fwd /= ln
            lat = np.cross([0, 1, 0], fwd); lat /= np.linalg.norm(lat); upv = np.cross(fwd, lat); upv *= np.sign(upv[1])
            rel = p_ - cr; t_ = np.clip(rel @ fwd / ln, 0, 1)
            dseg = np.linalg.norm(rel - np.outer(t_ * ln, fwd), axis=1)
            head = (dseg < hr) & (p_[:, 1] > float(os.environ.get('BLAZEYMIN', '-9')))
            tt = np.where(head[:, None], np.minimum(tt, float(os.environ.get('BLAZEDARK', '0.2'))), tt)
            rgz = np.random.default_rng(3); gz = rgz.normal(size=(6, 3)) * 60; pz = rgz.random(6) * 6.3
            wz = sum(np.sin(p_ @ gz[k] + pz[k]) for k in range(6)) / 6
            tw = t_ ** float(os.environ.get('BLAZEPOW', '1'))  # >1: stays thin on the forehead, flares over the muzzle
            wid = (w0 + (w1 - w0) * tw) * (1 + float(os.environ.get("BLAZEWOB", "0.35")) * wz)
            wid = np.maximum(wid, w0 * 0.9)  # never pinches shut: the stripe runs unbroken into the muzzle
            lt = np.abs(rel @ lat)
            if os.environ.get('BLAZEASYM'):
                # one side (+lat) keeps a clean, nearly straight brown edge; the other (-lat) spreads wider
                ar, al = map(float, os.environ['BLAZEASYM'].split(','))
                sgn = rel @ lat
                wr = np.maximum((w0 + (w1 - w0) * tw * ar) * (1 + 0.08 * wz), w0 * 0.9)
                wid = np.where(sgn > 0, wr, wid * al)
            top = (hn @ upv > float(os.environ.get("BLAZEUP", "0.15"))) & (rel @ fwd > -0.03) & (rel @ fwd < ln * float(os.environ.get("BLAZEEND", "1")) + 0.01) & head
            st = np.clip((wid - lt) / 0.006 + 0.5, 0, 1) * top
            if os.environ.get('BLAZESPECK'):
                # muzzle: white with brown ticking that thickens toward the edges (as in his photo)
                s0 = float(os.environ['BLAZESPECK'])
                rgk = np.random.default_rng(11); gk = rgk.normal(size=(8, 3)) * float(os.environ.get("SPECKF", "260")); pk = rgk.random(8) * 6.3
                nk = sum(np.sin(p_ @ gk[k] + pk[k]) for k in range(8)) / np.sqrt(4)
                edge = np.clip(lt / np.maximum(wid, 1e-4), 0, 1)
                keep = (nk > float(os.environ.get("SPECKLO", "-1.2")) + float(os.environ.get("SPECKHI", "1.9")) * edge ** 2).astype(float)
                sp = np.clip((t_ - s0) / 0.15, 0, 1)
                st = st * (1 - sp + sp * keep)
            if os.environ.get('PAINT'):
                # Amar's own strokes: a sheet of view renders (PAINTVIEWS: yaw,elev,cx,cy,cz,zoom,S,ox,oy per panel,
                # separated by |) with white painted on top; every visible surface point takes the paint under it
                pim = np.asarray(Image.open(os.environ['PAINT']).convert('RGBA')).astype(np.float32) / 255
                pa = pim[..., 3]; st = np.zeros(len(p_))
                best_ = os.environ.get('PAINTMODE') == 'best'; bf_ = np.full(len(p_), -9.0)  # best: the most face-on view decides
                pbr = np.asarray(Image.open(os.environ['PAINTBROWN']).convert('RGBA')).astype(np.float32)[..., 3] / 255 if os.environ.get('PAINTBROWN') else None
                sb = np.zeros(len(p_))
                for spec in os.environ['PAINTVIEWS'].split('|'):
                    yw, el, cx, cy, cz, zm, SZ, ox, oy = map(float, spec.split(','))
                    a_ = np.radians(yw); e_ = np.radians(el)
                    R1 = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
                    R2 = np.array([[1, 0, 0], [0, np.cos(e_), -np.sin(e_)], [0, np.sin(e_), np.cos(e_)]]); M_ = R2 @ R1
                    Q = (p_ - [cx, cy, cz]) @ M_.T; scv = SZ * 0.95 * zm
                    qx = Q[:, 0] * scv + SZ / 2; qy = -Q[:, 1] * scv + SZ / 2
                    ix = np.round(qx).astype(int); iy = np.round(qy).astype(int)
                    ok = (ix >= 0) & (iy >= 0) & (ix < SZ) & (iy < SZ) & ((hn @ M_.T)[:, 2] > 0.05)
                    zb = np.full((int(SZ), int(SZ)), -9.0)  # front-most surface per pixel (splatted 2 px)
                    for dx in (-2, -1, 0, 1, 2):
                        for dy in (-2, -1, 0, 1, 2):
                            jx = np.clip(ix + dx, 0, int(SZ) - 1); jy = np.clip(iy + dy, 0, int(SZ) - 1)
                            np.maximum.at(zb, (jy[ok], jx[ok]), Q[ok, 2])
                    vis = ok.copy(); vis[ok] = Q[ok, 2] > zb[iy[ok], ix[ok]] - 0.006
                    v_ = np.zeros(len(p_)); v_[vis] = pa[iy[vis] + int(oy), ix[vis] + int(ox)]
                    if best_:
                        fc = np.where(vis, (hn @ M_.T)[:, 2], -9.0); take = fc > bf_
                        st = np.where(take, v_, st); bf_ = np.where(take, fc, bf_)
                        if pbr is not None:
                            b_ = np.zeros(len(p_)); b_[vis] = pbr[iy[vis] + int(oy), ix[vis] + int(ox)]; sb = np.where(take, b_, sb)
                    else:
                        st = np.maximum(st, v_)
                        if pbr is not None:
                            b_ = np.zeros(len(p_)); b_[vis] = pbr[iy[vis] + int(oy), ix[vis] + int(ox)]; sb = np.maximum(sb, b_)
                st = st * head * (1 - sb)  # PAINTBROWN: his brown flecks stay coat brown inside the white
            if os.environ.get('MUZZLEW'):
                # white upper lip under the nose (x,y,z centre, rx,ry,rz): the nose's brown stops at the nose
                mw = list(map(float, os.environ['MUZZLEW'].split(',')))
                ed = np.sqrt((((p_ - mw[:3]) / mw[3:6]) ** 2).sum(1))
                rgm = np.random.default_rng(5); gm = rgm.normal(size=(5, 3)) * 90; pm = rgm.random(5) * 6.3
                wm = sum(np.sin(p_ @ gm[k] + pm[k]) for k in range(5)) / 5
                st = np.maximum(st, np.clip((1 + 0.15 * wm - ed) / 0.25, 0, 1) * float(os.environ.get('MUZZLEWA', '1')))
            if os.environ.get('BROWNSPOT'):  # stray white the projection left: x,y,z,r;... back to coat brown
                for bs_ in os.environ['BROWNSPOT'].split(';'):
                    b4 = list(map(float, bs_.split(',')))
                    st = st * np.clip((np.linalg.norm(p_ - b4[:3], axis=1) - b4[3]) / 0.004 + 0.5, 0, 1)
            if os.environ.get('BLAZESOFT'):
                # muzzle white blended into the coat like his chest: neighbour-averaged (k texels) where the
                # stripe has become muzzle (t >= BLAZESOFTT), stripe itself untouched
                k_, t0_ = os.environ['BLAZESOFT'].split(',')
                msk_ = head & (t_ > float(t0_) - 0.15)
                ii_ = np.nonzero(msk_)[0]
                _, jj_ = cKDTree(p_[ii_]).query(p_[ii_], k=int(k_), workers=8)
                sm_ = st[ii_][jj_].mean(1); wq_ = np.clip((t_[ii_] - (float(t0_) - 0.15)) / 0.15, 0, 1)
                st = st.copy(); st[ii_] = st[ii_] * (1 - wq_) + sm_ * wq_
            if os.environ.get('DUMPTT'): np.savez(os.environ['DUMPTT'], p=p_, tt=tt[:, 0], st=st, t=t_, head=head)
            tt = tt * (1 - st[:, None]) + float(os.environ.get('BLAZEWHITE', '0.95')) * st[:, None]
            if os.environ.get('BLAZENOSE'):  # nose leather: dark liver brown (x,y,z,r,factor)
                bn = list(map(float, os.environ['BLAZENOSE'].split(',')))
                nn_ = np.clip((bn[3] - np.linalg.norm(p_ - bn[:3], axis=1)) / 0.004 + 0.5, 0, 1)
                if os.environ.get('PAINT'): nn_ = nn_ * (1 - st)  # his strokes win over the nose default
                if os.environ.get('NOSESOFT'):  # nose leather one even shade: neighbour-average the coat inside the nose
                    ii_ = np.nonzero(np.linalg.norm(p_ - bn[:3], axis=1) < bn[3] * 1.2)[0]
                    _, jj_ = cKDTree(p_[ii_]).query(p_[ii_], k=int(os.environ['NOSESOFT']), workers=8)
                    tt = tt.copy(); w__ = nn_[ii_, None]; tt[ii_] = tt[ii_] * (1 - w__) + tt[ii_][jj_].mean(1) * w__
                tt = tt * (1 - nn_[:, None]); nosefac = 1 - (1 - bn[4]) * nn_
        tint = d0 + (d1 - d0) * tt
        if os.environ.get('BLAZE') and os.environ.get('BLAZENOSE'): tint = tint * nosefac[:, None]
else:
    tint = np.tile([list(map(float, TINT.split(',')))], (len(p_), 1))
cdif = np.clip(rock * tint, 0, 1)
# MARKS: the pet's own markings as stone of another shade (Pepper: tan ears, round tan spot on the crown, dark
# nose). Ears = thin flaps near the head (measured thickness through the hi-res surface), so the colour follows
# the carved ear. Edges wander (low noise) so nothing reads as a stencil. MARKVIEW=1 paints them red/blue to check.
if os.environ.get('MARKS'):
    hc = np.array(list(map(float, os.environ['HEADC'].split(','))))
    near = np.linalg.norm(p_ - hc, axis=1) < float(os.environ.get('HEADR', '0.2'))
    # thickness measured on hi-res surface samples (not on the reduced mesh, which floats off the true surface)
    hs = np.nonzero(np.linalg.norm(P - hc, axis=1) < float(os.environ.get('HEADR', '0.2')))[0]
    hs = rng.choice(hs, min(len(hs), 30000), replace=False)
    ri = trimesh.ray.ray_triangle.RayMeshIntersector(trimesh.Trimesh(V, F, process=False))
    org = P[hs] - NG[hs] * 2e-4
    th_s = np.full(len(hs), 9.0)
    for c0 in range(0, len(hs), 1500):  # in chunks: one big batch runs out of memory
        loc, ir, _ = ri.intersects_location(org[c0:c0 + 1500], -NG[hs[c0:c0 + 1500]], multiple_hits=False)
        th_s[c0 + ir] = np.linalg.norm(loc - org[c0 + ir], axis=1)
    dth, jth = cKDTree(P[hs]).query(p_, k=8, workers=8)
    thick = np.median(th_s[jth], 1); thick[dth[:, 0] > 0.02] = 9.0
    print('thickness p5/p50', np.percentile(th_s, [5, 50]))
    if os.environ.get('THICKVIEW'):  # debug: paint thickness (red thin -> white thick) instead of the diffuse
        THV_ = np.clip(thick / float(os.environ['THICKVIEW']), 0, 1)
    rngm = np.random.default_rng(7); g0 = rngm.normal(size=(6, 3)) * 25; ph = rngm.random(6) * 6.3
    wob = sum(np.sin(p_ @ g0[k] + ph[k]) for k in range(6)) / 6  # ~4 cm wandering, -1..1
    ear = np.clip((float(os.environ.get('EART', '0.03')) - thick) / 0.012 + 0.5 + 0.25 * wob, 0, 1) * near
    if os.environ.get('EARLAT'):  # ears sit to the sides: drop thin bits near the face's centre line (chin, lips)
        el_ = list(map(float, os.environ['EARLAT'].split(',')))  # eye1 xyz, eye2 xyz, min side offset
        e1_, e2_ = np.array(el_[:3]), np.array(el_[3:6]); dh_ = (e2_ - e1_) / np.linalg.norm(e2_ - e1_)
        ear = ear * (np.abs((p_ - (e1_ + e2_) / 2) @ dh_) > el_[6])
    if os.environ.get('EARMIRROR') and os.environ.get('EARLAT'):
        # an ear lying flat against the head has no thin flap to find: borrow the other ear, mirrored across the
        # face's centre plane (through the eyes' midpoint, square to the eye line)
        mid_ = (e1_ + e2_) / 2; core0 = p_[ear > 0.5]
        mir = core0 - 2 * ((core0 - mid_) @ dh_)[:, None] * dh_[None, :]
        dm_, _ = cKDTree(mir).query(p_, k=1, workers=8)
        tolm = float(os.environ['EARMIRROR'])
        ear = np.maximum(ear, np.clip((tolm - dm_) / (0.5 * tolm), 0, 1) * near)
    # grow the ear colour over the whole flap and a little onto the head at its root (as on the real dog)
    core = ear > 0.5
    if core.any():
        dc, _ = cKDTree(p_[core]).query(p_, k=1, workers=8)
        eg = float(os.environ.get('EARGROW', '0.03'))
        ear = np.maximum(ear, np.clip((eg * (1 + 0.3 * wob) - dc) / (0.4 * eg), 0, 1) * near)
    sc_ = np.array(list(map(float, os.environ['SPOT'].split(','))))  # x,y,z,r
    spot = np.clip((sc_[3] * (1 + 0.1 * wob) - np.linalg.norm(p_ - sc_[:3], axis=1)) / (float(os.environ.get("SPOTSOFT", "0.35")) * sc_[3]), 0, 1)
    nc_ = np.array(list(map(float, os.environ['NOSE'].split(','))))
    nose = np.clip((nc_[3] - np.linalg.norm(p_ - nc_[:3], axis=1)) / (0.4 * nc_[3]), 0, 1)
    tan_ = np.array(list(map(float, os.environ.get('TANC', '0.70,0.60,0.48').split(','))))
    dk_ = np.array(list(map(float, os.environ.get('NOSEC', '0.46,0.44,0.42').split(','))))
    if os.environ.get('MARKVIEW'): tan_ = np.array([1., 0, 0]); dk_ = np.array([0, 0, 1.])
    if os.environ.get('EARPOLY') and os.environ.get('EARLAT'):
        # an ear lying flat against the head: its outline by hand, in the side plane of the head (u forward from the
        # eyes' midpoint, v up), on the side named first: "side;u,v;u,v;..."
        from matplotlib.path import Path as _P
        fw_ = np.cross([0, 1, 0], dh_); fw_ /= np.linalg.norm(fw_); fw_ = fw_ if fw_[2] > 0 else -fw_
        mid_ = (e1_ + e2_) / 2; uu = (p_ - mid_) @ fw_; vv = p_[:, 1] - mid_[1]; lat_ = (p_ - mid_) @ dh_
        if os.environ.get('GRIDVIEW'):
            gl = ((np.abs(((uu + 1) % 0.02) - 0.01) > 0.0085) | (np.abs(((vv + 1) % 0.02) - 0.01) > 0.0085)) & near
            ear = np.maximum(ear, gl * 1.0)
            big = ((np.abs(((uu + 1) % 0.1) - 0.05) > 0.0475) | (np.abs(((vv + 1) % 0.1) - 0.05) > 0.0475)) & near
            nose = np.maximum(nose, big * 1.0)
        else:
            parts = os.environ['EARPOLY'].split(';'); sd_ = float(parts[0])
            poly = np.array([list(map(float, q.split(','))) for q in parts[1:]])
            inside = _P(poly).contains_points(np.c_[uu, vv]) & (lat_ * sd_ > 0.045) & near
            dpo = cKDTree(np.c_[uu, vv][inside]).query(np.c_[uu, vv], k=1)[0] if inside.any() else np.ones(len(p_))
            ear = np.maximum(ear, inside * 1.0)
    for _evk in ('EARVIEW', 'EARVIEW2'):
     if os.environ.get(_evk):
        # an ear lying flat on the head (no thin flap to find): its outline traced on a preview.py view
        # "yaw,elev,cx,cy,cz,zoom,size;px,py;..." -> texels facing that view whose projection falls inside
        from matplotlib.path import Path as _P
        parts = os.environ[_evk].split(';'); yw, el, cx, cy, cz, zm, SZ = map(float, parts[0].split(','))
        a_ = np.radians(yw); e_ = np.radians(el)
        R1 = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
        R2 = np.array([[1, 0, 0], [0, np.cos(e_), -np.sin(e_)], [0, np.sin(e_), np.cos(e_)]]); M_ = R2 @ R1
        Pv = (p_ - [cx, cy, cz]) @ M_.T; scv = SZ * 0.95 * zm
        px_ = np.c_[Pv[:, 0] * scv + SZ / 2, -Pv[:, 1] * scv + SZ / 2]
        poly = np.array([list(map(float, q.split(','))) for q in parts[1:]])
        nearv_ = (np.linalg.norm(p_ - hc, axis=1) < float(os.environ.get('EARVIEWR', '0'))) if (os.environ.get('EARVIEWR') and _evk == 'EARVIEW2') else near
        inside = _P(poly).contains_points(px_) & ((hn @ M_.T)[:, 2] > float(os.environ.get('EARVIEWFACE', '0.15'))) & nearv_
        if _evk == 'EARVIEW2':  # only what is actually visible in that view (not the neck hidden under the ear)
            ix_ = np.round(px_[:, 0]).astype(int); iy_ = np.round(px_[:, 1]).astype(int); S_ = int(SZ)
            okv = (ix_ >= 0) & (iy_ >= 0) & (ix_ < S_) & (iy_ < S_) & ((hn @ M_.T)[:, 2] > 0.0)
            zb_ = np.full((S_, S_), -9.0)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    np.maximum.at(zb_, (np.clip(iy_[okv] + dy, 0, S_ - 1), np.clip(ix_[okv] + dx, 0, S_ - 1)), Pv[okv, 2])
            visv = okv.copy(); visv[okv] = Pv[okv, 2] > zb_[iy_[okv], ix_[okv]] - 0.008
            inside = inside & visv
            if os.environ.get('EARVIEW2GATE'):  # and inside this outline on another view (keeps it off the neck)
                gp_ = os.environ['EARVIEW2GATE'].split(';'); gy, ge, gcx, gcy, gcz, gzm, gS = map(float, gp_[0].split(','))
                ga_ = np.radians(gy); gee = np.radians(ge)
                G1 = np.array([[np.cos(ga_), 0, np.sin(ga_)], [0, 1, 0], [-np.sin(ga_), 0, np.cos(ga_)]])
                G2 = np.array([[1, 0, 0], [0, np.cos(gee), -np.sin(gee)], [0, np.sin(gee), np.cos(gee)]]); GM = G2 @ G1
                Gv = (p_ - [gcx, gcy, gcz]) @ GM.T; gsc = gS * 0.95 * gzm
                inside = inside & _P(np.array([list(map(float, q.split(','))) for q in gp_[1:]])).contains_points(np.c_[Gv[:, 0] * gsc + gS / 2, -Gv[:, 1] * gsc + gS / 2])
        if os.environ.get('EARVIEWONLY') and inside.any() and os.environ.get('EARLAT'):
            # on this ear's side, only the traced outline (the thin-flap finder strays onto the cheek here)
            lt_ = (p_ - (e1_ + e2_) / 2) @ dh_; sd_ = np.sign(np.median(lt_[inside]))
            ear = np.where(lt_ * sd_ > 0, inside * 1.0, ear)
        else:
            ear = np.maximum(ear, inside * 1.0)
        print('earview texels', int(inside.sum()))
        if os.environ.get('EARVIEWOUT') and inside.any() and os.environ.get('EARLAT'):
            # on the flat ear's side keep only surface that faces outward (the ear), not forward (the cheek)
            lt_ = (p_ - (e1_ + e2_) / 2) @ dh_; sd_ = np.sign(np.median(lt_[inside]))
            ear = np.where(lt_ * sd_ > 0, ear * ((hn @ dh_) * sd_ > float(os.environ['EARVIEWOUT'])), ear)
        if os.environ.get('EVDEBUG') == _evk: nose = np.maximum(nose, inside * 1.0)
    if os.environ.get('EARVIEWX'):
        # more traced ear outlines, "||"-separated, same format as EARVIEW; visible surface only (z-buffer), reach
        # EARVIEWR from HEADC. For the backs of ears that are fused into the head (no flap to find).
        from matplotlib.path import Path as _P
        for spx_ in os.environ['EARVIEWX'].split('||'):
            parts = spx_.strip().split(';'); yw, el, cx, cy, cz, zm, SZ = map(float, parts[0].split(','))
            a_ = np.radians(yw); e_ = np.radians(el)
            R1 = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
            R2 = np.array([[1, 0, 0], [0, np.cos(e_), -np.sin(e_)], [0, np.sin(e_), np.cos(e_)]]); M_ = R2 @ R1
            Pv = (p_ - [cx, cy, cz]) @ M_.T; scv = SZ * 0.95 * zm
            px_ = np.c_[Pv[:, 0] * scv + SZ / 2, -Pv[:, 1] * scv + SZ / 2]
            poly = np.array([list(map(float, q.split(','))) for q in parts[1:]])
            nearx_ = np.linalg.norm(p_ - hc, axis=1) < float(os.environ.get('EARVIEWR', '0.24'))
            ix_ = np.round(px_[:, 0]).astype(int); iy_ = np.round(px_[:, 1]).astype(int); S_ = int(SZ)
            okv = (ix_ >= 0) & (iy_ >= 0) & (ix_ < S_) & (iy_ < S_) & ((hn @ M_.T)[:, 2] > 0.0)
            # depth buffer from the LOD mesh itself (texels are too sparse to splat a gap-free one)
            zb_ = np.full((S_, S_), -9.0); Qv_ = (PV - [cx, cy, cz]) @ M_.T
            qx_ = Qv_[:, 0] * scv + SZ / 2; qy_ = -Qv_[:, 1] * scv + SZ / 2
            for f_ in IDX.reshape(-1, 3):
                xa, ya, za = qx_[f_], qy_[f_], Qv_[f_, 2]
                x0, x1 = max(0, int(np.floor(xa.min()))), min(S_ - 1, int(np.ceil(xa.max())))
                y0, y1 = max(0, int(np.floor(ya.min()))), min(S_ - 1, int(np.ceil(ya.max())))
                if x1 < x0 or y1 < y0: continue
                gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.0, np.arange(y0, y1 + 1) + 0.0)
                den = (ya[1] - ya[2]) * (xa[0] - xa[2]) + (xa[2] - xa[1]) * (ya[0] - ya[2])
                if abs(den) < 1e-9: continue
                l0 = ((ya[1] - ya[2]) * (gx - xa[2]) + (xa[2] - xa[1]) * (gy - ya[2])) / den
                l1 = ((ya[2] - ya[0]) * (gx - xa[2]) + (xa[0] - xa[2]) * (gy - ya[2])) / den
                l2 = 1 - l0 - l1; inn = (l0 >= -0.01) & (l1 >= -0.01) & (l2 >= -0.01)
                zz = l0 * za[0] + l1 * za[1] + l2 * za[2]
                sub = zb_[y0:y1 + 1, x0:x1 + 1]; np.copyto(sub, np.where(inn & (zz > sub), zz, sub))
            visv = okv.copy(); visv[okv] = Pv[okv, 2] > zb_[iy_[okv], ix_[okv]] - 0.006
            insx_ = _P(poly).contains_points(px_) & visv & nearx_ & (p_[:, 2] < float(os.environ.get('EARVIEWXZMAX', '9')))  # not the face/muzzle peeking past an ear
            ear = np.maximum(ear, insx_ * 1.0); print('earviewx texels', int(insx_.sum()))
            if os.environ.get('EVDEBUG') == 'EARVIEWX': nose = np.maximum(nose, insx_ * 1.0)
    if os.environ.get('EARCUT'):
        # areas traced on a preview.py view that must stay plain (cheek beside an ear): same format as EARVIEW
        from matplotlib.path import Path as _P
        parts = os.environ['EARCUT'].split(';'); yw, el, cx, cy, cz, zm, SZ = map(float, parts[0].split(','))
        a_ = np.radians(yw); e_ = np.radians(el)
        R1 = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
        R2 = np.array([[1, 0, 0], [0, np.cos(e_), -np.sin(e_)], [0, np.sin(e_), np.cos(e_)]]); M_ = R2 @ R1
        Pv = (p_ - [cx, cy, cz]) @ M_.T; scv = SZ * 0.95 * zm
        px_ = np.c_[Pv[:, 0] * scv + SZ / 2, -Pv[:, 1] * scv + SZ / 2]
        cut = _P(np.array([list(map(float, q.split(','))) for q in parts[1:]])).contains_points(px_) & ((hn @ M_.T)[:, 2] > float(os.environ.get("EARCUTFACE", "0")))
        ear = ear * ~cut; print('earcut texels', int(cut.sum()))
    if os.environ.get('EARBACK') and (ear > 0.5).any():
        # the whole flap tan: its underside and rim (surface within d of the ear that faces AWAY from the nearest ear
        # texel, dot < c), never the head beside it (which faces the same way as the ear)
        bd_, bc_ = map(float, os.environ['EARBACK'].split(','))
        ek_ = np.nonzero(ear > 0.5)[0]; dd_, jn_ = cKDTree(p_[ek_]).query(p_, k=1, distance_upper_bound=bd_, workers=8)
        okb_ = np.isfinite(dd_); dotb_ = np.full(len(p_), 9.0)
        dotb_[okb_] = (hn[okb_] * hn[ek_[jn_[okb_]]]).sum(1)
        dyb_ = np.full(len(p_), -9.0); dyb_[okb_] = p_[okb_, 1] - p_[ek_[jn_[okb_]], 1]
        back_ = okb_ & (dotb_ < bc_) & near & (dyb_ > -float(os.environ.get('EARBACKDY', '9')))  # never below the ear point it backs
        ear = np.maximum(ear, back_ * 1.0); print('earback texels', int(back_.sum()))
        if os.environ.get('EVDEBUG') == 'EARBACK': nose = np.maximum(nose, back_ * 1.0)
    if os.environ.get('EARTHRU') and (ear > 0.5).any():
        # an ear is the whole flap: a surface point whose other side (straight through the model, along -normal,
        # within EARTHRU metres) is ear is ear too: the flap's back and rim. The neck/head under an ear are thick, so
        # their through-ray lands far away and they stay plain. Twice, so the rim between faces fills in.
        thr_ = float(os.environ['EARTHRU'])
        lodm_ = trimesh.Trimesh(PV, IDX.reshape(-1, 3), process=False); fnl_ = lodm_.face_normals
        rl_ = trimesh.ray.ray_triangle.RayMeshIntersector(lodm_)
        for it_ in range(2):
            ek3_ = np.nonzero(ear > 0.5)[0]; tr_ = cKDTree(p_[ek3_])
            cand_ = np.nonzero(near & (ear <= 0.5) & (tr_.query(p_, k=1, workers=8)[0] < 0.04))[0]
            add_ = np.zeros(len(p_), bool)
            # surface normal of the LOD itself at the texel (shading normals may be tilted)
            _, _, tri_ = trimesh.proximity.closest_point(lodm_, p_[cand_]); ng_ = fnl_[tri_]
            org_ = p_[cand_] - ng_ * 2e-4
            for c0 in range(0, len(cand_), 2000):
                sl_ = slice(c0, c0 + 2000)
                loc_, ir_, _ = rl_.intersects_location(org_[sl_], -ng_[sl_], multiple_hits=False)
                dd_ = np.linalg.norm(loc_ - org_[sl_][ir_], axis=1)
                okh_ = (dd_ < thr_) & (tr_.query(loc_, k=1, workers=8)[0] < float(os.environ.get('EARTHRUTOL', '0.006')))
                if c0 == 0: print('earthru hit dist pct', np.percentile(dd_, [5, 25, 50]).round(4) if len(dd_) else None, 'ear-near pct', np.percentile(tr_.query(loc_, k=1)[0], [5, 25, 50]).round(4) if len(loc_) else None)
                add_[cand_[c0 + ir_[okh_]]] = True
            ear = np.maximum(ear, add_ * 1.0); print('earthru pass', it_, 'added', int(add_.sum()))
            if os.environ.get('EVDEBUG') == 'EARTHRU': nose = np.maximum(nose, add_ * 1.0)
    if os.environ.get('EARYMAX'): ear = ear * np.clip((float(os.environ['EARYMAX']) + float(os.environ.get('EARYWOB', '0')) * wob - p_[:, 1]) / float(os.environ.get('EARYSOFT', '0.008')) + 0.5, 0, 1)  # no ear colour above the ear's root
    if int(os.environ.get('EARSMOOTH', '0')) > 1 and ear.any():  # soft, blended ear edges (like the hip patches)
        ear0_ = ear.copy()
        _, je_ = cKDTree(p_).query(p_, k=int(os.environ['EARSMOOTH']), workers=8); ear = ear[je_].mean(1)
        ear = np.clip((ear - 0.1) / 0.6, 0, 1)
        if os.environ.get('EARSPILLCUT') and (ear0_ > 0.5).any():
            # blur that crossed the ear's edge onto surface facing another way (the neck under a hanging ear) goes
            ek2_ = np.nonzero(ear0_ > 0.5)[0]; _, jn2_ = cKDTree(p_[ek2_]).query(p_, k=1, workers=8)
            sp_ = (ear0_ < 0.5) & ((hn * hn[ek2_[jn2_]]).sum(1) < float(os.environ['EARSPILLCUT']))
            ear = np.where(sp_, 0.0, ear); print('ear spill cut', int(sp_.sum()))
    if os.environ.get('EARCUTLATE') and os.environ.get('EARCUT'): ear = ear * ~cut  # the traced plain area stays plain after blending too
    face_t = np.zeros(len(p_))
    if os.environ.get('FACETAN') and os.environ.get('EARLAT'):
        # her tan mask: brows and around the eyes, back toward the ears; a white stripe stays down the middle and
        # the muzzle below the eyes stays white. Soft edges (averaged over ~1.5 cm on the surface).
        ft_ = list(map(float, os.environ['FACETAN'].split(',')))  # strength, reach m, stripe half-width m
        mid_ = (e1_ + e2_) / 2; fw_ = np.cross([0, 1, 0], dh_); fw_ /= np.linalg.norm(fw_); fw_ = fw_ if fw_[2] > 0 else -fw_
        lt_ = (p_ - mid_) @ dh_; vv_ = p_[:, 1] - mid_[1]; uu_ = (p_ - mid_) @ fw_
        de_ = np.minimum(np.linalg.norm(p_ - e1_, axis=1), np.linalg.norm(p_ - e2_, axis=1))
        raw = (de_ < ft_[1] * (1 + 0.25 * wob)) & (np.abs(lt_) > ft_[2]) & (vv_ > -0.012) & (uu_ < 0.03) & near
        dd_, jj_ = cKDTree(p_).query(p_, k=24, workers=8)
        face_t = raw[jj_].mean(1) * ft_[0]
        if os.environ.get('EARCUT'): face_t = face_t * ~cut
    patch = np.zeros(len(p_))
    for spec in filter(None, os.environ.get('PATCHES', '').split('|')):
        # body patches (hips, tail top): soft ovals traced on a preview.py view, on the surface facing that view
        if spec.startswith('S'):  # 3D ball patch "S,x,y,z,r": tan on everything within r (tail root), ragged edge
            bx, by, bz, br = map(float, spec[1:].strip(',').split(','))
            rgb_ = np.random.default_rng(int(abs(bx * 1000 + bz * 100))); gb = rgb_.normal(size=(8, 3)) * 20; pb = rgb_.random(8) * 6.3
            nb = sum(np.sin(p_ @ gb[k] + pb[k]) for k in range(8)) / 4
            rb = np.linalg.norm(p_ - [bx, by, bz], axis=1) / br * (1 + float(os.environ.get("PATCHLOBE", "0")) * nb)
            patch = np.maximum(patch, np.clip((1 - rb) / float(os.environ.get("PATCHEDGE", "0.3")), 0, 1)); continue
        yw, el, cx, cy, cz, zm, SZ, ex, ey, rx, ry = map(float, spec.split(','))
        a_ = np.radians(yw); e_ = np.radians(el)
        R1 = np.array([[np.cos(a_), 0, np.sin(a_)], [0, 1, 0], [-np.sin(a_), 0, np.cos(a_)]])
        R2 = np.array([[1, 0, 0], [0, np.cos(e_), -np.sin(e_)], [0, np.sin(e_), np.cos(e_)]]); M_ = R2 @ R1
        Pv = (p_ - [cx, cy, cz]) @ M_.T; scv = SZ * 0.95 * zm
        qx = Pv[:, 0] * scv + SZ / 2; qy = -Pv[:, 1] * scv + SZ / 2
        # ragged outline like real fur markings: broad lobes (~10 cm) plus finer tufts (~3 cm)
        rgp = np.random.default_rng(int(abs(cx * 1000 + ex))); gl = rgp.normal(size=(8, 3)) * 10; gt = rgp.normal(size=(8, 3)) * 32
        php = rgp.random((2, 8)) * 6.3
        lobe = sum(np.sin(p_ @ gl[k] + php[0, k]) for k in range(8)) / np.sqrt(8 * 0.5) / 2
        tuft = sum(np.sin(p_ @ gt[k] + php[1, k]) for k in range(8)) / np.sqrt(8 * 0.5) / 2
        rn = np.sqrt(((qx - ex) / rx) ** 2 + ((qy - ey) / ry) ** 2) * (1 + float(os.environ.get("PATCHWOB", "0.12")) * wob
              + float(os.environ.get("PATCHLOBE", "0")) * lobe + float(os.environ.get("PATCHTUFT", "0")) * tuft)
        fc = np.clip(((hn @ M_.T)[:, 2] - 0.1) / 0.25, 0, 1)
        patch = np.maximum(patch, np.clip((1 - rn) / float(os.environ.get("PATCHEDGE", "0.3")), 0, 1) * fc)
    if patch.any() and int(os.environ.get('PATCHSMOOTH', '0')) > 1:  # spiky fur flickers in and out: average the patch over its neighbours
        _, jp_ = cKDTree(p_).query(p_, k=int(os.environ['PATCHSMOOTH']), workers=8); patch = patch[jp_].mean(1)
        patch = np.clip((patch - 0.15) / 0.6, 0, 1)
    m_ = np.maximum(np.maximum(np.maximum(ear, spot), face_t), patch)[:, None]
    tanv = np.tile(tan_, (len(p_), 1))
    if os.environ.get('EARDARK') and os.environ.get('EARLAT'):
        # each ear runs from tan at the top to darker brown at the bottom (as on the real dog)
        ed_ = np.array(list(map(float, os.environ['EARDARK'].split(','))))
        side = np.sign((p_ - (e1_ + e2_) / 2) @ dh_)
        for sd in (-1, 1):
            sel_ = (ear > 0.5) & (side == sd)
            if sel_.sum() < 5: continue
            y5, y95 = np.percentile(p_[sel_, 1], [5, 95])
            if os.environ.get('EARDARKREF'):  # both ears take one side's tan-to-brown range, so they match
                rs_ = float(os.environ['EARDARKREF']); ref_ = (ear > 0.5) & (side == rs_)
                if ref_.sum() > 5: y5, y95 = np.percentile(p_[ref_, 1], [5, 95])
            k_ = (side == sd) & near
            tt_ = (np.clip((y95 - p_[k_, 1]) / (y95 - y5 + 1e-6), 0, 1) ** 0.9)[:, None]
            tanv[k_] = tan_ * (1 - tt_) + ed_ * tt_
    if os.environ.get('EARSIDEGAIN') and os.environ.get('EARLAT'):  # "side,gain": lift one ear's tan (it sits in shadow)
        sg_, gn_ = map(float, os.environ['EARSIDEGAIN'].split(','))
        sd2_ = np.sign((p_ - (e1_ + e2_) / 2) @ dh_) == sg_
        sd2_ = sd2_ & (ear > 0.01) & (spot < 0.01); tanv[sd2_] = np.clip(tanv[sd2_] * gn_, 0, 1)
    base_ = tint * (1 - m_) + tanv * m_
    if os.environ.get('EARLAT'):
        for sgx_ in (-1, 1):
            kk_ = (np.sign((p_ - (e1_ + e2_) / 2) @ dh_) == sgx_) & (ear > 0.5) & (spot < 0.01)
            print('ear side', sgx_, 'texels', int(kk_.sum()), 'mean colour', (base_[kk_].mean(0) * 255).round(1), 'p25/p75 lum', np.percentile(base_[kk_].sum(1) * 85, [25, 75]).round(1))
    base_ = base_ * (1 - nose[:, None]) + dk_ * nose[:, None]
    mk_ = np.maximum(m_[:, 0], nose)[:, None]
    rockm = 1 + (rock - 1) * (1 - float(os.environ.get('MARKGRAIN', '0.5')) * mk_)  # calmer grain inside markings: no light flecks in the ears
    cdif = np.clip(rockm * base_, 0, 1)
    if os.environ.get('THICKVIEW'): cdif = np.c_[np.ones(len(p_)), THV_, THV_] * near[:, None] + 0.5 * (~near)[:, None]
    print('marks: ear texels', int((ear > .5).sum()), 'spot', int((spot > .5).sum()), 'nose', int((nose > .5).sum()))
# EYES "x,y,z;x,y,z" (metres, Unity frame): the model's own eye hollows go dark. Only near those points (EYER), and
# only as deep as the hollow is (concavity of the hi-res surface), so the dark follows the carved eye's shape.
CEN = np.mean([list(map(float, e.split(','))) for e in os.environ['EYES'].split(';')], 0) if os.environ.get('EYES') else None
if os.environ.get('EYES'):
    er = float(os.environ.get('EYER', '0.03'))
    near = np.zeros(len(p_))
    for e in os.environ['EYES'].split(';'):
        c = np.array(list(map(float, e.split(','))))
        near = np.maximum(near, np.clip(1.6 - np.linalg.norm(p_ - c, axis=1) / er, 0, 1))
    sel = near > 0
    if sel.any():
        hm = trimesh.Trimesh(V, F, process=False); hm.merge_vertices()
        hv = np.array(hm.vertices); hn_ = np.array(hm.vertex_normals)
        conc = np.zeros(len(hv))
        for vi, nb in enumerate(hm.vertex_neighbors):
            if len(nb) and np.linalg.norm(hv[vi] - CEN) < 0.2:
                el = np.linalg.norm(hv[nb] - hv[vi], axis=1).mean() + 1e-9
                conc[vi] = hn_[vi] @ (hv[nb].mean(0) - hv[vi]) / el
        ct = cKDTree(hv); dd, jj = ct.query(p_[sel], k=8)
        ww = 1 / (dd + 1e-4); cv = (conc[jj] * ww).sum(1) / ww.sum(1)
        dark = np.clip((cv - float(os.environ.get('EYEC0', '0.02'))) * float(os.environ.get('EYEGAIN', '6')), 0, 1) * near[sel]
        cdif[sel] *= (1 - dark * (1 - float(os.environ.get('EYEDARK', '0.35'))))[:, None]
        print('eye hollows: texels darkened >20%', int((dark > 0.25).sum()))
dif = np.zeros((DS, DS, 3), np.float32); dif[ys, xs] = cdif; dif = fill(dif, mask)[::-1]
Image.fromarray((dif * 255).round().clip(0, 255).astype(np.uint8)).save(f'{out}/{name}_d.png')
if os.environ.get('NOSEMASK') and os.environ.get('NOSE'):  # texels around the nose (r x NOSEMASK), for compose_cream.py
    nc2_ = np.array(list(map(float, os.environ['NOSE'].split(','))))
    nmk = np.zeros((DS, DS), np.float32); nmk[ys, xs] = np.linalg.norm(p_ - nc2_[:3], axis=1) < nc2_[3] * float(os.environ['NOSEMASK'])
    Image.fromarray((nmk[::-1] * 255).astype(np.uint8)).save(f'{out}/{name}_nosemask.png')
print('diffuse texels', mask.sum(), 'px/m', DS * np.sqrt(mask.sum() / DS ** 2 / area.sum()))

# ---- meshes ----
def write_mesh(path, pv, pn, auv, idx):
    # Game files are mirrored in x so the statue in game matches preview.py's renders (which Amar paints and pins on);
    # preview.py draws Unity coords right-handed. MESHMIRROR=0 writes the true-handed mesh.
    if os.environ.get('MESHMIRROR', '1') == '1':
        pv = pv.copy(); pv[:, 0] *= -1; pn = pn.copy(); pn[:, 0] *= -1
        idx = idx.reshape(-1, 3)[:, ::-1].reshape(-1)
    with open(path, 'wb') as f:
        f.write(b'PTM1'); f.write(struct.pack('<ii', len(pv), idx.size))
        f.write(pv.astype('<f4').tobytes()); f.write(pn.astype('<f4').tobytes()); f.write(auv.astype('<f4').tobytes()); f.write(idx.astype('<i4').tobytes())
write_mesh(f'{out}/{name}.mesh', PV, PN, AUV, IDX)
# LOD1: decimate the unwrapped mesh, keeping UVs (wedge = vertex here: xatlas already split seams)
ms2 = pymeshlab.MeshSet()
ms2.add_mesh(pymeshlab.Mesh(vertex_matrix=PV, face_matrix=IDX.astype(np.int32), v_tex_coords_matrix=AUV.astype(np.float64)))
ms2.apply_filter('compute_texcoord_transfer_vertex_to_wedge')
ms2.apply_filter('meshing_decimation_quadric_edge_collapse_with_texture', targetfacenum=NF1, preserveboundary=True, boundaryweight=2.0, preservenormal=True, planarquadric=True, qualitythr=0.5)
ms2.apply_filter('compute_texcoord_transfer_wedge_to_vertex')
l1 = ms2.current_mesh(); V1 = l1.vertex_matrix(); F1 = l1.face_matrix(); T1 = l1.vertex_tex_coord_matrix()
N1 = np.array(trimesh.Trimesh(V1, F1, process=False).vertex_normals)
write_mesh(f'{out}/{name}_lod1.mesh', V1, N1, T1, F1.reshape(-1))
np.savez(f'{out}/{name}_lod.npz', V0=PV, F0=IDX, UV0=AUV, N0=PN, V1=V1, F1=F1, UV1=T1)
print('LOD1', len(V1), len(F1), 'bounds', PV.min(0), PV.max(0))
