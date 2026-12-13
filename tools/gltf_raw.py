# Raw glTF arrays (positions, normals, tangents, uvs, indices) in file order, plus the normal map, via pygltflib.
import numpy as np, pygltflib, io
from PIL import Image
CT = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}
NC = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4}
def acc(g, blob, i):
    a = g.accessors[i]; bv = g.bufferViews[a.bufferView]
    dt = np.dtype(CT[a.componentType]); n = NC[a.type]
    off = (bv.byteOffset or 0) + (a.byteOffset or 0)
    stride = bv.byteStride or dt.itemsize * n
    raw = np.frombuffer(blob, np.uint8, count=stride * (a.count - 1) + dt.itemsize * n, offset=off)
    out = np.lib.stride_tricks.as_strided(raw, (a.count, n * dt.itemsize), (stride, 1)).copy().view(dt).reshape(a.count, n)
    return out
def load(path):
    g = pygltflib.GLTF2().load(path); blob = g.binary_blob(); p = g.meshes[0].primitives[0]; at = p.attributes
    V = acc(g, blob, at.POSITION).astype(float); N = acc(g, blob, at.NORMAL).astype(float)
    T = acc(g, blob, at.TANGENT).astype(float) if at.TANGENT is not None else None
    UV = acc(g, blob, at.TEXCOORD_0).astype(float); I = acc(g, blob, p.indices).reshape(-1, 3).astype(np.int64)
    m = g.materials[p.material]; nmap = None
    if m.normalTexture is not None:
        im = g.images[g.textures[m.normalTexture.index].source]; bv = g.bufferViews[im.bufferView]
        nmap = np.asarray(Image.open(io.BytesIO(blob[bv.byteOffset:bv.byteOffset + bv.byteLength])).convert('RGB')).astype(np.float32) / 127.5 - 1
    return V, N, T, UV, I, nmap
