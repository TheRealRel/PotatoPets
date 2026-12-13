# Face close-up: hi-res original vs the statue's reduced mesh, same camera, plain shading (no texture).
import sys, numpy as np, trimesh
from PIL import Image
def load_hi():
    g=list(trimesh.load('/tmp/pets/in/2e0c12dd-cream-dog-stone-statue-v3.glb').geometry.values())[0]
    V=np.array(g.vertices); F=np.array(g.faces)[:,::-1].copy(); V[:,0]*=-1
    lo,hi=V.min(0),V.max(0); sc=0.95/(hi[1]-lo[1]); V=(V-[(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])*sc
    return V,F
def shade(V,F,eye,d,up,S=600,half=0.13,smooth=True):
    d=d/np.linalg.norm(d); r=np.cross(up,-d); r/=np.linalg.norm(r); u=np.cross(-d,r)
    P=np.stack([(V-eye)@r,(V-eye)@u,(V-eye)@(-d)],1)
    m=trimesh.Trimesh(V,F,process=False); N=m.vertex_normals if smooth else None; FN=m.face_normals
    L=np.array([0.3,0.7,0.6]); L=L/np.linalg.norm(L)
    xs=(P[:,0]/half+1)*S/2; ys=(1-P[:,1]/half)*S/2; zs=P[:,2]
    img=np.full((S,S),0.75); zb=np.full((S,S),-1e9)
    fn2=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    for i,f in enumerate(F):
        if fn2[i,2]<=0: continue
        x=xs[f];y=ys[f]
        a,b=int(max(0,np.floor(x.min()))),int(min(S-1,np.ceil(x.max()))); c,e=int(max(0,np.floor(y.min()))),int(min(S-1,np.ceil(y.max())))
        if b<a or e<c: continue
        gx,gy=np.meshgrid(np.arange(a,b+1)+.5,np.arange(c,e+1)+.5)
        dd=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(dd)<1e-12: continue
        w0=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/dd; w1=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/dd; w2=1-w0-w1
        mm=(w0>=0)&(w1>=0)&(w2>=0); z=w0*zs[f[0]]+w1*zs[f[1]]+w2*zs[f[2]]
        sub=zb[c:e+1,a:b+1]; uu=mm&(z>sub)
        if not uu.any(): continue
        sub[uu]=z[uu]
        n=w0[...,None]*N[f[0]]+w1[...,None]*N[f[1]]+w2[...,None]*N[f[2]]; n/=np.linalg.norm(n,axis=-1,keepdims=True)
        img[c:e+1,a:b+1][uu]=(np.clip(n@L,0,1)*0.75+0.2)[uu]
    return Image.fromarray((img*255).astype(np.uint8))
if __name__=='__main__':
    V,F=load_hi()
    z=np.load(sys.argv[1]); LV=z['V0']; LF=z['F0'].reshape(-1,3)
    tip=np.array([-0.2706,0.8591,0.3651]); d=np.array([0.2074,0,-0.9782])  # looking back at the face
    eye=np.array([-0.24,0.875,0.235])-d*0.5
    ims=[shade(V,F,eye,d,np.array([0,1,0])),shade(LV,LF,eye,d,np.array([0,1,0]))]
    W=Image.new('L',(1200,600)); W.paste(ims[0],(0,0)); W.paste(ims[1],(600,0)); W.save(sys.argv[2])
