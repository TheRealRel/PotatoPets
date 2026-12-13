import sys, numpy as np
sys.path.insert(0,'/tmp/petsw/tools')
from gltf_raw import load
from PIL import Image
V,N,T,UV,I,nm=load('/tmp/pets/in/2e0c12dd-cream-dog-stone-statue-v3.glb')
B=np.cross(N,T[:,:3])*T[:,3:4]; Tt=T[:,:3].copy()
for A in (V,N,Tt,B): A[:,0]*=-1
F=I[:,::-1]
lo,hi=V.min(0),V.max(0); sc=0.95/(hi[1]-lo[1]); V=(V-[(lo[0]+hi[0])/2,lo[1],(lo[2]+hi[2])/2])*sc
H=nm.shape[0]
def rend(yaw,S=1400,elev=8,use=True):
    a=np.radians(yaw); e=np.radians(elev)
    R1=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); R2=np.array([[1,0,0],[0,np.cos(e),-np.sin(e)],[0,np.sin(e),np.cos(e)]])
    M=R2@R1; P=(V-[-0.24,0.86,0.2])@M.T
    sc=S/0.3; xs=P[:,0]*sc+S/2; ys=-P[:,1]*sc+S/2; zs=P[:,2]
    L=np.array([-0.3,0.6,0.75]); L/=np.linalg.norm(L)
    img=np.full((S,S),0.75); zb=np.full((S,S),-1e9)
    fn=np.cross(P[F[:,1]]-P[F[:,0]],P[F[:,2]]-P[F[:,0]])
    for i,f in enumerate(F):
        if fn[i,2]<=0: continue
        x=xs[f];y=ys[f]
        a_,b=int(max(0,np.floor(x.min()))),int(min(S-1,np.ceil(x.max()))); c,d=int(max(0,np.floor(y.min()))),int(min(S-1,np.ceil(y.max())))
        if b<a_ or d<c: continue
        gx,gy=np.meshgrid(np.arange(a_,b+1)+.5,np.arange(c,d+1)+.5)
        dd=(y[1]-y[2])*(x[0]-x[2])+(x[2]-x[1])*(y[0]-y[2])
        if abs(dd)<1e-12: continue
        w0=((y[1]-y[2])*(gx-x[2])+(x[2]-x[1])*(gy-y[2]))/dd; w1=((y[2]-y[0])*(gx-x[2])+(x[0]-x[2])*(gy-y[2]))/dd; w2=1-w0-w1
        mm=(w0>=0)&(w1>=0)&(w2>=0); zz=w0*zs[f[0]]+w1*zs[f[1]]+w2*zs[f[2]]
        sub=zb[c:d+1,a_:b+1]; u=mm&(zz>sub)
        if not u.any(): continue
        sub[u]=zz[u]
        W=np.stack([w0[u],w1[u],w2[u]],1)
        n=W@N[f]; t=W@Tt[f]; bb=W@B[f]
        if use:
            uv=W@UV[f]; s=nm[np.clip((uv[:,1]*H).astype(int),0,H-1),np.clip((uv[:,0]*H).astype(int),0,H-1)]
            n=t*s[:,:1]+bb*s[:,1:2]+n*s[:,2:3]
        n=n@M.T; n/=np.linalg.norm(n,axis=1,keepdims=True)
        img[c:d+1,a_:b+1][u]=np.clip(n@L,0,1)*0.7+0.25
    return Image.fromarray((img*255).astype(np.uint8)).resize((600,600))
W=Image.new('L',(1200,1200))
W.paste(rend(0,use=False),(0,0)); W.paste(rend(0),(600,0)); W.paste(rend(-35,use=False),(0,600)); W.paste(rend(-35),(600,600))
W.save('/tmp/petsw/out/face_nmap.png')
