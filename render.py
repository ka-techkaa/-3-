from pathlib import Path
import csv, math
import numpy as np
from PIL import Image
from numba import njit
P=Path(__file__).resolve().parent
W,H=960,540
palette={'pad':(95,108,127),'pad_inner':(48,57,72),'amber':(255,184,55),'mark':(210,224,235),'habitat':(196,205,216),'roof':(98,125,153),'glass':(32,87,125),'tank':(160,182,201),'metal':(135,153,174),'solar':(35,71,146),'grid':(143,182,220),'rock':(121,116,124),'planet':(57,124,205),'body':(235,237,240),'rearbody':(210,216,224),'wings':(220,226,235),'tail':(225,230,238),'tiles':(50,55,67),'windows':(28,54,78),'enginside':(36,39,45),'engmount':(110,118,130),'engout':(91,98,110),'engrim':(170,177,185)}
def color(g):
    if g.startswith('ground'):
        k=int(g[-1]);return (107+k*5,108+k*5,119+k*5)
    return palette.get(g,(180,184,193))
def load(path):
    v=[];tri=[];colors=[];g=''
    for line in open(path):
        s=line.split()
        if not s:continue
        if s[0]=='v':v.append(list(map(float,s[1:4])))
        elif s[0]=='g':g=s[1] if len(s)>1 else ''
        elif s[0]=='f':
            ids=[int(x.split('/')[0]) for x in s[1:]];ids=[x-1 if x>0 else len(v)+x for x in ids]
            for j in range(1,len(ids)-1):tri.append([ids[0],ids[j],ids[j+1]]);colors.append(color(g))
    return np.array(v),np.array(tri),np.array(colors)
def rotation(rx,ry,rz):
    x,y,z=np.radians([rx,ry,rz]);a,b=np.cos(x),np.sin(x);c,d=np.cos(y),np.sin(y);e,f=np.cos(z),np.sin(z)
    return np.array([[e,-f,0],[f,e,0],[0,0,1]])@np.array([[c,0,d],[0,1,0],[-d,0,c]])@np.array([[1,0,0],[0,a,-b],[0,b,a]])
def camera(pitch,yaw,roll):
    p,y,r=np.radians([pitch,yaw,roll]); forward=np.array([np.sin(y)*np.cos(p),np.sin(p),np.cos(y)*np.cos(p)])
    right=np.cross(forward,[0,1,0]);right/=np.linalg.norm(right);up=np.cross(right,forward)
    return np.array([right*np.cos(r)+up*np.sin(r),up*np.cos(r)-right*np.sin(r),forward])
@njit
def raster(screen,tri,colors,canvas,depth):
    h,w=depth.shape
    for k in range(len(tri)):
        a,b,c=screen[tri[k,0]],screen[tri[k,1]],screen[tri[k,2]]
        if min(a[2],b[2],c[2])<=.05:continue
        den=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(den)<1e-9:continue
        for y in range(max(0,int(np.floor(min(a[1],b[1],c[1])))),min(h-1,int(np.ceil(max(a[1],b[1],c[1]))))+1):
            for x in range(max(0,int(np.floor(min(a[0],b[0],c[0])))),min(w-1,int(np.ceil(max(a[0],b[0],c[0]))))+1):
                u=((b[1]-c[1])*(x+.5-c[0])+(c[0]-b[0])*(y+.5-c[1]))/den
                v=((c[1]-a[1])*(x+.5-c[0])+(a[0]-c[0])*(y+.5-c[1]))/den; q=1-u-v
                if min(u,v,q)<-1e-8:continue
                z=1/(u/a[2]+v/b[2]+q/c[2])
                if z<depth[y,x]:
                    depth[y,x]=z;canvas[y,x]=colors[k]
def main():
    mv,mt,mc=load(P/'shuttle.obj');lv,lt,lc=load(P/'landscape.obj')
    mv=mv[:,[0,2,1]];mv[:,0]*=-1;mv=(mv-(mv.min(0)+mv.max(0))/2)*.45
    tri=np.concatenate([lt,mt+len(lv)]);base=np.concatenate([lc,mc]);frames=[]
    stars=np.random.default_rng(42).normal(size=(850,3));stars/=np.linalg.norm(stars,axis=1)[:,None]
    for row in csv.DictReader(open(P/'timeline.csv')):
        d={k:float(v) for k,v in row.items()}; get=lambda *keys:np.array([d[k] for k in keys])
        verts=np.concatenate([lv,mv@rotation(*get('rx','ry','rz')).T+get('cx','cy','cz')]);eye=get('ox','oy','oz');light=get('lx','ly','lz')
        a,b,c=verts[tri[:,0]],verts[tri[:,1]],verts[tri[:,2]];n=np.cross(b-a,c-a);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12)
        # Two-sided diffuse illumination; orient visible normals toward viewer.
        center=(a+b+c)/3;n*=np.where(np.sum(n*(eye-center),axis=1)<0,-1,1)[:,None]
        l=light-center;l/=np.maximum(np.linalg.norm(l,axis=1,keepdims=True),1e-12)
        intensity=.28+.72*np.maximum(0,np.sum(n*l,axis=1));colors=np.uint8(np.clip(base*intensity[:,None],0,255))
        cam=(verts-eye)@camera(*get('pitch','yaw','roll')).T;z=cam[:,2];f=H/(2*np.tan(np.radians(45)/2)); safe=np.where(abs(z)<1e-8,1e-8,z)
        screen=np.column_stack([W/2+f*cam[:,0]/safe,H/2-f*cam[:,1]/safe,z]);canvas=np.empty((H,W,3),np.uint8);canvas[:]=[8,13,30]
        sc=stars@camera(*get('pitch','yaw','roll')).T
        for sx,sy,sz in sc:
            if sz>0.1:
                ix=int(W/2+f*sx/sz);iy=int(H/2-f*sy/sz)
                if 0 <= ix < W and 0 <= iy < H:
                    canvas[iy, ix] = [164, 181, 209]
        depth = np.full((H, W), np.inf)
        raster(screen,tri,colors,canvas,depth);frames.append(Image.fromarray(canvas))
    frames[0].save(P/'animation.gif',save_all=True,append_images=frames[1:],duration=50,loop=0,disposal=2)
    frames[0].save(P/'preview.png')
    frames[180].save(P/'preview_flight.png')
if __name__=='__main__':main()
