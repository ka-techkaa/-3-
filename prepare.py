from pathlib import Path
import csv, math
import numpy as np
P=Path(__file__).resolve().parent
rng=np.random.default_rng(23)
V=[];F=[]
def mesh(g,v,f):
    o=len(V);V.extend(v);F.extend((g,[o+i+1 for i in face]) for face in f)
def box(g,x,y,z,a,b,c):
    mesh(g,[(x+i*a/2,y+j*b/2,z+k*c/2) for k in [-1,1] for j in [-1,1] for i in [-1,1]],[(0,2,3,1),(4,5,7,6),(0,1,5,4),(2,6,7,3),(0,4,6,2),(1,3,7,5)])
def cylinder(g,x,y,z,r,h,n=32):
    mesh(g,[(x+r*math.cos(2*math.pi*i/n),y+j*h,z+r*math.sin(2*math.pi*i/n)) for j in [0,1] for i in range(n)],[tuple(range(n)),tuple(range(n,2*n))]+[(i,(i+1)%n,(i+1)%n+n,i+n) for i in range(n)])
def sphere(g,x,y,z,r,sy=1,n=20,m=10):
    mesh(g,[(x+r*math.sin(math.pi*j/m)*math.cos(2*math.pi*i/n),y+sy*r*math.cos(math.pi*j/m),z+r*math.sin(math.pi*j/m)*math.sin(2*math.pi*i/n)) for j in range(m+1) for i in range(n)],[(j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i) for j in range(m) for i in range(n)])
def main():
    n=51;step=6
    for j in range(n):
        for i in range(n):
            x=(i-n//2)*step;z=(j-n//2)*step;h=(.7*math.sin(x*.14)+.7*math.cos(z*.13))*min(1,max(0,(math.hypot(x,z)-25)/20))
            for cx,cz,r in [(-34,22,13),(36,-28,18),(-55,-45,19),(65,40,20)]:
                q=math.hypot(x-cx,z-cz)/r;h+=-3*math.exp(-q*q*3)+1.5*math.exp(-((q-1)*5)**2)
            h+=max(0,math.hypot(x,z)-75)*.07*(1+math.sin(x*.08+z*.05));V.append((x,h-.3,z))
    for j in range(n-1):
        for i in range(n-1):
            a=j*n+i;g='ground'+str(int(rng.integers(0,5)));F.extend((g,[k+1 for k in face]) for face in [(a,a+n,a+1),(a+1,a+n,a+n+1)])
    cylinder('pad',0,0,0,10,.22,48);cylinder('pad_inner',0,.23,0,8,.03,48)
    for i in range(24):
        a=i*math.pi/12;box('amber',9*math.cos(a),.36,9*math.sin(a),.4,.2,.4)
    for x in [-2,2]:box('mark',x,.28,0,.55,.02,6)
    box('mark',0,.28,0,4,.02,.55)
    for z in [-10,0,10]:
        box('habitat',-15,1.7,z,6,3.4,7);box('roof',-15,3.5,z,6.5,.3,7.5)
        for k in [-2,0,2]:box('glass',-11.98,2,z+k,.06,1.1,1.3)
        box('amber',-11.95,.55,z,.08,.22,7)
    for z in [-14,14]:
        cylinder('tank',-24,0,z,2.6,4);sphere('tank',-24,4,z,2.6,.45)
    for x,z in [(12,-12),(19,-12),(12,12),(19,12)]:
        box('metal',x,1.1,z,.35,2.2,.35);box('solar',x,2.3,z,6,.22,4)
        for k in range(-2,3):box('grid',x+k,2.43,z,.045,.02,4)
        for k in [-1,0,1]:box('grid',x,2.43,z+k,6,.02,.045)
    for i in range(45):
        x,z=rng.uniform(-85,85,2)
        if math.hypot(x,z)>30:sphere('rock',x,.1,z,rng.uniform(.5,2.5),.55,8,4)
    sphere('planet',-85,60,100,27,1,36,20)
    for x,y,z,r in [(48,30,22,1.5),(55,34,12,2.1),(63,38,29,1.1),(70,44,10,2.5)]:sphere('rock',x,y,z,r,.8,9,5)
    box('metal',83,45,0,13,1.1,1.1);cylinder('habitat',83,43,0,2.5,4)
    for x in [75,91]:
        box('solar',x,45,0,6,.25,11)
        for k in range(-2,3):box('grid',x+k,45.14,0,.05,.03,11)
        for k in range(-5,6):box('grid',x,45.14,k,6,.03,.05)
    with open(P/'landscape.obj','w') as f:
        f.write('# Lunar terrain and base\n')
        for v in V:f.write('v %.5f %.5f %.5f\n'%v)
        last=None
        for g,face in F:
            if g!=last:f.write('g '+g+'\n');last=g
            f.write('f '+' '.join(map(str,face))+'\n')
    keys=np.array([[0,0,1.55,0,0,0,0],[2,0,1.55,0,0,0,0],[5,12,13,0,8,0,30],[8,33,25,5,19,-18,14],[11,53,35,15,-18,-25,-12],[14,78,45,9,12,15,8],[17.95,110,66,-5,3,12,18]])
    with open(P/'timeline.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow('t cx cy cz rx ry rz lx ly lz ox oy oz pitch yaw roll'.split())
        for i in range(360):
            t=i*.05;j=max(0,min(len(keys)-2,np.searchsorted(keys[:,0],t,side='right')-1));u=(t-keys[j,0])/(keys[j+1,0]-keys[j,0]);u=u*u*(3-2*u);c=keys[j,1:]*(1-u)+keys[j+1,1:]*u
            a=.65+t*.13;eye=c[:3]+[17*math.cos(a),5+2*math.sin(t*.35),17*math.sin(a)];d=c[:3]+[0,-1,0]-eye
            pitch=math.degrees(math.atan2(d[1],math.hypot(d[0],d[2])));yaw=math.degrees(math.atan2(d[0],d[2]));roll=2*math.sin(t*.6);light=c[:3]+[35*math.cos(t*.25),45,35*math.sin(t*.25)]
            w.writerow([round(float(x),6) for x in [t,*c,*light,*eye,pitch,yaw,roll]])
if __name__=='__main__':main()
