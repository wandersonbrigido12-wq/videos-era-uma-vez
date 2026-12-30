import json,sys,numpy as np,soundfile as sf
from scipy.signal import butter,sosfilt,fftconvolve
W=sys.argv[1]+'/work'; SR=44100; FPS=30; rng=np.random.default_rng(4)
L={a:(b,c) for a,b,c in json.load(open(W+'/lines.json'))}
v={k:sf.read(f'{W}/voz/{k}.wav')[0] for k in L}
# (fala, pausa antes); None = só pausa
P={1:[('1a',.35),('1b',.9),(None,.5)],2:[('2a',.5),('2b',.35),('2c',.4),(None,.5)],
3:[('3a',.3),('3b',.9),(None,.4)],4:[('4a',.6),('4b',.35),('4c',.9),(None,.5)],
5:[('5a',.5),('5b',1.1),(None,.6)],6:[('6a',.3),('6b',.5),(None,2.2)],
7:[('7a',.3),('7b',.7),('7c',.5),(None,.6)],8:[('8a',.6),('8b',.5),('8c',.7),(None,2.4)]}
t=0; sc={}; ln=[]
for s,items in P.items():
    sc[s]=t
    for k,g in items:
        t+=g
        if k: d=len(v[k])/SR; ln.append(dict(id=k,who=L[k][0],text=L[k][1],a=t,b=t+d)); t+=d
T=t; N=int(T*SR); at={l['id']:l for l in ln}
voz=np.zeros(N+SR); mus=np.zeros(N+SR*4); fx=np.zeros(N+SR*4)
def add(b,x,t,g=1):
    i=int(t*SR); n=min(len(x),len(b)-i); b[i:i+n]+=x[:n]*g
for l in ln: add(voz,v[l['id']],l['a'],.75 if l['id']=='8b' else 1)
def bell(f,d=1.6): x=np.arange(int(d*SR))/SR; return (np.sin(2*np.pi*f*x)*np.exp(-3*x)+.35*np.sin(2*np.pi*3.01*f*x)*np.exp(-7*x)+.12*np.sin(2*np.pi*5.4*f*x)*np.exp(-14*x))*np.minimum(1,x*400)
def pad(f,d): x=np.arange(int(d*SR))/SR; e=np.minimum(1,x/.6)*np.minimum(1,(d-x)/.6); return e*(np.sin(2*np.pi*f*x)+.3*np.sin(4*np.pi*f*x+.3*np.sin(2*np.pi*.4*x)))
m=lambda n:440*2**((n-69)/12)
# cantiga original em dó, 3/4
ch=[(48,52,55),(45,48,52),(41,45,48),(43,47,50)]; bt=.62
mel=[[76,None,79],[84,83,79],[81,None,77],[79,74,None],[76,79,84],[81,None,76],[77,81,79],[74,None,71]]
b=0
while b*3*bt<T:
    t0=b*3*bt; c=ch[b%4]
    for n in c: add(mus,pad(m(n+12),3*bt+.5),t0,.05)
    for i,n in enumerate(c): add(mus,bell(m(n+12),1),t0+i*bt,.07)
    for i,n in enumerate(mel[b%8]):
        if n: add(mus,bell(m(n)),t0+i*bt,.13)
    b+=1
off=at['1a']['b']+.12
ev={'off':off,'plim4':at['4b']['b']+.25,'plim5':at['5a']['b']+.4,'lumi':at['3a']['b']+.1,'T':T}
def plim(t):
    for i,n in enumerate((84,88,91,96)): add(fx,bell(m(n),1.4),t+i*.07,.2)
for k in('plim4','plim5','lumi'): plim(ev[k])
plim(sc[7]+at['7a']['b']-sc[7]+.3)
x=np.arange(int(.03*SR))/SR; add(fx,rng.normal(size=len(x))*np.exp(-200*x),off,.35)
x=np.arange(int(.5*SR))/SR; add(fx,np.sin(2*np.pi*(180*x+60*np.sin(2*np.pi*7*x)/7+90*x*x))*np.exp(-6*x),off+.22,.3)
x=np.arange(N)/SR; cr=np.sin(2*np.pi*4200*x)*(np.sin(2*np.pi*22*x)>0)*(np.sin(2*np.pi*.8*x)>.55); cr=sosfilt(butter(2,3000,'hp',fs=SR,output='sos'),cr); cr[:int(off*SR)]=0; add(fx,cr,0,.008)
ir=rng.normal(size=int(1.2*SR))*np.exp(-5*np.arange(int(1.2*SR))/SR); ir/=np.sqrt((ir**2).sum())
wet=lambda z,g:z+g*fftconvolve(z,ir)[:len(z)]
env=np.convolve(np.abs(voz),np.ones(SR//4)/(SR//4),'same'); duck=1-.5*np.clip(env/.04,0,1)
mix=voz[:N]*.95+wet(mus,.3)[:N]*duck[:N]*.75+wet(fx,.25)[:N]
fo=np.minimum(1,(T-np.arange(N)/SR)/1.5); mix*=fo
mix=np.tanh(mix*1.1)/1.1; sf.write(W+'/mix.wav',mix*.9/np.abs(mix).max(),SR)
F=int(T*FPS); lip={}
for l in ln:
    y=np.abs(v[l['id']]); n=SR//FPS; e=np.array([np.sqrt((y[i:i+n]**2).mean()) for i in range(0,len(y),n)]); lip[l['id']]=[round(float(q),2) for q in np.clip(e/np.percentile(e,92),0,1)]
json.dump(dict(fps=FPS,frames=F,T=T,sc=sc,ln=ln,ev=ev,lip=lip),open(W+'/tl.json','w'),ensure_ascii=False)
print('duração',T,'quadros',F,sc,ev)
