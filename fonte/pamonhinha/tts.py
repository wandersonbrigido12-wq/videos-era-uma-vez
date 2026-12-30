import json,sys,os,subprocess,sherpa_onnx as s,soundfile as sf
S=sys.argv[1]; k,n=int(sys.argv[2]),int(sys.argv[3]); D=S+'/dl/kokoro-multi-lang-v1_0'
t=s.OfflineTts(s.OfflineTtsConfig(model=s.OfflineTtsModelConfig(kokoro=s.OfflineTtsKokoroModelConfig(model=D+'/model.onnx',voices=D+'/voices.bin',tokens=D+'/tokens.txt',data_dir=D+'/espeak-ng-data',lang='pt-br'),num_threads=1)))
# voz: sid, velocidade, fator de tom
V={'nar':(43,.9,1.0),'mae':(42,.88,1.0),'pam':(42,.80,1.24),'lumi':(42,.76,1.38)}
for i,(id,w,tx) in enumerate(json.load(open(S+'/work/lines.json'))):
    if i%n!=k: continue
    sid,sp,p=V[w]; a=t.generate(tx,sid=sid,speed=sp); r=S+f'/work/voz/{id}.raw.wav'
    sf.write(r,a.samples,a.sample_rate)
    f=f'asetrate={int(a.sample_rate*p)},aresample=44100,silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse,loudnorm=I=-17:TP=-2,aresample=44100'
    subprocess.run(['ffmpeg','-v','error','-y','-i',r,'-af',f,'-ac','1',S+f'/work/voz/{id}.wav'],check=True); os.remove(r)
