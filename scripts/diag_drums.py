import sys; sys.path.insert(0,'.')
from drum_layer import *
ROOT=Path('/home/md-531-3080/Desktop/DeepMIR_final'); SRC=Path('/media/md-531-3080/新增磁碟區/datasets/musdb18_stems/train'); I={x['id']:x for x in json.loads((ROOT/'data/musdb_eval/index.json').read_text())['items']}
a,b=int(START*SR),int(END*SR); H=128
def true_drums(i): x=I[i]; return sf.read(SRC/x['song']/'drums.flac',start=x['t']*SR,frames=2097152,dtype='float32')[0]
def curve(y): e=onset(y.mean(1)); return e
def corr_at(e,t,lag): # shift e by lag frames, both on gap
    i0,i1=int(START*SR/H),int(END*SR/H); u=np.roll(e,lag)[i0:i1]; v=t[i0:i1]; n=min(len(u),len(v)); sm=lambda z: np.convolve(z,np.hanning(7)/np.hanning(7).sum(),'same'); return np.corrcoef(sm(u[:n]),sm(v[:n]))[0,1]
if __name__=='__main__':
    tot=[]
    for d in sorted((ROOT/'outputs/layer20').iterdir()):
        if not d.is_dir(): continue
        i=d.name; c=json.loads((ROOT/'data/musdb_eval/items'/i/'context.json').read_text()); t=true_drums(i); org=sf.read(ROOT/'data/musdb_eval/items'/i/'backing.flac',dtype='float32')[0]
        pre,post=separate(org,d); dr,info=continue_drums(pre,post,c['beats'],c['downbeats']); et,ed=curve(t),curve(dr); bt=info['bar']/4; f=lambda s:int(round(s*SR/H))
        at0=corr_at(ed,et,0); fine=max((corr_at(ed,et,l),l*H/SR*1000) for l in range(-f(.06),f(.06)+1)); beat=[max(corr_at(ed,et,f(k*bt)+l) for l in range(-f(.06),f(.06)+1,2)) for k in(0,1,2,3)]
        B=np.array(c['beats']);D=np.array(c['downbeats']); bi=lambda z:np.round(np.median(np.diff(z)),3) if len(z)>2 else None
        # ceiling: a true earlier stretch of the song, best alignment
        z=[max(corr_at(et,et,f(k*info['bar'])+l) for l in range(-6,7,2)) for k in(4,8)] ; tot.append((at0,fine[0],max(beat),max(z)))
        print(f"{i[:34]:35s} as-is {at0:.2f} | best +-60ms {fine[0]:.2f} ({fine[1]:+.0f}ms) | shifted 0-3 beats {np.round(beat,2)} | repeat ceiling {max(z):.2f} | beat pre/post {bi(B[B<14])}/{bi(B[B>=30])} bar {bi(D[D<14])}/{bi(D[D>=30])} used {info['bar']:.2f} drums level pre/post {info['level_pre']:.3f}/{info['level_post']:.3f}")
    print('mean',np.round(np.mean(tot,0),3))
