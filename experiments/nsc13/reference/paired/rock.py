"""Rebuild the fixed near-budget Rock 07 streams. Check the same binary against the scan."""
import csv,sys
from pathlib import Path
from hashlib import sha256
from gzip import compress,decompress
import numpy as np
from paired import dataset,decode,encode_i,encode_d,L,parse,out
from feature_ntc import make_materials,encode_n,decode_n
def main():
    dest=out/'streams'
    dest.mkdir(exist_ok=True)
    verify_only='--verify' in sys.argv
    rows=list(csv.DictReader((out/'all.csv').open()))
    log=[]
    for s in [17,43]:
        if not verify_only:
            data=dataset('rock')
            nn=dict(make_materials('rock',data[2],s))
            streams=dict(N=encode_n(data,False,16,nn[4]),D=L.compress(data,False,'D',1,s))
            L.t.manual_seed(s); np.random.seed(s)
            streams['I']=encode_i(data,False,16,L.I(data[2],350,16))
        for code,g,m in [('I',16,16),('N',16,4),('D',7,4)]:
            r=next(i for i in rows if (i['asset'],i['method'],i['seed'],i['g'],i['m'])==('rock',code,str(s),str(g),str(m)))
            file=dest/f'rock-{code}-{s}.s10.gz'
            if not verify_only:
                file.write_bytes(compress(streams[code],6,mtime=0))
            b=decompress(file.read_bytes())
            same=sha256(b).hexdigest()==r['sha256']
            if verify_only: assert same and len(b)==int(r['raw']) and file.stat().st_size==int(r['gzip'])
            tag,p,d,ends=parse(b)
            assert tag==code and not p and ends[-1]==len(b)
            w,f,t,e=(decode_n if code=='N' else decode)(b)
            assert (len(w),len(f),t.shape)==(7914,14844,(128,128,8))
            print(file.name, file.stat().st_size, r['gzip'], same)
            for key,x in d.items():log.append(dict(file=file.name,field=key,payload_B=x.nbytes))
            log.append(dict(file=file.name,field='directory_header',payload_B=len(b)-sum(x.nbytes for x in d.values())))
    if not verify_only:
        with (out/'rock_fields.csv').open('w',newline='') as fo:
            w=csv.DictWriter(fo,log[0]);w.writeheader();w.writerows(log)
if __name__=='__main__':main()
