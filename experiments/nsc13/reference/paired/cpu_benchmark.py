"""Measure full near decode of six streams. No disk or gzip in timed region."""
from pathlib import Path
import csv,gzip,random,statistics,time
from feature_ntc import decode_n
from format10 import decode
import numpy as np
from paired import out
streams = {p.name:gzip.decompress(p.read_bytes()) for p in sorted((out/'streams').glob('*.gz'))}
def run(k):
    d=decode_n if '-N-' in k else decode
    b=streams[k]
    t=time.perf_counter_ns()
    result=d(b)
    dt=(time.perf_counter_ns()-t)*1e-6
    assert result[2].shape==(128,128,8) and len(result[0])==7914
    return dt
seq=list(streams)
order=random.Random(916)
log=[]
for it in range(-5,31):
    order.shuffle(seq)
    for k in seq:
        dur=run(k)
        if it>=0:log.append(dict(file=k,method=k.split('-')[1],trial=it,ms=dur))
with (out/'cpu.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,log[0]); w.writeheader(); w.writerows(log)
for k in sorted(seq):
    print(k,np.round(np.percentile([x['ms'] for x in log if x['file']==k],[50,95]),4))
