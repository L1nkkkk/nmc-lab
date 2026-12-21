from learn import *
from cluster import partial

for n in ["plate", "rock"]:
    for tag in ["E", "EQ"]:
        b = write(n, tag)
        v, f, m, _ = decode(b)
        print(len(v), len(f), m.mean(), partial(io.BytesIO(b), 1)[-1])
