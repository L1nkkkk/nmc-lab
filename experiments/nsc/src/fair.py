from learn import *

for n in ["plate", "wall", "wave", "leather"]:
    for rate in range(3):
        for seed in [17, 43]:
            out = write(n, "DS", rate, seed)
            assert len(out) == Path(f"streams/{n}-D-{rate}-{seed}.s10").stat().st_size
