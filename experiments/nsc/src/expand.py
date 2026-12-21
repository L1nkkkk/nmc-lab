from learn import *


def run():
    for n in ["plate", "rock", "wall", "leather", "wave", "Corset", "BoomBox", "foil"]:
        for rate in [0, 1, 2]:
            for seed in [17, 43]:
                for tag in ["D", "DS", "F", "FS"]:
                    if (
                        n in ["plate", "rock"]
                        and rate == 1
                        and seed == 17
                        and tag != "DS"
                    ):
                        continue
                    write(n, tag, rate, seed)
            for tag in ["L", "I", "Q", "U"]:
                if (
                    n in ["plate", "rock"]
                    and rate == 1
                    and (tag != "Q" or n == "plate")
                ):
                    continue
                write(n, tag, rate)
            for foot in [None, (12, 8), (8, 6), (10, 5), (8, 4), (6, 4), (5, 4)]:
                if n in ["plate", "rock"] and rate == 1 and foot is None:
                    continue
                write(n, "T", rate, foot=foot)
        if n in ["wall", "leather", "wave"]:
            for rate in [0, 1, 2]:
                for seed in [17, 43]:
                    b = Path(f"streams/plate-F-{rate}-{seed}.s10").read_bytes()
                    write(n, "F", rate, seed, prior=parse(b)[2])
        if n in ["plate", "rock", "foil", "Corset"]:
            for tag in ["A", "AF", "AS", "C", "B", "F"]:
                if n not in ["plate", "rock"] and tag != "F":
                    write(n, tag)
                write(n, tag, protect=True)
            for seed in [17, 43]:
                for tag in ["A", "AF", "AS"]:
                    if n in ["plate", "rock"] and seed == 17:
                        continue
                    if seed == 43:
                        write(n, tag, 1, seed)


if __name__ == "__main__":
    run()
