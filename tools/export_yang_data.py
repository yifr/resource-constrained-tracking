"""
Export the trials of Yang, Bill, Drugowitsch & Gershman (2021) to JSON.

Their repository (https://github.com/DrugowitschLab/motion-structure-identification) stores
each participant's trials as a stream of Python pickles, data/exp{1,2}/<pid>/<pid>_exp{1,2}.dat.
Unpickling can run arbitrary code, so this reads them with an unpickler that only allows the
numpy classes the files need, and refuses anything else.

    git clone https://github.com/DrugowitschLab/motion-structure-identification external/motion-structure-identification
    python3 -I tools/export_yang_data.py external/motion-structure-identification data/yang2021

Writes <out>/exp1.json (12 participants x 200 trials) and <out>/exp2.json (12 x 100). Each
trial: pid, trial, seed, permutation, ground_truth, choice, confidence, rt, t (s) and phi
(the three dots' angles per frame, radians, unwrapped over time: the first three columns of the stored state).
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ALLOWED = {("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
           ("numpy", "ndarray"), ("numpy", "dtype"),
           ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar")}


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in ALLOWED:
            raise pickle.UnpicklingError(f"refusing to load {module}.{name}")
        return super().find_class(module, name)


def trials(path):
    with open(path, "rb") as f:
        while True:
            try:
                yield SafeUnpickler(f).load()
            except EOFError:
                return


def scalar(x):
    return x.reshape(-1)[0] if hasattr(x, "reshape") else x


def r(x, nd):
    return round(float(x), nd)


def export(repo, exp):
    out = []
    root = Path(repo) / "data" / exp
    for pid in sorted((p.name for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=int):
        for k, tr in enumerate(trials(root / pid / f"{pid}_{exp}.dat")):
            out.append({"pid": int(pid), "trial": k, "seed": int(scalar(tr["seed"])),
                        "permutation": [int(i) for i in tr["permutation"]],
                        "ground_truth": str(tr["ground_truth"]), "choice": str(tr["choice"]),
                        "confidence": str(tr["confidence"]), "rt": r(tr["rt"], 6),
                        "t": [r(x, 5) for x in tr["t"]],
                        "phi": [[r(x, 5) for x in row] for row in np.unwrap(np.asarray(tr["φ"])[:, :3], axis=0)]})
    return out


def main(repo, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for exp in ("exp1", "exp2"):
        data = export(repo, exp)
        json.dump(data, open(outdir / f"{exp}.json", "w"))
        print(f"{exp}: {len(data)} trials from {len({d['pid'] for d in data})} participants -> {outdir / f'{exp}.json'}")


if __name__ == "__main__":
    main(*sys.argv[1:3])
