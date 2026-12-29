from analysis import *

for k in sorted((ROOT / "data").glob("0*.npz")) + sorted(
    (ROOT / "data").glob("[12]*.npz")
):
    run(k.stem, 49, 41, 1, "fine")
