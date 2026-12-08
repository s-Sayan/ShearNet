"""The GPU-rendered pilot against the CPU-rendered one: same truth, the same
stamps to float32 rounding, the same measurements to within that.

    python compare_pilots.py OLD/merged.fits NEW/merged.fits
"""
import sys

import numpy as np
from astropy.io import fits

old, new = (fits.open(path) for path in sys.argv[1:3])
for name in old["TRUTH"].columns.names:
    x, y = old["TRUTH"].data[name], new["TRUTH"].data[name]
    if not np.array_equal(x, y, equal_nan=x.dtype.kind == "f"):
        print(f"TRUTH.{name} differs: the truth is drawn on the CPU and should not")
a, b = old["STAMP"].data["input_fingerprint"], new["STAMP"].data["input_fingerprint"]
scale = np.abs(a[..., :1]) / np.sqrt(53 * 53)  # a moved pixel shifts a projection this much
print("rendered stamps, max |fingerprint change| / (sum|x|/sqrt(npix)):  galaxy "
      f"{np.max(np.abs(b - a)[:, 0] / scale[:, 0]):.2e}  psf "
      f"{np.max(np.abs(b - a)[:, 1] / scale[:, 1]):.2e}  (a different image is ~1)")
for table in ("SHEARNET", "NGMIX"):
    x, y = old[table].data, new[table].data
    good = (x["flags_noshear"] == 0) & (y["flags_noshear"] == 0)
    d = np.abs(y["g_noshear"][good] - x["g_noshear"][good])
    print(f"{table}: flagged {np.sum(x['flags_noshear'] != 0)} -> "
          f"{np.sum(y['flags_noshear'] != 0)};  |delta g_noshear| median {np.median(d):.1e}, "
          f"max {np.max(d):.1e};  mean g_noshear {x['g_noshear'][good].mean(0)} -> "
          f"{y['g_noshear'][good].mean(0)}")
for label, catalog in (("old", old), ("new", new)):
    timing = {r["key"]: r["value"] for r in catalog["TIMING"].data}
    print(label, {k: v for k, v in timing.items() if k.startswith("render.")
                  or k in ("ngmix.prepare_task_seconds", "shearnet.predict_task_seconds",
                           "ngmix.render_seconds")})
