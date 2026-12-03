"""
Swap live/real time in the TEXT header of an already-combined .Spc (bytes 294:314) and save a new file.

Usage:  python fix_spc_times.py runs/combined.Spc [runs/combined_fixed.Spc] [--swap-floats]

The converter reads bytes 294:304 as LIVE time and 304:314 as REAL time. combineAll.py wrote them the other way round,
so live > real after conversion. This only swaps them if the file really is in that wrong state (first field > second).
--swap-floats also swaps the float pair at byte 90; use it only after checking against one original run.
"""
import struct
import sys
from pathlib import Path

args = [a for a in sys.argv[1:] if not a.startswith("--")]
swap_floats = "--swap-floats" in sys.argv
if not args:
    sys.exit(__doc__)
src = Path(args[0])
dst = Path(args[1]) if len(args) > 1 else src.with_name(src.stem + "_fixed.Spc")
if dst.resolve() == src.resolve():
    sys.exit("Refusing to overwrite the input file; choose a different output name.")

data = bytearray(src.read_bytes())
a, b = int(data[294:304].decode("ascii")), int(data[304:314].decode("ascii"))
f1, f2 = struct.unpack_from("<2f", data, 90)
print(f"text fields : bytes 294:304 = {a} s, bytes 304:314 = {b} s")
print(f"float pair at byte 90 : {f1:.1f}, {f2:.1f}")
if a <= b:
    sys.exit("First text field is not larger than the second: looks already correct (live <= real). Nothing changed.")

data[294:314] = f"{b:10d}{a:10d}".encode("ascii")           # live (smaller) first, real second
if swap_floats:
    struct.pack_into("<2f", data, 90, f2, f1)
dst.write_bytes(data)
print(f"Wrote {dst}: live = {b} s, real = {a} s, dead time = {100 * (a - b) / a:.2f}%")
