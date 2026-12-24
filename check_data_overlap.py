import csv, sys
import numpy as np
import matplotlib.pyplot as plt

SMOOTH = 20  # 0.5s at 40hz

def load_csv(path):
    with open(path, "r", newline="") as f:
        vals = [float(r["current_mA"]) for r in csv.DictReader(f) if r.get("current_mA")]
    return np.asarray(vals, dtype=np.float32)

if len(sys.argv) < 3:
    print("usage: python check_data_overlap.py <file1.csv> <file2.csv>")
    sys.exit(1)

f1, f2 = sys.argv[1], sys.argv[2]
a, b = load_csv(f1), load_csv(f2)
ta, tb = np.arange(len(a)) / 40.0, np.arange(len(b)) / 40.0

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

ax1.plot(ta, a, label=f1, alpha=0.65)
ax1.plot(tb, b, label=f2, alpha=0.65)
ax1.set_title("Raw Current Overlay")
ax1.set_ylabel("mA")
ax1.legend()
ax1.grid(True, alpha=0.3)

k = np.ones(SMOOTH, dtype=np.float32) / SMOOTH
sa, sb = np.convolve(a, k, "valid"), np.convolve(b, k, "valid")
ax2.plot(ta[:len(sa)], sa, label=f1 + " smooth")
ax2.plot(tb[:len(sb)], sb, label=f2 + " smooth")
ax2.set_title("Smoothed Overlay")
ax2.set_xlabel("Time (s)")
ax2.set_ylabel("mA")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("results/overlay.png", dpi=150)
print("saved results/overlay.png")
