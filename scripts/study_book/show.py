"""Put the textures drawn by one or more training runs next to real ones.
python show.py run1.npz [run2.npz ...]   ->  writes <run1>.png next to the first file and prints its path"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import materials

plt.rcParams["font.family"] = "Apple SD Gothic Neo"   # shortcut: Mac font; change it when running on the PC
files = [Path(f) for f in sys.argv[1:]]
assert files, "npz 파일을 하나 이상 준다"
x, y = materials.dataset(2, seed=5)
groups = [("진짜 그림", lambda k: x[y == k])]
for f in files:
    final = np.load(f)["final"]                      # 20 images: 5 per material, in material order
    groups.append((f.stem, lambda k, d=final: d[k * 5:k * 5 + 2]))
fig, ax = plt.subplots(4, 2 * len(groups), figsize=(2.75 * len(groups), 5.9), dpi=130, squeeze=False)
for k in range(4):
    for c, (title, get) in enumerate(groups):
        for j, im in enumerate(get(k)):
            a = ax[k, c * 2 + j]
            a.imshow(np.asarray(im).squeeze(), cmap="gray", vmin=-1, vmax=1, interpolation="nearest")
            a.set_xticks([]); a.set_yticks([])
            for s in a.spines.values(): s.set_visible(False)
            if k == 0 and j == 0: a.set_title(title, fontsize=11, loc="left", pad=8)
    ax[k, 0].set_ylabel(materials.NAMES[k], fontsize=12, rotation=0, labelpad=22, va="center")
plt.subplots_adjust(left=0.2 / len(groups), right=0.995, top=0.93, bottom=0.01, wspace=0.04, hspace=0.06)
out = files[0].with_suffix(".png")
fig.savefig(out, facecolor="white")
print(out.resolve())
