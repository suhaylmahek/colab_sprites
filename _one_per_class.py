import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SPRITE_CLASSES = ['hero', 'non-hero', 'food', 'spell', 'side-facing']

imgs = np.load(os.path.join(HERE, "sprites_1788_16x16.npy"))
labels = np.load(os.path.join(HERE, "sprite_labels_nc_1788_16x16.npy"))

idx = [int(np.argmax(labels[:, c])) for c in range(len(SPRITE_CLASSES))]

fig, axes = plt.subplots(1, len(SPRITE_CLASSES), figsize=(2 * len(SPRITE_CLASSES), 2.4))
for ax, i, name in zip(axes, idx, SPRITE_CLASSES):
    ax.imshow(imgs[i], interpolation="nearest")
    ax.set_title(name, fontsize=10)
    ax.axis("off")
fig.suptitle("One sprite per class")
plt.tight_layout()

out = os.path.join(HERE, "one_per_class.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
print("saved", out)
