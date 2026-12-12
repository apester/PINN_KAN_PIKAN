"""Renders F3 and F4 as 200x200 viridis images (range 0.3-0.7) for Figure fig:fields of paper 2."""
from pathlib import Path
HERE = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(HERE))
from darcy import F3, F4
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from PIL import Image
n = 200; x = (np.arange(n) + 0.5) * 2 / n; X, Y = np.meshgrid(x, x)
cm = plt.get_cmap('viridis')
for name, f in (('F3', F3), ('F4', F4)):
    Z = (f(X, Y) - 0.3) / 0.4
    rgb = (cm(np.clip(Z, 0, 1))[::-1, :, :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).quantize(colors=64, method=Image.Quantize.MEDIANCUT).save(HERE / f'field_{name}.png', optimize=True)
