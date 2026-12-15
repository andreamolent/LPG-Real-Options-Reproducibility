"""Replay archived plotting inputs, compare PNG pixels, preserve original artwork."""
from pathlib import Path
import os
import subprocess
import sys
import tempfile
import numpy as np
from PIL import Image

root = Path(__file__).resolve().parent
reference = root.parents[1] / 'manuscript' / 'figures'
names = ('boundaries97', 'entry_margin95', 'mileage97', 'regions98')
with tempfile.TemporaryDirectory(prefix='lpg_figures_') as tmp:
    subprocess.run([sys.executable, str(root / 'plot99.py')], check=True,
                   env={**os.environ, 'LPG_FIGURE_OUT': tmp})
    for name in names:
        generated = Path(tmp) / (name + '.png')
        a = np.asarray(Image.open(generated).convert('RGBA'))
        b = np.asarray(Image.open(reference / generated.name).convert('RGBA'))
        if a.shape != b.shape:
            raise AssertionError(f'{name}: shape mismatch {a.shape} vs {b.shape}')
        count = int(np.count_nonzero(np.any(a != b, axis=2)))
        print(f'{name}: {a.shape[1]} x {a.shape[0]}, differing pixels={count}')
        if count:
            raise AssertionError(f'{name}: rendering differs; check plotting/TeX versions')
        pdf = Path(tmp) / (name + '.pdf')
        assert pdf.stat().st_size > 0 and pdf.open('rb').read(5) == b'%PDF-'
print('PASS: all four archived PNGs reproduced; generated PDFs present.')
