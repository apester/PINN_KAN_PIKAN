"""Where the PIKAN data live.

Default: the Colab/Pikan folder that contains this paper2 folder, i.e. the Google Drive layout
(My Drive/Colab/Pikan on the Mac, /content/drive/MyDrive/Colab/Pikan in Colab).
Override with the environment variable PIKAN_ROOT, e.g. when running from a GitHub clone:
    PIKAN_ROOT="$HOME/Library/CloudStorage/GoogleDrive-<account>/My Drive/Colab/Pikan" python stop2.py
"""
import os
from pathlib import Path

def pikan_root():
    env = os.environ.get('PIKAN_ROOT')
    root = Path(env).expanduser() if env else Path(__file__).resolve().parents[2]
    if not (root / 'v10' / 'results').is_dir():
        raise FileNotFoundError(f'No v10/results under {root}. Set PIKAN_ROOT to your Colab/Pikan folder.')
    return root

def results_dir():
    return pikan_root() / 'v10' / 'results'
