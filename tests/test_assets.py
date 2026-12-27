"""Offline checks for checkpoint integrity and isolation of the Hub cache."""
import os
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock

import pytest

from maskcommit.models import lavida_o, maskgit

ROOT = Path(__file__).resolve().parents[1]


def test_checkpoint_integrity_before_loading(tmp_path, monkeypatch):
    name = 'test.ckpt'
    raw = b'example checkpoint'
    monkeypatch.setitem(maskgit._CHECKPOINTS, name, sha256(raw).hexdigest())
    (tmp_path / name).write_bytes(raw)
    assert maskgit._load_asset(tmp_path, name, lambda stream: stream.read()) == raw
    (tmp_path / name).write_bytes(raw + b'!')
    loader = Mock()
    with pytest.raises(ValueError, match='SHA256'):
        maskgit._load_asset(tmp_path, name, loader)
    loader.assert_not_called()


def test_restricted_checkpoint_loader(monkeypatch):
    load = Mock()
    monkeypatch.setattr(maskgit.torch, 'load', load)
    stream = object()
    maskgit._checkpoint(stream)
    load.assert_called_once_with(stream, map_location='cpu', weights_only=True)


def test_reject_wrong_imagenet_reference(tmp_path):
    src, dst = tmp_path / 'source.pt', tmp_path / 'ref.npz'
    src.write_bytes(b'incomplete')
    p = subprocess.run([sys.executable, str(ROOT / 'scripts/convert_imagenet_stats.py'), str(src), str(dst)],
                       capture_output=True, text=True)
    assert p.returncode and 'Unexpected ImageNet statistics hash' in p.stderr
    assert not dst.exists()


def test_lavida_download_isolated_and_repeatable(tmp_path):
    # Simulate snapshot_download offline, including a preexisting shared cache.
    home = tmp_path / 'shared'
    home.mkdir()
    stamp = home / 'main'
    stamp.write_text('unchanged')
    weights = tmp_path / 'weights'
    weights.mkdir()
    script = weights / 'download_weights.sh'
    shutil.copy(ROOT / 'weights/download_weights.sh', script)
    (tmp_path / 'huggingface_hub.py').write_text("""
from pathlib import Path

def snapshot_download(repo, revision, allow_patterns, **kwargs):
    if 'local_dir' in kwargs:
        path = Path(kwargs['local_dir']) / 'vqvae' / 'config.json'
    else:
        folder = Path(kwargs['cache_dir']) / ('models--' + repo.replace('/', '--'))
        name = 'tokenizer_config.json' if repo.startswith('GSAI') else 'config.json'
        path = folder / 'snapshots' / revision / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{}')
""")
    env = dict(os.environ, PYTHON=sys.executable, PYTHONPATH=str(tmp_path),
               HF_HOME=str(home), HF_HUB_CACHE=str(home), HF_HUB_OFFLINE='1')
    for _ in range(2):
        subprocess.run(['bash', str(script), 'lavida_o'], cwd=tmp_path, env=env, check=True)
    assert list(home.iterdir()) == [stamp] and stamp.read_text() == 'unchanged'
    for repo, (revision, name) in lavida_o.AUX_SNAPSHOTS.items():
        folder = weights / 'lavida_aux' / ('models--' + repo.replace('/', '--'))
        assert (folder / 'refs/main').read_text() == revision
        assert (folder / 'snapshots' / revision / name).is_file()
    main = weights / 'lavida_aux' / ('models--' + lavida_o.HF_REPO.replace('/', '--'))
    assert (main / 'snapshots' / lavida_o.HF_REVISION).samefile(weights / 'lavida_o')
