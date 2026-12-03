"""Activate the reviewed optional patch on one already-loaded evaluation host."""
from functools import lru_cache
import hashlib
from importlib import util
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import MethodType

from models.ct_v41 import attention, decoder


def _load_module(name, path):
    spec = util.spec_from_file_location('models.ct_v41._experimental_' + name, path)
    module = util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=1)
def implementations():
    if hasattr(attention, '_experimental_restore'):
        # Standalone isolated checkout to which fa2_restore.patch was applied directly.
        return attention, decoder
    with TemporaryDirectory(prefix='v41-eval-restore-') as root:
        folder = Path(root)/'models/ct_v41'
        folder.mkdir(parents=True)
        for module, expected in [(attention, 'bdef1dbec82d047e3909c4a154c34657f07d838f'),
                                 (decoder, '54f07a4427b3691c1b0dc19bfefc8027fce26feb')]:
            path = Path(module.__file__)
            raw = path.read_bytes().replace(b'\r\n', b'\n')
            blob = b'blob ' + str(len(raw)).encode() + b'\0' + raw
            if hashlib.sha1(blob).hexdigest() != expected:
                raise ValueError(f'unrecognized {path.name}; re-review the experimental patch')
            (folder/path.name).write_bytes(raw)
        subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '--quiet', '-p1', '-i',
                        str(Path(__file__).with_name('fa2_restore.patch'))], cwd=root, check=True)
        impl = _load_module('attention', folder/'attention.py')
        # External masks and masks from the host's unchanged decoder use the original type.
        impl.ValidityMask = attention.ValidityMask
        return impl, _load_module('decoder', folder/'decoder.py')


def enable(host):
    if host.training or any(m.training for m in host.modules()):
        raise ValueError('load the checkpoint and call eval() before enabling experimental FA2 restore')
    cores = [m for m in host.modules() if isinstance(m, attention.EfficientAttention)]
    if len(cores) != 9 or any(m.backend != 'fa2_varlen' for m in cores):
        raise ValueError('expected nine registered FA2 cores')
    attn, dec = implementations()
    target = host.tracker.decoder
    target._attention_mask = MethodType(dec.SharedHypothesisDecoder._attention_mask, target)
    target.eval_fa2_restore = True
    counters = dict(calls=0, failed=0)
    for m in cores:
        m.eval_restore_counts = counters
        m.forward = MethodType(attn.EfficientAttention.forward, m)
    return counters
