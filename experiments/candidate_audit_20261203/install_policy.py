"""在指定提交的隔离执行副本中装入冻结权重的 Test 参数。"""
from pathlib import Path
import hashlib
import shutil
import subprocess
import sys


def main(repo, original):
    base = repo / 'models/ct_v41'
    if repo.resolve() == original.resolve() or (repo / '.git').exists():
        raise ValueError('use a new git archive extraction')
    edits = {
        'model.py': [
            ('valid[:, 3] & (local_vote.relative_gain > 0.)',
             'valid[:, 3] & policy.choose(local_vote, verification)'),
            ('quality_ok = trusted_score >= .5', 'quality_ok = trusted_score >= policy.TAU_T'),
            ('(count >= 3) & quality_ok', '(count >= policy.N_MIN) & quality_ok')],
        'verification.py': [("pool['probability'][:, None] >= .5", "pool['probability'][:, None] >= policy.TAU_FG")],
        'data.py': [('(probs >= .5)', '(probs >= policy.TAU_FG)'),
                    ('count >= self.v41_config.v41_min_support', 'count >= policy.N_MIN'),
                    ('score >= self.v41_config.v41_trust_threshold', 'score >= policy.TAU_T')]}
    prepared = {}
    for name, changes in edits.items():
        path = base / name
        source = subprocess.check_output(['git', '-C', str(original), 'show',
                   '7e4c514:models/ct_v41/' + name])
        if path.read_bytes() != source:
            raise ValueError(f'original source mismatch: {path}')
        code = source.decode('utf8')
        for left, right in changes:
            expected = 2 if name == 'verification.py' else 1
            if code.count(left) != expected:
                raise ValueError((path, left))
            code = code.replace(left, right)
        offset = code.index('import torch')
        prepared[path] = code[:offset] + 'from . import candidate_audit_policy as policy\n' + code[offset:]
    shutil.copyfile(Path(__file__).with_name('policy.py'), base / 'candidate_audit_policy.py')
    for path, code in prepared.items():
        path.write_text(code, encoding='utf8')
        print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))

