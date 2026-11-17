"""Read-only intake audit; no CUDA, model load, or old workspace writes."""
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone, timedelta

CODE = Path(__file__).resolve().parents[1]
ASSETS = CODE.parent / 'experiments'
REPORT = CODE / 'reports/issue-3'
BASE = 'c483208d46bef1f2e6d46e8f4fa29020b446d766'

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def main():
    folds = []
    for run in ['000_weibo21_cirm_fnd_disasters_2021', '027_en3_cirm_fnd_covid_2021']:
        historic = CODE / 'reports/finetune_fulltext_20261113/completed_records_20261117/finetune_fulltext_v1' / run / 'run_manifest.json'
        saved = json.loads(historic.read_text('utf-8-sig'))
        cfg, identity = saved['cfg'], saved['identity']
        split = ASSETS / 'data/splits' / cfg['dataset'] / cfg['protocol'] / cfg['target_domain']
        checks = []
        for name, expected in identity['split'].items():
            p = split / name
            actual = sha(p) if p.is_file() else None
            checks.append(dict(kind='split', path=str(p), expected=expected, actual=actual, passed=expected == actual))
        enc = identity['encoder']
        for name, expected in enc['assets'].items():
            p = ASSETS / enc['path'] / name
            actual = sha(p) if p.is_file() else None
            checks.append(dict(kind='encoder', path=str(p), expected=expected, actual=actual, passed=expected == actual))
        old_best = ASSETS / 'outputs/finetune_fulltext_v1' / run / 'best.pt'
        folds.append(dict(dataset=cfg['dataset'], protocol=cfg['protocol'], target=cfg['target_domain'], encoder=enc,
            historic_manifest=str(historic.relative_to(CODE)), checks=checks,
            historical_best=dict(path=str(old_best), state='retained_local' if old_best.is_file() else 'not_retained',
                                 bytes=old_best.stat().st_size if old_best.is_file() else None,
                                 sha256=sha(old_best) if old_best.is_file() else None,
                                 reused_for_issue3=False)))
    paths = list((ASSETS / 'finetune_fulltext').glob('*.py')) + list((ASSETS / 'reports/dual_domain_20261112/runtime_source').rglob('*.py'))
    paths += [ASSETS / 'START_FINETUNE_FULLTEXT.cmd', CODE / 'CIRM-FND/champion.yaml']
    protected = {str(p):sha(p) for p in sorted(paths) if p.is_file()}
    result = dict(attempt_id='issue-3', task_revision=1, base_commit=BASE,
        observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        code_root=str(CODE), asset_root=str(ASSETS), archive_root=str(CODE / 'reports/dual_domain_20261112/runtime_source'),
        old_worktree_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ASSETS,text=True).strip(),
        free_bytes=shutil.disk_usage(ASSETS).free, folds=folds,
        passed=all(c['passed'] for f in folds for c in f['checks']),
        protected_files=protected,
        target_access='Only target file hashes checked; no target records parsed or used.',
        cuda_access=False)
    REPORT.mkdir(parents=True, exist_ok=True)
    dest = REPORT / 'asset_preflight.json'
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'],folds=[dict(dataset=f['dataset'],checks=len(f['checks']),historical_best=f['historical_best']['state']) for f in folds],report=str(dest))))

if __name__ == '__main__':
    main()
