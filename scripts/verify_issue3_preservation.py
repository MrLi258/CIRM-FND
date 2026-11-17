"""Compare protected old source/checkpoints with the intake snapshot; read-only."""
from pathlib import Path
import hashlib
import json
import subprocess
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parents[1]

def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def main():
    preflight = json.loads((ROOT/'reports/issue-3/asset_preflight.json').read_text('utf-8'))
    observations = []
    for name, expected in preflight['protected_files'].items():
        observations.append(dict(path=name, expected=expected, actual=sha(name), kind='protected_source'))
    for fold in preflight['folds']:
        best = fold['historical_best']
        if best['state']=='retained_local':
            observations.append(dict(path=best['path'],expected=best['sha256'],actual=sha(best['path']),kind='historical_best'))
    asset_root = preflight['asset_root']
    old_head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=asset_root,text=True).strip()
    status = subprocess.check_output(['git','status','--short'],cwd=asset_root,text=True)
    result = dict(observed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  old_worktree_head=old_head, expected_old_worktree_head=preflight['old_worktree_head'],
                  old_worktree_status=status, status_note='Old live progress files may continue changing under their original queue.',
                  observations=observations,
                  passed=old_head==preflight['old_worktree_head'] and all(v['expected']==v['actual'] for v in observations),
                  checkpoint_backup_claim=False, cuda_access=False)
    (ROOT/'reports/issue-3/preservation_check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=result['passed'],protected_objects=len(observations),old_head=old_head)))

if __name__=='__main__':
    main()
