from common.io import *
from common.data import select_records
from common.training import config
def test_all_folds_disjoint():
    for path in (ROOT/'data/splits').rglob('manifest.json'):
        m=read_json(path)
        if m['protocol']=='upstream_seen_domain':continue
        rr={k:rows(path.parent/(k+'.jsonl')) for k in ['source_train','source_val','target_test']}
        for key in ['sample_id','group_id']:
            sets=[{r[key] for r in items} for items in rr.values()];assert not sets[0]&sets[1];assert not sets[0]&sets[2];assert not sets[1]&sets[2]
        assert all(r['domain']!=m['target'] for k in ['source_train','source_val'] for r in rr[k])
        for k,h in m['id_hashes'].items():assert sha(path.parent/(k+'.ids'))==h
def test_target_denied_and_seed_invariant():
    import pytest
    c=config('CIRM-FND/configs/smoke.yaml');before=select_records(c,'source_train');c['seed']=999
    assert before==select_records(c,'source_train')
    with pytest.raises(ValueError):select_records(c,'target_test')
