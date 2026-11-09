import json,pytest
from scripts.run_suite import finalize_formal
from scripts.collect_results import summarize

def test_formal_evaluation_waits_for_source_selection(tmp_path):
    calls=[]
    def fake_runner(command,check):
        assert json.loads((tmp_path/'protocol_frozen.json').read_text())['source_selection_completed']
        assert command[-2:]==['--split','target_test'] and check
        calls.append(command)
    queue=tmp_path/'queue.json';queue.write_text('{}')
    with pytest.raises(AssertionError):finalize_formal(tmp_path,queue,'test',fake_runner)
    assert not calls
    (tmp_path/'best.pt').write_bytes(b'fixture');(tmp_path/'metrics.json').write_text('{}')
    finalize_formal(tmp_path,queue,'test',fake_runner)
    assert len(calls)==1

def test_formal_aggregation_weights_domains_before_seeds():
    records=[]
    for seed,scores in [(2021,[.2,.8,.5]),(2022,[.4,.9,.5]),(2023,[.6,.9,.9])]:
        for domain,score in zip(['a','b','c'],scores):
            records.append(dict(model_id='fixture',implementation_variant='test',dataset='en3',protocol='synthetic',profile='matched_frozen_v1',ablation='',seed=seed,target_domain=domain,macro_f1=score))
    r=summarize(records)[0]
    assert r['complete_3seed_campaign'] and abs(r['mean_macro_f1']-(.5+.6+.8)/3)<1e-10
    assert abs(r['worst_domain_macro_f1']-.4)<1e-10 and r['std_across_seed_means']>0
