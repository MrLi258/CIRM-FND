"""Campaign safety/aggregation tests; no formal target model scores are used."""
import json
from pathlib import Path

import pytest
import yaml

from scripts import run_cirm_campaign as campaign
from scripts.report_cirm_campaign import aggregate


def test_campaign_count_and_reuse_full():
    configs = campaign.make_configs()
    assert len(configs) == 306
    assert sum(c['dataset'] == 'en3' for c in configs) == 9
    assert sum(c['model_id'] == 'plain_moe' for c in configs) == 27
    assert sum(c.get('ablation') == 'full' for c in configs) == 0
    assert all(c['run_stage'] == 'formal' and c['steps'] is None and c['max_train_samples'] is None for c in configs)
    identities = {(c['dataset'], c['model_id'], c.get('ablation'), c['target_domain'], c['seed']) for c in configs}
    assert len(identities) == 306


def test_archive_restore_exact_and_preserve_other_files(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, 'ROOT', tmp_path)
    rd = tmp_path / 'CIRM-FND' / 'outputs' / 'new_run'
    rd.mkdir(parents=True)
    (rd/'resolved_config.yaml').write_text(yaml.safe_dump({'campaign_id':'fixture'}))
    (rd/'metrics_target_test.json').write_text('{}')
    (rd/'reload_check.json').write_text('{"passed":true}')
    (rd/'unrelated.txt').write_text('preserve me')
    original = {'best.pt': bytes(range(256))*300, 'last.pt': bytes(range(255))*300, 'train_log.jsonl': b'{"step": 1}\n'}
    for name, data in original.items():
        (rd/name).write_bytes(data)
    metadata = campaign.archive_run(rd, 'fixture')
    assert metadata['archive_sha256'] == campaign.sha(rd/'checkpoints_and_training_log.zip')
    assert not any((rd/name).exists() for name in original)
    campaign.restore_run(rd)
    assert all((rd/name).read_bytes() == data for name,data in original.items())
    assert (rd/'unrelated.txt').read_text() == 'preserve me'
    with pytest.raises(AssertionError):
        campaign.archive_run(rd, 'different_campaign')


def test_resource_budget_stops_before_new_run():
    okay=dict(project_gib=20,free_disk_gib=80,active_checkpoint_gib=3,token_cache_gib=7,ram_available_gib=12)
    campaign.check_resources(okay)
    for key,value in [('project_gib',60),('free_disk_gib',25),('active_checkpoint_gib',25),('token_cache_gib',12),('ram_available_gib',5)]:
        with pytest.raises(AssertionError):
            campaign.check_resources(dict(okay, **{key:value}))


def test_aggregate_seed_domain_order_and_incomplete():
    records=[]
    for seed, values in [(2021,[.2,.8,.5]),(2022,[.4,.9,.5]),(2023,[.6,.9,.9])]:
        for target, value in zip(['a','b','c'],values):
            row=dict(dataset='en3',variant='full',seed=seed,target=target,macro_f1=value)
            row.update({k:value for k in ['accuracy','bce','auroc','real_precision','real_recall','real_f1','fake_precision','fake_recall','fake_f1']})
            records.append(row)
    group=aggregate(records)[0]
    assert group['complete'] and group['mean_macro_f1'] == pytest.approx((.5+.6+.8)/3)
    assert not aggregate(records[:-1])[0]['complete']
    with pytest.raises(AssertionError):
        aggregate(records+[records[0]])


def test_report_completed_job_integration_without_real_targets(tmp_path, monkeypatch):
    from scripts import report_cirm_campaign as report
    monkeypatch.setattr(report, 'ROOT', tmp_path)
    (tmp_path/'STATUS.md').write_text('Preserved previous status', encoding='utf-8')
    folder=tmp_path/'reports'/'fixture'
    (folder/'results').mkdir(parents=True)
    rd=tmp_path/'model'/'outputs'/'run'
    rd.mkdir(parents=True)
    cfg=dict(dataset='en3',model_id='cirm_fnd',target_domain='a',seed=2021,
             protocol='synthetic',profile='matched_frozen_v1',batch_size=32)
    manifest=dict(code_hash='fixture',git_base='fixture',jobs=[dict(job_id='job',cfg=cfg,track='main')])
    (folder/'campaign.json').write_text(json.dumps(manifest))
    (folder/'results'/'job.json').write_text(json.dumps(dict(status='completed',run_dir=str(rd),archive='synthetic.zip',archive_sha256='fixture')))
    metrics=dict(n=32,macro_f1=.5,accuracy=.5,bce=.7,auroc=.5,domain_macro_f1=.5,
                 step=2,precision=[.5,.5],recall=[.5,.5],f1=[.5,.5])
    files={'metrics_target_test.json':metrics,'metrics.json':metrics,
           'run_manifest.json':dict(identity=dict(code_hash='fixture'),train_n=32,val_n=32),
           'resource_usage.json':dict(elapsed_seconds=3,parameters=4,peak_reserved_gib=.1,ram_gib=.1),
           'training_diagnostics.json':dict(last_step=2,means={}),
           'archive.json':dict(archive_seconds=0),
           'reload_check.json':dict(passed=True,max_abs_logit_delta=0)}
    for name,value in files.items():(rd/name).write_text(json.dumps(value))
    progress=report.build_report(folder,state='running')
    assert progress['completed']==1
    assert 'Preserved previous status' in (tmp_path/'STATUS.md').read_text(encoding='utf-8')
    assert (folder/'EXPERIMENT_REPORT.md').is_file()
    assert not json.loads((folder/'aggregate.json').read_text(encoding='utf-8'))['complete']
