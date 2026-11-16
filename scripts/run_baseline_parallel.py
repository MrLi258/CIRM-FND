"""Apply an audited scheduling-only amendment to the immutable baseline campaign."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts import run_baseline_campaign as b
from common.io import read_json,sha

def validate(policy,manifest):
    assert policy['campaign_sha256']==sha(b.FOLDER/'campaign.json')
    assert policy['training_code_hash']==manifest['code_hash']
    assert policy['wrapper_sha256']==sha(Path(__file__))
    assert policy['benchmark_sha256']==sha(b.FOLDER/'parallel_expansion/summary.json')
    assert policy['workers'] in (2,3,4)
    assert policy['workers']==read_json(b.FOLDER/'parallel_expansion/summary.json')['recommended_workers']

def main():
    manifest=b.prepare();b.verify(manifest,True)
    policy=read_json(b.FOLDER/'parallel_expansion/execution_amendment.json')
    validate(policy,manifest)
    workers=policy['workers']
    original=b.report
    def report(*args,**kwargs):
        progress=original(*args,**kwargs)
        progress.update(workers=workers,execution_amendment='parallel_expansion/execution_amendment.json')
        b.core.atomic_json(b.FOLDER/'progress.json',progress)
        p=b.FOLDER/'EXPERIMENT_REPORT.md'
        text=p.read_text(encoding='utf-8').replace('当前两个作业完成后暂停','当前已开始作业完成后暂停').replace('最多双任务',f'最多 {workers} 个并发任务')
        text+='\n本轮调度修订：parallel_expansion/execution_amendment.json；仅调整并发数，原始队列、配置、训练源码身份不变。\n'
        p.write_text(text,encoding='utf-8')
        return progress
    b.report=report
    b.execute(manifest,workers)
if __name__=='__main__':main()
