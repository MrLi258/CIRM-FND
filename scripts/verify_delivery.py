import sys,csv,torch,hashlib,zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
from common.training import code_hash,build,select_records,encoder_identity,device_for
from common.modules import TextModel

def main():
    import argparse
    argparse.ArgumentParser().parse_args();matrix=list(csv.DictReader((ROOT/'reports/REPRODUCIBILITY_MATRIX.csv').open(encoding='utf-8-sig')));assert len(matrix)==12 and all(r['real_data_smoke_passed']=='True' for r in matrix)
    for r in matrix:
        rd=ROOT/r['run_dir'];assert (ROOT/r['checkpoint']).is_file()
        for name in ['last.pt','train_log.jsonl','metrics.json','predictions_source_val.jsonl','resolved_config.yaml','parameter_updates.json','reload_check.json','cache_online_check.json']:assert (rd/name).is_file(),(r['model_id'],name)
        assert read_json(rd/'reload_check.json')['passed'] and read_json(rd/'cache_online_check.json')['real_pretrained_loaded']
    smoke=list(csv.DictReader((ROOT/'reports/SMOKE_RESULTS.csv').open(encoding='utf-8-sig')));abl={r['ablation'] for r in smoke if r['model_id']=='cirm_fnd' and r['real_data_smoke_passed']=='True' and r['ablation']};assert abl=={'disentangled_moe','prediction_consistency','routing_consistency','full'}
    pilots=list(csv.DictReader((ROOT/'reports/PILOT_RESULTS.csv').open(encoding='utf-8-sig')));assert {r['model_id'] for r in pilots}=={'erm','plain_moe','cirm_fnd'}
    cirm_pilot=None
    for r in pilots:
        rd=ROOT/r['run_dir'];logs=rows(rd/'train_log.jsonl');assert len(logs)==100 and logs[-1]['step']==100
        if r['model_id']=='cirm_fnd':
            assert all(x['auxiliary_scale']==0 for x in logs[:10]);assert logs[10]['auxiliary_scale']==.05 and logs[29]['auxiliary_scale']==1 and logs[-1]['auxiliary_scale']==1
            for k in ['weighted_domain_specific','weighted_domain_adv','weighted_route','weighted_prediction','weighted_specialization']:assert any(abs(x[k])>0 for x in logs[30:]),k
            cirm_pilot=rd
    protected=[{'path':r['Path'],'unchanged':sha(r['Path'])==r['Hash'].lower()} for r in read_json(ROOT/'reports/original_files.json')];assert all(r['unchanged'] for r in protected)
    assert not list(ROOT.glob('*/outputs/**/metrics_target_test.json')) and read_json(ROOT/'reports/FORMAL_AGGREGATE.json')['formal_target_runs']==0
    checks=['HARDWARE_CHECK','PROTOCOL_CHECK','RUN_AUDIT','PHASE_RESUME_CHECK','CURRENT_CODE_RELOAD_CHECK','ENCODER_RESOURCE_PROBE','FORMAL_COMPONENT_PROBES','DISK_USAGE','TEST_RESULTS']
    assert all(read_json(ROOT/'reports'/(name+'.json'))['passed'] for name in checks)
    queues={s:read_json(ROOT/'reports/queues'/s/'queue.json') for s in ['full_weibo21_dg','full_en3_dg','full_cirm_ablations']};assert [q['runs'] for q in queues.values()]==[270,90,297]
    for q in queues.values():assert q['code_hash']==code_hash() and not q['target_scores_read']
    assert queues['full_weibo21_dg']['checkpoint_budget_passed'] and queues['full_en3_dg']['checkpoint_budget_passed'] and not queues['full_cirm_ablations']['checkpoint_budget_passed']
    assert all(read_json(ROOT/'reports/queues'/f'full_cirm_ablations_shard{i}of3/queue.json')['checkpoint_budget_passed'] for i in range(3))
    ck=torch.load(cirm_pilot/'best.pt',map_location='cpu',weights_only=False);cfg=ck['cfg'];head=build(cfg);head.load_state_dict(ck['model']);lock=encoder_identity(cfg);model=TextModel(head,str(ROOT/lock['path'])).to(device_for('auto'));model.train();assert not model.encoder.training and model.head.training
    rr=select_records(cfg,'source_val')[:2];probabilities=model.predict_texts([r['text'] for r in rr]);assert len(probabilities)==2 and all(0<=x<=1 for x in probabilities)
    write_json(ROOT/'reports/PUBLIC_TEXT_INTERFACE_CHECK.json',{'passed':True,'model':'cirm_fnd','source_sample_ids':[r['sample_id'] for r in rr],'probabilities':probabilities,'inputs':'only article strings, no domain or label','frozen_encoder_eval_under_train':True})
    result={'passed':True,'models':12,'progressive_ablations':4,'source_pilots':3,'pilot_steps_each':100,'formal_target_evaluations':0,'checks':checks,'code_hash':code_hash(),'original_files':protected,'formal_queue_runs':{s:q['runs'] for s,q in queues.items()}}
    write_json(ROOT/'reports/DELIVERY_CHECK.json',result)
    status=ROOT/'STATUS.md';text=status.read_text(encoding='utf-8');history=text.split('## 实施历史（按时间保留）',1)[1]
    current='# 实施状态 — 2026-11-09\n\nP0–P7 本轮默认范围已完成，最终交付审计通过。完整证据见 reports/IMPLEMENTATION_REPORT.md、REPRODUCIBILITY_MATRIX.csv、RUN_INDEX.json 和 DELIVERY_CHECK.json。\n\n| 阶段 | 状态 | 实际证据 |\n|---|---|---|\n| P0 | 完成 | 原文件 hash 不变；Method 公式对齐；RTX 5060 Ti 实际 CUDA FP32/BF16/FP16 更新 |\n| P1 | 完成 | 中英文真实权重；14 份 split manifest；真实辅助输入 |\n| P2 | 完成 | ERM/TextCNN/BiGRU/PlainMoE 各 20-step smoke＋源验证＋独立 reload |\n| P3 | 完成 | EANN/VREx/GroupDRO/CIRM 各 20-step smoke；机制测试 |\n| P4 | 完成 | MDFEND 已知域参考、M3FEND 额外输入参考；memory/LNN 恢复 |\n| P5 | 完成 | DEAR 两阶段 6 步；MERMAID 全 66 个训练阶段 198 步；真实断点对照 |\n| P6 | 完成 | 四渐进消融；三个 100-step pilot；正式 batch 分阶段校准；270/90/297 队列 dry-run |\n| P7 | 完成 | 18 项测试通过；实际命令、日志、checkpoint、差异、阻塞与续跑入口齐全 |\n\n校准设置：local_rtx5060ti_16gb；torch 2.7.1+cu128；FP32 计算，FP16 缓存；提取 B=16，smoke B=16，pilot B=32。多阶段单域专家 B=16，门控／DEAR 正式资源探测 B=32；逐阶段参数见 calibration JSON。\n\n未执行：正式多折多种子与真实目标评估（用户要求本次仅生成检查队列）；英文十模型 DG smoke；finetune/AMP 训练轨道。当前 12 模型无运行阻塞；全消融 checkpoint 预算超过 25 GiB，已检查三个 99-run shard，后续需归档策略。DG politics 未用于训练／配对／选模／smoke 调试；reference 严格单列。\n\n下一步实用命令见根 README、各模型 README 与 reports/IMPLEMENTATION_REPORT.md；不要重新下载已有 hash 验证资产。\n\n## 实施历史（按时间保留）'
    status.write_text(current+history,encoding='utf-8')
    files=sorted(list((ROOT/'common').glob('*.py'))+list((ROOT/'scripts').glob('*.py'))+list((ROOT/'tests').glob('*.py'))+list((ROOT/'configs').rglob('*.yaml'))+[ROOT/'README.md',ROOT/'STATUS.md'])
    for r in matrix:files+=list((ROOT/r['directory']).glob('*.py'))+list((ROOT/r['directory']).rglob('*.yaml'))+list((ROOT/r['directory']).glob('README.md'))+list((ROOT/r['directory']/'docs').glob('*.md'))
    manifest=[{'path':str(p.relative_to(ROOT)),'sha256':sha(p)} for p in sorted(set(files)) if 'outputs' not in p.parts];key=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();archive=ROOT/'reports/code'/('delivery_'+key+'.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for item in manifest:z.write(ROOT/item['path'],item['path'])
    write_json(ROOT/'reports/SOURCE_TREE_MANIFEST.json',{'code_hash':code_hash(),'tree_hash':key,'archive':str(archive.relative_to(ROOT)),'files':manifest});print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
