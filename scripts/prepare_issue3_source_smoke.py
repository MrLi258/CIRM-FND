"""CPU tokenizer-only coverage preflight; never loads target text or a model."""
import sys
from pathlib import Path
from types import SimpleNamespace, MethodType

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from cirm_attempts.assets import Roots, Split, bind_archive, now, read_json, write_json, digest, sha
from cirm_attempts.plan import configs
from cirm_attempts.runner import fixed_smoke_indices
from finetune_fulltext.encoding import OnlineEncoder


def main():
    from transformers import AutoTokenizer, AutoConfig
    import torch
    torch.set_num_threads(2)
    roots = Roots.create(CODE.parent / 'experiments')
    bind_archive(roots)
    result = dict(attempt_id='issue-3', observed_at=now(), device='cpu_tokenizer_only',
                  gpu_seconds=0, encoder_forward=False, target_records_read=False, datasets={})
    for job in configs(roots):
        cfg = job['cfg']
        if cfg['dataset'] in result['datasets']:
            continue
        lock = read_json(roots.asset / 'pretrained/encoders.lock.json')['zh' if cfg['dataset']=='weibo21' else 'en']
        path = roots.asset / lock['path']
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        config = AutoConfig.from_pretrained(path, local_files_only=True)
        window = config.max_position_embeddings - (config.pad_token_id + 1 if config.model_type=='roberta' else 0)
        special = tokenizer.num_special_tokens_to_add(pair=False)
        facade = SimpleNamespace(tokenizer=tokenizer, window=window, special=special, capacity=window-special)
        facade.tokenize = MethodType(OnlineEncoder.tokenize, facade)
        data = Split(roots, cfg, 'source_train', facade)
        ix = fixed_smoke_indices(data, facade)
        selected = [dict(sample_id=data.records[i]['sample_id'],domain=data.records[i]['domain'],
                         label=data.records[i]['class_id'],body_tokens=len(data.ids[i]),
                         crosses_encoder_window=len(data.ids[i])>facade.capacity) for i in ix]
        ids = [row['sample_id'] for row in selected]
        result['datasets'][cfg['dataset']] = dict(source_train_stats=data.stats(facade),
            window=window,capacity=facade.capacity, sample_ids=ids,sample_ids_sha256=digest(ids), samples=selected,
            source_domain_count=len(data.mapping), selected_domains=sorted({row['domain'] for row in selected}),
            selected_labels=sorted({row['label'] for row in selected}),
            source_train_only=True, encoder_revision=lock['revision'])
        print(cfg['dataset'], data.stats(facade), 'selected', len(ix), flush=True)
    result['passed'] = all(len(v['sample_ids'])==32 and v['selected_labels']==[0,1]
        and len(v['selected_domains'])==v['source_domain_count']
        and any(row['crosses_encoder_window'] for row in v['samples']) for v in result['datasets'].values())
    result['implementation_sources'] = {str(p.relative_to(CODE)):sha(p) for p in
        [Path(__file__),CODE/'finetune_fulltext/encoding.py',CODE/'cirm_attempts/runner.py',CODE/'cirm_attempts/assets.py']}
    write_json(roots.reports/'smoke_selection.json',result)
    print('selection coverage passed:',result['passed'])

if __name__ == '__main__':
    main()
