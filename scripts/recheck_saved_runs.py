import sys,subprocess,os
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from common.io import *
from common.training import code_hash

def main():
    import argparse
    argparse.ArgumentParser(description='Explicit independent source-only code compatibility checks').parse_args();results=[]
    for marker in sorted(ROOT.glob('*/outputs/**/reload_check.json')):
        rd=marker.parent;command=[sys.executable,str(ROOT/'scripts/evaluate_run.py'),'--run-dir',str(rd),'--reload-check','--allow-code-change'];log=rd/'reload_compatibility_process.log'
        with log.open('w',encoding='utf-8') as f:r=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,PYTHONIOENCODING='utf-8'))
        result={'command':subprocess.list2cmdline(command),'returncode':r.returncode,'log':str(log)}
        with (ROOT/'reports/EXECUTED_COMMANDS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(result)+'\n')
        assert r.returncode==0,log.read_text(encoding='utf-8')[-4000:]
        results.append({'run_dir':str(rd.relative_to(ROOT)),**read_json(rd/'reload_check.json')});print(rd.parts[-8],rd.name,'passed',flush=True)
    write_json(ROOT/'reports/CURRENT_CODE_RELOAD_CHECK.json',{'passed':True,'runtime_code_hash':code_hash(),'runs':results})
if __name__=='__main__':main()
