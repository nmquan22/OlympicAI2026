"""Audit executed evidence for the separate remaining-round ledger.

CPU statistical baselines and structure recovery are allowed here. A prepared
source file or an active Kaggle version is never counted as a completed run.
"""
import json
import math
import re
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/nlp_aicc/rounds'


def executed_results(directory):
    records={}
    for path in sorted(directory.glob('executed*.ipynb')):
        notebook=json.loads(path.read_text())
        for cell in notebook.get('cells',[]):
            for output in cell.get('outputs',[]):
                text=output.get('text',[])
                if isinstance(text,list):text=''.join(text)
                for line in text.splitlines():
                    for prefix in ['AICC_NEW_RESULT ','AICC_CONVERTED_RESULT ']:
                        if line.startswith(prefix):
                            report=json.loads(line[len(prefix):])
                            records[(report['run_id'],report['source_commit'])]=report
    return records


def main():
    queue=json.loads((BASE/'QUEUE.json').read_text())
    completed=[];errors=[]
    for item in queue['items']:
        directory=BASE/item['id'];evidence=executed_results(directory) if directory.exists() else {}
        for path in sorted(directory.glob('R*/report.json')):
            report=json.loads(path.read_text());key=(report['run_id'],report['source_commit'])
            try:
                assert report['status']=='completed'
                assert re.fullmatch(r'[0-9a-f]{40}',report['source_commit'])
                checks=report['submission_checks']
                assert checks['schema_valid'] is True and checks['ids_unique'] is True and checks['row_count']>0
                metric=report['validation'];value=metric['value']
                no_gold=item['id']=='alakazam' and metric.get('gold_available') is False
                if no_gold:assert value is None and metric['samples']==0
                else:
                    assert isinstance(value,(float,int)) and math.isfinite(value)
                    assert metric['samples']>0
                assert key in evidence,'missing executed notebook result'
                if no_gold:assert evidence[key]['validation']['value'] is None
                else:assert abs(evidence[key]['validation']['value']-value)<1e-12
                assert evidence[key]['config']==report['config']
                assert report['artifacts'].get('test_fit') is not True
                scored=report.get('leaderboard_public') is not None
                if scored:
                    assert report.get('submission_status')=='Complete (after deadline)'
                    assert math.isfinite(report['leaderboard_public'])
                completed.append(dict(task=item['id'],run_id=report['run_id'],device=report['device'],validation=value,scored=scored))
            except (AssertionError,KeyError,TypeError) as exc:
                errors.append(dict(path=str(path.relative_to(ROOT)),error=str(exc)))
    result=dict(status='passed' if not errors else 'failed',completed_configurations=len(completed),scored_submissions=sum(r['scored'] for r in completed),
                previous_completed_configurations=queue['previous_completed_configurations'],
                total_completed_configurations=queue['previous_completed_configurations']+len(completed),
                total_scored_submissions=queue['previous_scored_submissions']+sum(r['scored'] for r in completed),
                prepared_or_running_excluded=True,runs=completed,errors=errors)
    (BASE/'AUDIT.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='runs'}))
    if errors:raise SystemExit(1)


if __name__=='__main__':main()
