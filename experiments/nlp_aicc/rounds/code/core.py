"""Evidence-first runner for remaining AICC NLP rounds; no external weights."""
import contextlib, gc, hashlib, json, math, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from tokenizers import Tokenizer, models, trainers, pre_tokenizers

SEED=42

def seed_all():
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(SEED)
    torch.set_num_threads(2)

def data_root(slug):
    for p in [Path('/kaggle/input/competitions')/slug,Path('/kaggle/input')/slug]:
        if p.is_dir():return p
    raise FileNotFoundError('Attach competition '+slug)

def begin(task,run,cfg,cuda=True):
    seed_all();device=torch.device('cuda:0' if cuda else 'cpu')
    if cuda:
        assert torch.cuda.is_available() and 'T4' in torch.cuda.get_device_name(0)
        torch.cuda.reset_peak_memory_stats()
    out=Path('/kaggle/working')/task/f'R{run:02d}';out.mkdir(parents=True,exist_ok=True)
    info=dict(task=task,run_id=f'R{run:02d}',config=cfg,seed=SEED,
              device=torch.cuda.get_device_name(0) if cuda else 'CPU',
              source_commit=globals().get('SOURCE_COMMIT'),started=time.time())
    print('AICC_NEW_START '+json.dumps(info),flush=True)
    return device,out,info

def finish(info,out,metric,sub,checks,history=None,header=True,artifacts=None):
    assert checks['schema_valid'] and checks['ids_unique'] and checks['row_count']==len(sub)>0
    sub.to_csv(out/'submission.csv',index=False,header=header)
    report={**info,'status':'completed','elapsed_seconds':time.time()-info['started'],
            'validation':metric,'submission_checks':checks,'history':history or [],
            'artifacts':artifacts or {},'leaderboard_public':None,'leaderboard_private':None}
    report.pop('started');report['peak_gpu_memory_mb']=torch.cuda.max_memory_allocated()/1024**2 if info['device']!='CPU' else 0
    (out/'report.json').write_text(json.dumps(report,indent=2))
    print('AICC_NEW_RESULT '+json.dumps(report),flush=True)
    return report

def bpe(texts,vocab=4096):
    t=Tokenizer(models.BPE(unk_token='[UNK]'));t.pre_tokenizer=pre_tokenizers.Whitespace()
    t.train_from_iterator(texts,trainers.BpeTrainer(vocab_size=vocab,min_frequency=2,special_tokens=['[PAD]','[UNK]','[CLS]','[SEP]']))
    return t

def ids(t,text,n,tail=False):
    values=t.encode(str(text)).ids
    values=(values[-n:] if tail else values[:n]) or [1]
    return values+[0]*(n-len(values))

def amp(device):
    return torch.autocast('cuda',dtype=torch.float16) if device.type=='cuda' else contextlib.nullcontext()

def pooled(h,mask):
    valid=mask.unsqueeze(-1)
    return (h*valid).sum(-2)/valid.sum(-2).clamp(min=1)

def file_hash(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def run_remaining(task,runs,source_commit):
    from urllib.request import urlopen
    modules={'autocorrect':'autocorrect','essay-gap':'essay_gap','polarity':'pair_tasks','scientific-facts':'pair_tasks','shuffled':'shuffled','put-the-sounds-back-together':'sounds','alakazam':'alakazam'}
    base=f'https://raw.githubusercontent.com/nmquan22/OlympicAI2026/{source_commit}/experiments/nlp_aicc/rounds/code/'
    sources={name:urlopen(base+name+'.py').read().decode() for name in ['core',modules[task]]}
    reports=[]
    for run in runs:
        ns={'__name__':'aicc_remaining','SOURCE_COMMIT':source_commit}
        for name,source in sources.items():exec(compile(source,name+'.py','exec'),ns)
        report=ns['run_pair_task'](task,run) if task in ('polarity','scientific-facts') else ns['run_task'](run)
        reports.append(report)
        ns.clear();del ns;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    manifest=dict(task=task,source_commit=source_commit,completed=reports)
    (Path('/kaggle/working')/task/'batch_manifest.json').write_text(json.dumps(manifest,indent=2))
    print('AICC_NEW_BATCH '+json.dumps(manifest),flush=True)
    return manifest
