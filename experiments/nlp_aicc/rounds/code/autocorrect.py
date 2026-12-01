"""Aligned character correction. Fit train only; full-length CPU inference."""
from collections import Counter, defaultdict

def cer(truth,pred):
    try:from rapidfuzz.distance.Levenshtein import distance
    except ImportError:
        import subprocess,sys
        subprocess.check_call([sys.executable,'-m','pip','install','-q','rapidfuzz'])
        from rapidfuzz.distance.Levenshtein import distance
    return sum(distance(a,b) for a,b in zip(truth,pred))/max(1,sum(map(len,truth)))

class ContextCounts:
    def __init__(self,radius):self.radius=radius;self.unigram=defaultdict(Counter);self.context=defaultdict(Counter)
    def fit(self,pairs):
        r=self.radius
        for noisy,clean in pairs:
            assert len(noisy)==len(clean)
            padded='\0'*r+noisy+'\0'*r
            for i,(x,y) in enumerate(zip(noisy,clean)):
                self.unigram[x][y]+=1
                if r:self.context[padded[i:i+2*r+1]][y]+=1
        return self
    def predict(self,texts):
        out=[];r=self.radius
        for text in texts:
            padded='\0'*r+text+'\0'*r;chars=[]
            for i,x in enumerate(text):
                prior=self.unigram.get(x)
                if not prior:chars.append(x);continue
                counts=self.context.get(padded[i:i+2*r+1]) if r else None
                if counts:
                    total=sum(prior.values());candidates=prior.keys()|counts.keys()
                    y=max(candidates,key=lambda c:counts[c]+8*prior[c]/total)
                else:y=prior.most_common(1)[0][0]
                chars.append(y)
            out.append(''.join(chars))
        return out

class CharConv(nn.Module):
    def __init__(self,vocab):
        super().__init__();self.embedding=nn.Embedding(vocab,48,padding_idx=0)
        self.layers=nn.ModuleList([nn.Conv1d(48,48,5,padding=2*d,dilation=d) for d in [1,2,4,1]])
        self.head=nn.Conv1d(48,vocab,1)
    def forward(self,x):
        h=self.embedding(x).transpose(1,2);mask=x.ne(0)[:,None]
        for layer in self.layers:h=(h+F.gelu(layer(h)))*mask
        logits=self.head(h).transpose(1,2)
        return logits+F.one_hot(x,self.embedding.num_embeddings).to(logits.dtype)*2

def run_task(run):
    if run>=4:
        from urllib.request import urlopen
        url=f"https://raw.githubusercontent.com/nmquan22/OlympicAI2026/{SOURCE_COMMIT}/experiments/nlp_aicc/rounds/code/autocorrect_advanced.py"
        exec(compile(urlopen(url).read().decode(),'autocorrect_advanced.py','exec'),globals())
        return run_advanced(run)
    cfg=dict(idea={1:'Train-only character confusion channel',2:'Train-only noisy trigram context with smoothed backoff',3:'Scratch dilated character CNN; full-length overlapping CPU inference'}[run],pretrained=False,inference_device='CPU',inference_limit_seconds=250,chunk=256,stride=224,train_budget_seconds=180)
    device,out,info=begin('autocorrect',run,cfg,cuda=run==3)
    root=data_root('autocorrect-aicc-round-1-2')
    train=pd.read_csv(root/'train.csv',keep_default_na=False);test=pd.read_csv(root/'test.csv',keep_default_na=False)
    assert {'text','misspell'}.issubset(train) and 'misspell' in test
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SEED).split(train,groups=train.text))
    assert set(train.text.iloc[tr]).isdisjoint(set(train.text.iloc[va]))
    assert all(len(x)==len(y) for x,y in zip(train.misspell,train.text))
    truth=train.text.iloc[va].tolist();val_input=train.misspell.iloc[va].tolist();history=[]
    print('DATA_PREFLIGHT '+json.dumps(dict(train_rows=len(tr),validation_rows=len(va),test_rows=len(test),equal_length_training=True,test_statistics_used_for_fit=False)),flush=True)
    if run<3:
        model=ContextCounts(run-1).fit(zip(train.misspell.iloc[tr],train.text.iloc[tr]))
        vp=model.predict(val_input);tick=time.time();tp=model.predict(test.misspell.tolist());infer_seconds=time.time()-tick
        import pickle
        with (out/'model.pkl').open('wb') as f:pickle.dump(dict(unigram=dict(model.unigram),context=dict(model.context),radius=model.radius),f)
    else:
        chars=sorted(set(''.join(train.text.iloc[tr])+''.join(train.misspell.iloc[tr])));vocab={c:i+2 for i,c in enumerate(chars)};decode={i:c for c,i in vocab.items()}
        (out/'vocab.json').write_text(json.dumps(vocab))
        def enc(s):return [vocab.get(c,1) for c in s]
        chunks=[];targets=[]
        for noisy,clean in zip(train.misspell.iloc[tr],train.text.iloc[tr]):
            for start in range(0,max(1,len(noisy)),224):
                x=enc(noisy[start:start+256]);y=enc(clean[start:start+256])
                chunks.append(x+[0]*(256-len(x)));targets.append(y+[0]*(256-len(y)))
        x=torch.tensor(chunks,dtype=torch.long);y=torch.tensor(targets,dtype=torch.long)
        loader=DataLoader(TensorDataset(x,y),batch_size=128,shuffle=True,num_workers=0)
        model=CharConv(len(vocab)+2).to(device)
        @torch.inference_mode()
        def predict(texts,on_cpu=False):
            active=torch.device('cpu') if on_cpu else device;model.to(active).eval();result=[]
            # Overlapping windows, exact coverage; every source position is emitted once.
            for text in texts:
                starts=list(range(0,max(1,len(text)),224));xx=[]
                for start in starts:
                    row=enc(text[max(0,start-16):start+240]);xx.append(row+[0]*(256-len(row)))
                scores=model(torch.tensor(xx,dtype=torch.long,device=active)).float().cpu()
                answer=[]
                for k,start in enumerate(starts):
                    offset=min(start,16);length=min(224,len(text)-start)
                    best=scores[k,offset:offset+length].argmax(-1).tolist()
                    answer.extend(decode.get(c,text[start+j]) for j,c in enumerate(best))
                assert len(answer)==len(text);result.append(''.join(answer))
            return result
        optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.0001);scaler=torch.amp.GradScaler('cuda')
        best=float('inf');state=None;tick=time.time();bad=0
        for epoch in range(16):
            model.to(device).train();losses=[]
            for a,b in loader:
                optimizer.zero_grad(set_to_none=True)
                with amp(device):
                    logits=model(a.to(device));loss=F.cross_entropy(logits.flatten(0,1),b.to(device).flatten(),ignore_index=0)
                scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
                if time.time()-tick>cfg['train_budget_seconds']:break
            vp=predict(val_input);score=cer(truth,vp);history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_CER=score));print('EPOCH '+json.dumps(history[-1]),flush=True)
            if score<best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
            else:bad+=1
            if bad>=4 or time.time()-tick>cfg['train_budget_seconds']:break
        model.load_state_dict(state);vp=predict(val_input);tick=time.time();tp=predict(test.misspell.tolist(),on_cpu=True);infer_seconds=time.time()-tick
        torch.save(state,out/'model.pt')
    score=cer(truth,vp);assert infer_seconds<250 and len(tp)==len(test)
    pd.DataFrame(dict(row_index=va,truth=truth,prediction=vp)).to_csv(out/'validation_predictions.csv',index=False)
    baseline=cer(truth,val_input)
    worst=sorted(range(len(va)),key=lambda i:cer([truth[i]],[vp[i]]),reverse=True)[:5]
    print('AUTOCORRECT_ERRORS '+json.dumps([dict(row_index=int(va[i]),source=val_input[i][:160],truth=truth[i][:160],prediction=vp[i][:160]) for i in worst]),flush=True)
    sub=pd.DataFrame({'id':range(len(tp)),'corrected':tp})
    return finish(info,out,dict(metric='CER',value=score,direction='minimize',samples=len(va),split='clean_text_group_disjoint_15pct_seed42',uncorrected_CER=baseline),sub,
                  dict(ids_unique=True,schema_valid=list(sub)==['id','corrected'],row_count=len(sub),header=True,order_preserved=True,all_character_positions_covered=all(len(a)==len(b) for a,b in zip(tp,test.misspell))),history,header=True,
                  artifacts=dict(train_sha256=file_hash(root/'train.csv'),test_inference_cpu_seconds=infer_seconds,weights='scratch',token_unit='character_required_for_aligned_correction',test_fit=False))
