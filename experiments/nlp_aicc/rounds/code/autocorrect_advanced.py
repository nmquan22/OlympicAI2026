"""R04-R07: longer context, recurrent context, hybrid, conservative ensemble.

Executed after core.py and autocorrect.py. All vocabulary and parameters use the
same training fold as R01-R03. No leaderboard score is used for model selection.
"""

class ContextCorrector(nn.Module):
    def __init__(self, vocab_size, kind):
        super().__init__()
        self.kind=kind
        self.embedding=nn.Embedding(vocab_size,64,padding_idx=0)
        self.convs=nn.ModuleList([nn.Conv1d(64,64,5,padding=2*d,dilation=d)
                                  for d in ([1,2,4,8,4,1] if kind!='bigru' else [])])
        self.norms=nn.ModuleList([nn.LayerNorm(64) for _ in self.convs])
        self.dropout=nn.Dropout(.1)
        self.rnn=nn.GRU(64,64,batch_first=True,bidirectional=True) if kind!='long_cnn' else None
        self.head=nn.Linear(128 if self.rnn is not None else 64,vocab_size)

    def forward(self,x):
        h=self.embedding(x);mask=x.ne(0).unsqueeze(-1)
        for layer,norm in zip(self.convs,self.norms):
            update=F.gelu(layer(h.transpose(1,2)).transpose(1,2))
            h=norm(h+self.dropout(update))*mask
        if self.rnn is not None:
            # Packed recurrence prevents padding from changing reverse states.
            with torch.autocast(device_type=x.device.type,enabled=False):
                packed=nn.utils.rnn.pack_padded_sequence(h.float(),x.ne(0).sum(1).clamp(min=1).cpu(),batch_first=True,enforce_sorted=False)
                packed,_=self.rnn(packed)
                h,_=nn.utils.rnn.pad_packed_sequence(packed,batch_first=True,total_length=x.size(1))
        return self.head(h)+F.one_hot(x,self.embedding.num_embeddings).to(h.dtype)*2


def correction_windows(texts,vocab):
    windows=[];locations=[];lengths=list(map(len,texts))
    for row,text in enumerate(texts):
        for start in range(0,len(text),160):
            left=max(0,start-48);right=min(len(text),start+208)
            values=[vocab.get(c,1) for c in text[left:right]]
            windows.append(values+[0]*(256-len(values)))
            locations.append((row,start,start-left,min(160,len(text)-start)))
    x=torch.tensor(windows,dtype=torch.long) if windows else torch.empty((0,256),dtype=torch.long)
    return x,locations,lengths


@torch.inference_mode()
def correction_scores(models,texts,vocab,device):
    """Return top ids and probability improvement over copying, at every char."""
    x,locations,lengths=correction_windows(texts,vocab)
    ids_out=[np.zeros(n,dtype=np.int32) for n in lengths]
    delta_out=[np.zeros(n,dtype=np.float32) for n in lengths]
    coverage=[np.zeros(n,dtype=np.int8) for n in lengths]
    for model in models:model.to(device).eval()
    for start in range(0,len(x),128):
        batch=x[start:start+128].to(device);probs=None
        for model in models:
            values=model(batch).float().softmax(-1)
            probs=values/len(models) if probs is None else probs+values/len(models)
        best_p,best_i=probs.max(-1)
        copy_p=probs.gather(-1,batch.unsqueeze(-1)).squeeze(-1)
        top=best_i.cpu().numpy();delta=(best_p-copy_p).cpu().numpy()
        for j,(row,pos,offset,n) in enumerate(locations[start:start+len(batch)]):
            ids_out[row][pos:pos+n]=top[j,offset:offset+n]
            delta_out[row][pos:pos+n]=delta[j,offset:offset+n]
            coverage[row][pos:pos+n]+=1
    assert all(np.all(c==1) for c in coverage)
    return ids_out,delta_out


def decode_corrections(texts,scores,vocab,margin=0):
    decode={i:c for c,i in vocab.items()};top,delta=scores
    result=[]
    for text,indices,difference in zip(texts,top,delta):
        result.append(''.join(decode.get(int(i),c) if d>margin else c for c,i,d in zip(text,indices,difference)))
    assert all(len(a)==len(b) for a,b in zip(texts,result))
    return result


def correction_analysis(noisy,truth,predictions):
    counts=dict(characters=sum(map(len,truth)),original_errors=0,fixed_original_errors=0,introduced_errors=0,remaining_errors=0)
    errors=Counter()
    for source,target,prediction in zip(noisy,truth,predictions):
        for x,y,p in zip(source,target,prediction):
            counts['original_errors']+=x!=y
            counts['fixed_original_errors']+=x!=y and p==y
            counts['introduced_errors']+=x==y and p!=y
            counts['remaining_errors']+=p!=y
            if p!=y:errors[(p,y)]+=1
    return dict(aligned_character_counts=counts,common_prediction_truth_errors=[(a,b,n) for (a,b),n in errors.most_common(20)],note='Aligned character errors differ from Levenshtein CER; CER is the selection metric.')


def run_advanced(run):
    kinds={4:'long_cnn',5:'bigru',6:'cnn_bigru',7:'ensemble'}
    kind=kinds[run]
    cfg=dict(idea=kind,pretrained=False,embedding_dim=64,gru_hidden_per_direction=64,
             convolution_dilations=[1,2,4,8,4,1],chunk=256,inference_stride=160,
             inference_margin_chars=48,max_epochs=64,patience=8,train_budget_seconds=240,
             lr=.0015,inference_device='CPU',inference_limit_seconds=250,
             split='clean_text_group_disjoint_15pct_seed42',
             rationale='R03 still improved at epoch16; local ambiguity and false corrections need longer context and conservative decoding')
    device,out,info=begin('autocorrect',run,cfg,cuda=True)
    root=data_root('autocorrect-aicc-round-1-2')
    train=pd.read_csv(root/'train.csv',keep_default_na=False);test=pd.read_csv(root/'test.csv',keep_default_na=False)
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SEED).split(train,groups=train.text))
    assert set(train.text.iloc[tr]).isdisjoint(set(train.text.iloc[va]))
    assert all(len(a)==len(b) for a,b in zip(train.text,train.misspell))
    val_input=train.misspell.iloc[va].tolist();truth=train.text.iloc[va].tolist()
    chars=sorted(set(''.join(train.text.iloc[tr])+''.join(train.misspell.iloc[tr])))
    vocab={c:i+2 for i,c in enumerate(chars)}
    (out/'vocab.json').write_text(json.dumps(vocab))
    history=[];margin=0;models=[]
    if run<7:
        model=ContextCorrector(len(vocab)+2,kind).to(device)
        # Tiny structural checks before spending the training budget.
        model.eval();xx=torch.tensor([[2,3,4,0],[3,4,0,0]],device=device)
        with torch.no_grad():
            a=model(xx);b=model(F.pad(xx,(0,3)))
            assert a.shape==(2,4,len(vocab)+2) and torch.isfinite(a).all()
            assert torch.allclose(a[:,:3],b[:,:3],atol=2e-5,rtol=2e-4)
        print('ADVANCED_PREFLIGHT '+json.dumps({'run_id':info['run_id'],'shape_and_padding':True}),flush=True)
        chunks=[];targets=[]
        for source,target in zip(train.misspell.iloc[tr],train.text.iloc[tr]):
            for start in range(0,len(source),224):
                a=[vocab.get(c,1) for c in source[start:start+256]]
                b=[vocab.get(c,1) for c in target[start:start+256]]
                chunks.append(a+[0]*(256-len(a)));targets.append(b+[0]*(256-len(b)))
        loader=DataLoader(TensorDataset(torch.tensor(chunks),torch.tensor(targets)),batch_size=128,shuffle=True)
        optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.0001)
        use_amp=kind=='long_cnn';scaler=torch.amp.GradScaler('cuda',enabled=use_amp)
        tick=time.time();best=float('inf');best_state=None;bad=0
        for epoch in range(cfg['max_epochs']):
            model.to(device).train();losses=[]
            for a,b in loader:
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast('cuda',dtype=torch.float16,enabled=use_amp):
                    logits=model(a.to(device));loss=F.cross_entropy(logits.flatten(0,1),b.to(device).flatten(),ignore_index=0)
                scaler.scale(loss).backward();scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update()
                losses.append(float(loss.detach()))
                if time.time()-tick>cfg['train_budget_seconds']:break
            vp=decode_corrections(val_input,correction_scores([model],val_input,vocab,device),vocab)
            score=cer(truth,vp)
            history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_CER=score,train_and_validation_seconds=time.time()-tick))
            print('EPOCH '+json.dumps({'run_id':info['run_id'],**history[-1]}),flush=True)
            if score<best:
                best=score;bad=0;best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:bad+=1
            if bad>=cfg['patience'] or time.time()-tick>cfg['train_budget_seconds']:break
        assert best_state is not None
        model.load_state_dict(best_state);models=[model]
        torch.save({'kind':kind,'state_dict':best_state,'vocab':vocab},out/'model.pt')
        vp=decode_corrections(val_input,correction_scores(models,val_input,vocab,device),vocab)
    else:
        cfg.update(ensemble_runs=['R04','R05','R06'],ensemble_weights=[1/3]*3,copy_margin_candidates=[0,.1,.2,.3],calibration_uses_validation=True)
        for r in [4,5,6]:
            state=torch.load(out.parent/f'R{r:02d}'/'model.pt',map_location='cpu',weights_only=True)
            assert state['vocab']==vocab
            model=ContextCorrector(len(vocab)+2,state['kind']);model.load_state_dict(state['state_dict']);models.append(model)
        val_scores=correction_scores(models,val_input,vocab,device)
        candidates=[]
        for m in cfg['copy_margin_candidates']:
            predictions=decode_corrections(val_input,val_scores,vocab,m)
            candidates.append((cer(truth,predictions),m,predictions))
        score,margin,vp=min(candidates,key=lambda x:(x[0],x[1]))
        cfg['selected_copy_margin']=margin
        history=[dict(copy_margin=m,validation_CER=v) for v,m,_ in candidates]
        (out/'ensemble.json').write_text(json.dumps(cfg,indent=2))
    tick=time.time()
    tp=decode_corrections(test.misspell.tolist(),correction_scores(models,test.misspell.tolist(),vocab,torch.device('cpu')),vocab,margin)
    inference_seconds=time.time()-tick
    assert len(tp)==len(test) and inference_seconds<250
    analysis=correction_analysis(val_input,truth,vp)
    (out/'validation_error_analysis.json').write_text(json.dumps(analysis,indent=2))
    pd.DataFrame(dict(row_index=va,truth=truth,prediction=vp)).to_csv(out/'validation_predictions.csv',index=False)
    print('AICC_ERROR_ANALYSIS '+json.dumps({'run_id':info['run_id'],**analysis}),flush=True)
    sub=pd.DataFrame({'id':range(len(tp)),'corrected':tp})
    checks=dict(ids_unique=sub.id.is_unique,schema_valid=list(sub)==['id','corrected'],row_count=len(sub),header=True,order_preserved=True,all_character_positions_covered=True)
    return finish(info,out,dict(metric='CER',value=cer(truth,vp),direction='minimize',samples=len(va),split=cfg['split'],uncorrected_CER=cer(truth,val_input)),sub,checks,history,
                  artifacts=dict(train_sha256=file_hash(root/'train.csv'),test_inference_cpu_seconds=inference_seconds,weights='scratch',test_fit=False,ensemble=run==7,calibrated_on_validation=run==7))
