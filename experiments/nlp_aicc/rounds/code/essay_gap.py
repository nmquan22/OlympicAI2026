"""Shared candidate scoring: pooled context, recurrent context, cross encoder."""
class EssayScorer(nn.Module):
    def __init__(self,vocab,mode,dim=96):
        super().__init__();self.mode=mode;self.embedding=nn.Embedding(vocab,dim,padding_idx=0)
        if mode==2:self.gru=nn.GRU(dim,dim//2,batch_first=True,bidirectional=True)
        if mode==3:
            self.pos=nn.Embedding(228,dim);self.segment=nn.Embedding(3,dim)
            layer=nn.TransformerEncoderLayer(dim,4,dim*3,.15,batch_first=True,norm_first=True,activation='gelu')
            self.encoder=nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
            self.head=nn.Sequential(nn.Linear(dim,96),nn.GELU(),nn.Dropout(.15),nn.Linear(96,1))
        else:self.head=nn.Sequential(nn.Linear(dim*7,192),nn.GELU(),nn.Dropout(.2),nn.Linear(192,1))
    def encode(self,x):
        h=self.embedding(x)
        if self.mode==2:
            lens=x.ne(0).sum(-1).clamp(min=1).cpu()
            packed=nn.utils.rnn.pack_padded_sequence(h,lens,batch_first=True,enforce_sorted=False)
            encoded,_=self.gru(packed);h,_=nn.utils.rnn.pad_packed_sequence(encoded,batch_first=True,total_length=x.shape[1])
        return pooled(h,x.ne(0))
    def forward(self,before,option,after):
        b,c,w=option.shape
        if self.mode==3:
            a=before[:,None].expand(-1,c,-1);z=after[:,None].expand(-1,c,-1)
            x=torch.cat([a,option,z],-1).reshape(b*c,-1)
            segment=torch.cat([torch.zeros(a.shape[-1]),torch.ones(w),torch.full((z.shape[-1],),2)]).long().to(x.device)
            h=self.embedding(x)+self.pos(torch.arange(x.shape[-1],device=x.device))+self.segment(segment)
            h=self.encoder(h,src_key_padding_mask=x.eq(0));v=pooled(h,x.ne(0));return self.head(v).view(b,c)
        a=self.encode(before)[:,None].expand(-1,c,-1);z=self.encode(after)[:,None].expand(-1,c,-1)
        o=self.encode(option.flatten(0,1)).view(b,c,-1)
        return self.head(torch.cat([a,o,z,(a-o).abs(),(z-o).abs(),a*o,z*o],-1)).squeeze(-1)

def run_task(run):
    cfg=dict(idea={1:'Shared deep-averaging context-option scorer from scratch',2:'Shared packed BiGRU context-option scorer',3:'Scratch segmented Transformer cross-encoder with equal token budgets'}[run],pretrained=False,bpe_vocab=4096,epochs=24,budget_seconds=240,learning_rate=.0008,batch_size=64)
    device,out,info=begin('essay-gap',run,cfg);root=data_root('essay-gap-aicc-round-2')
    train=pd.read_csv(root/'train.csv').fillna('');test=pd.read_csv(root/'test.csv').fillna('')
    assert {'before','after','label','opt_0','opt_1','opt_2','opt_3'}.issubset(train)
    # Identical contexts stay together even if their options/labels differ.
    groups=train.before.astype(str)+'\n'+train.after.astype(str)
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=SEED).split(train,groups=groups))
    cols=['before','after']+[f'opt_{i}' for i in range(4)]
    tokenizer=bpe((str(train.iloc[i][c]) for i in tr for c in cols),4096);tokenizer.save(str(out/'tokenizer.json'))
    def encode(frame):
        # Retain text nearest the gap, preserve a budget for each option and after-context.
        a=np.array([ids(tokenizer,x,80,tail=True) for x in frame.before]);z=np.array([ids(tokenizer,x,80) for x in frame.after])
        o=np.array([[ids(tokenizer,r[f'opt_{i}'],64) for i in range(4)] for _,r in frame.iterrows()])
        return tuple(torch.from_numpy(x).long() for x in [a,o,z])
    features=encode(train);tf=encode(test);y=torch.tensor(train.label.to_numpy(),dtype=torch.long)
    assert y.min()>=0 and y.max()<4
    model=EssayScorer(tokenizer.get_vocab_size(),run).to(device)
    with torch.no_grad():
        model.eval();sample=[x[:2].to(device) for x in features];normal=model(*sample);perm=torch.tensor([2,0,3,1],device=device)
        swapped=model(sample[0],sample[1][:,perm],sample[2]);assert torch.allclose(normal[:,perm],swapped,atol=2e-5)
    print('CANDIDATE_PERMUTATION_CANARY_PASS',flush=True)
    loader=DataLoader(TensorDataset(*(x[tr] for x in features),y[tr]),batch_size=64,shuffle=True)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01);scaler=torch.amp.GradScaler('cuda')
    @torch.inference_mode()
    def predict(f):
        model.eval();out=[]
        for batch in DataLoader(TensorDataset(*f),batch_size=96):
            with amp(device):out.append(model(*(x.to(device) for x in batch)).float().cpu())
        return torch.cat(out).numpy()
    best=-1;state=None;bad=0;history=[];tick=time.time()
    for epoch in range(cfg['epochs']):
        model.train();losses=[]
        for a,o,z,label in loader:
            optimizer.zero_grad(set_to_none=True)
            with amp(device):loss=F.cross_entropy(model(a.to(device),o.to(device),z.to(device)),label.to(device))
            scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
        vp=predict(tuple(x[va] for x in features));score=float(f1_score(y[va].numpy(),vp.argmax(-1),average='macro',labels=[0,1,2,3],zero_division=0))
        history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_macro_F1=score));print('EPOCH '+json.dumps(history[-1]),flush=True)
        if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
        else:bad+=1
        if bad>=5 or time.time()-tick>cfg['budget_seconds']:break
    model.load_state_dict(state);vp=predict(tuple(x[va] for x in features));tp=predict(tf)
    np.save(out/'validation_logits.npy',vp);np.save(out/'validation_labels.npy',y[va].numpy());np.save(out/'test_logits.npy',tp)
    pd.DataFrame(dict(row_index=va,truth=y[va].numpy(),prediction=vp.argmax(-1))).to_csv(out/'validation_predictions.csv',index=False)
    torch.save(state,out/'model.pt');sub=pd.DataFrame(dict(sampleID=test.sampleID,answer=tp.argmax(-1)))
    print('ERROR_DIAGNOSTICS '+json.dumps(dict(wrong=int((vp.argmax(-1)!=y[va].numpy()).sum()),validation_accuracy=float(accuracy_score(y[va].numpy(),vp.argmax(-1))))),flush=True)
    return finish(info,out,dict(metric='macro_F1',value=best,direction='maximize',samples=len(va),split='context_group_disjoint_15pct_seed42'),sub,
                  dict(ids_unique=sub.sampleID.is_unique,schema_valid=list(sub)==['sampleID','answer'],row_count=len(sub),labels_valid=bool(sub.answer.between(0,3).all())),history,
                  artifacts=dict(weights='scratch',tokenizer_fit='training_fold_only',train_sha256=file_hash(root/'train.csv'),candidate_permutation_canary=True,pretrained_reference='bert-base-uncased reference uses different weight condition'))
