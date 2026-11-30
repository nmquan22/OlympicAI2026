"""Scratch sentence-pair and word-pair classification; grouped validation."""
import re
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix

class PairScorer(nn.Module):
    def __init__(self,vocab,mode,symmetric,classes,dim=96):
        super().__init__();self.mode=mode;self.symmetric=symmetric
        self.embedding=nn.Embedding(vocab,dim,padding_idx=0)
        if mode==2 or symmetric:
            self.gru=nn.GRU(dim,dim//2,batch_first=True,bidirectional=True)
        if mode==3 and not symmetric:
            self.position=nn.Embedding(288,dim);self.segment=nn.Embedding(2,dim)
            block=nn.TransformerEncoderLayer(dim,4,dim*3,.15,activation='gelu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
        width=dim if mode==3 and not symmetric else dim*(3 if symmetric else 4)
        self.head=nn.Sequential(nn.Linear(width,128),nn.GELU(),nn.Dropout(.2),nn.Linear(128,classes))
    def encode(self,x):
        h=self.embedding(x)
        if self.mode==3 or not self.symmetric:
            lengths=x.ne(0).sum(-1).clamp(min=1).cpu()
            p=nn.utils.rnn.pack_padded_sequence(h,lengths,batch_first=True,enforce_sorted=False)
            h,_=self.gru(p);h,_=nn.utils.rnn.pad_packed_sequence(h,batch_first=True,total_length=x.shape[1])
        return pooled(h,x.ne(0))
    def forward(self,a,b):
        if self.mode==3 and not self.symmetric:
            x=torch.cat([a,b],-1)
            segments=torch.cat([torch.zeros(a.shape[1]),torch.ones(b.shape[1])]).long().to(x.device)
            h=self.embedding(x)+self.position(torch.arange(x.shape[1],device=x.device))+self.segment(segments)
            h=self.encoder(h,src_key_padding_mask=x.eq(0));features=pooled(h,x.ne(0))
        else:
            u,v=self.encode(a),self.encode(b)
            features=torch.cat([u+v,(u-v).abs(),u*v],-1) if self.symmetric else torch.cat([u,v,(u-v).abs(),u*v],-1)
        return self.head(features)

def run_pair_task(task,run):
    sym=task=='polarity';classes=2 if sym else 3
    cfg=dict(idea={1:'Train-fold TF-IDF pair classifier',2:'Scratch BPE shared pair encoder',3:'Scratch BPE BiGRU symmetric relation scorer' if sym else 'Scratch segmented Transformer NLI cross-encoder'}[run],pretrained=False,epochs=40,budget_seconds=240,batch_size=96,vocab=4096)
    device,out,info=begin(task,run,cfg,cuda=run>1)
    root=data_root('polarity-aicc-round-7' if sym else 'scientific-facts-aicc-round-7')
    train=pd.read_csv(root/'train.csv').fillna('');test=pd.read_csv(root/'test.csv').fillna('')
    ac,bc=('w1','w2') if sym else ('claim','evidence')
    assert {ac,bc,'label'}.issubset(train)
    mapping={'SUPPORT':0,'CONTRADICT':1,'NOT_ENOUGH_INFO':2}
    labels=train.label.astype(int).to_numpy() if sym else train.label.map(mapping).to_numpy()
    assert not pd.isna(labels).any();labels=labels.astype(np.int64)
    groups=train.apply(lambda r:'\0'.join(sorted([str(r[ac]).lower(),str(r[bc]).lower()])),axis=1) if sym else train.claim.astype(str).str.lower().str.strip()
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=SEED).split(train,groups=groups))
    assert set(groups.iloc[tr]).isdisjoint(set(groups.iloc[va]))
    history=[]
    if run==1:
        vector=TfidfVectorizer(analyzer='char',ngram_range=(2,5),min_df=2,max_features=30000,sublinear_tf=True)
        vector.fit(list(train[ac].iloc[tr])+list(train[bc].iloc[tr]))
        def features(frame):
            a=vector.transform(frame[ac]);b=vector.transform(frame[bc]);delta=a-b;delta.data=np.abs(delta.data)
            return hstack([a+b,delta,a.multiply(b)] if sym else [a,b,delta,a.multiply(b)],format='csr')
        x=features(train);xt=features(test)
        model=LogisticRegression(C=2,max_iter=600,class_weight='balanced' if not sym else None).fit(x[tr],labels[tr])
        vp=model.predict_proba(x[va]);tp=model.predict_proba(xt)
        # Explicitly align classifier columns if a training group split lacks a class.
        va_full=np.zeros((len(va),classes));te_full=np.zeros((len(test),classes))
        va_full[:,model.classes_.astype(int)]=vp;te_full[:,model.classes_.astype(int)]=tp;vp,tp=va_full,te_full
        import pickle
        with (out/'model.pkl').open('wb') as f:pickle.dump((vector,model),f)
    else:
        tokenizer=bpe((str(train.iloc[i][c]) for i in tr for c in [ac,bc]),4096);tokenizer.save(str(out/'tokenizer.json'))
        limits=(24,24) if sym else (64,224)
        def encode(frame):return tuple(torch.tensor([ids(tokenizer,s,n) for s in frame[c]],dtype=torch.long) for c,n in zip([ac,bc],limits))
        all_features=encode(train);tf=encode(test);y=torch.tensor(labels,dtype=torch.long)
        model=PairScorer(tokenizer.get_vocab_size(),run,sym,classes).to(device)
        if sym:
            model.eval()
            with torch.no_grad():
                a,b=[x[:3].to(device) for x in all_features];assert torch.allclose(model(a,b),model(b,a),atol=2e-6)
            print('SYMMETRY_CANARY_PASS',flush=True)
        loader=DataLoader(TensorDataset(*(x[tr] for x in all_features),y[tr]),batch_size=96,shuffle=True)
        counts=np.bincount(labels[tr],minlength=classes);weights=torch.tensor(len(tr)/np.maximum(counts,1)/classes,dtype=torch.float32,device=device) if not sym else None
        optimizer=torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.01);scaler=torch.amp.GradScaler('cuda')
        @torch.inference_mode()
        def predict(features):
            model.eval();result=[]
            for a,b in DataLoader(TensorDataset(*features),batch_size=128):
                with amp(device):result.append(model(a.to(device),b.to(device)).float().cpu().numpy())
            return np.concatenate(result)
        best=-1;state=None;bad=0;tick=time.time()
        for epoch in range(cfg['epochs']):
            model.train();losses=[]
            for a,b,yb in loader:
                optimizer.zero_grad(set_to_none=True)
                with amp(device):loss=F.cross_entropy(model(a.to(device),b.to(device)),yb.to(device),weight=weights)
                scaler.scale(loss).backward();scaler.unscale_(optimizer);nn.utils.clip_grad_norm_(model.parameters(),1);scaler.step(optimizer);scaler.update();losses.append(float(loss.detach()))
            vp=predict(tuple(x[va] for x in all_features));pred=vp.argmax(-1)
            score=float(accuracy_score(labels[va],pred) if sym else f1_score(labels[va],pred,average='macro',labels=list(range(classes)),zero_division=0))
            history.append(dict(epoch=epoch+1,train_loss=float(np.mean(losses)),validation_score=score));print('EPOCH '+json.dumps(history[-1]),flush=True)
            if score>best:best=score;state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};bad=0
            else:bad+=1
            if bad>=6 or time.time()-tick>cfg['budget_seconds']:break
        model.load_state_dict(state);vp=predict(tuple(x[va] for x in all_features));tp=predict(tf);torch.save(state,out/'model.pt')
    pred=vp.argmax(-1);score=float(accuracy_score(labels[va],pred) if sym else f1_score(labels[va],pred,average='macro',labels=list(range(classes)),zero_division=0))
    np.save(out/'validation_logits.npy',vp);np.save(out/'test_logits.npy',tp)
    pd.DataFrame(dict(row_index=va,truth=labels[va],prediction=pred)).to_csv(out/'validation_predictions.csv',index=False)
    diagnostics=dict(confusion_matrix=confusion_matrix(labels[va],pred,labels=list(range(classes))).tolist(),validation_accuracy=float(accuracy_score(labels[va],pred)))
    if sym:
        seen=set(train.w1.iloc[tr])|set(train.w2.iloc[tr]);diagnostics['validation_pairs_with_unseen_word']=int(sum(a not in seen or b not in seen for a,b in zip(train.w1.iloc[va],train.w2.iloc[va])))
    print('PAIR_DIAGNOSTICS '+json.dumps(diagnostics),flush=True)
    sub=pd.DataFrame(dict(row_id=test.row_id,label=tp.argmax(-1).astype(int))) if sym else pd.DataFrame(dict(datapointID=test.id,answer=[list(mapping)[i] for i in tp.argmax(-1)]))
    return finish(info,out,dict(metric='accuracy' if sym else 'macro_F1',value=score,direction='maximize',samples=len(va),split='unordered_pair_group_holdout_20pct' if sym else 'claim_group_holdout_20pct'),sub,
                  dict(ids_unique=sub.iloc[:,0].is_unique,schema_valid=list(sub)==(['row_id','label'] if sym else ['datapointID','answer']),row_count=len(sub)),history,
                  artifacts=dict(weights='scratch',tokenizer_fit='training_fold_only',train_sha256=file_hash(root/'train.csv'),diagnostics=diagnostics))
