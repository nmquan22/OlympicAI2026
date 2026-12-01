"""Directed fragment links with train-only pair scoring and constrained decoding.

Schema verified against the public Anton Ingorokva Kaggle baseline. The real
competition data remains a required preflight before these prepared runs count.
"""
import re
from scipy.optimize import linear_sum_assignment
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression


def fragment_features(a,b,panels):
    ax1,ay1,ax2,ay2=map(float,a['box']);bx1,by1,bx2,by2=map(float,b['box'])
    aw,ah=max(ax2-ax1,1e-6),max(ay2-ay1,1e-6)
    bw,bh=max(bx2-bx1,1e-6),max(by2-by1,1e-6)
    acx,acy=(ax1+ax2)/2,(ay1+ay2)/2;bcx,bcy=(bx1+bx2)/2,(by1+by2)/2
    iw=max(0,min(ax2,bx2)-max(ax1,bx1));ih=max(0,min(ay2,by2)-max(ay1,by1))
    def panel_id(x,y):
        candidates=[]
        for i,p in enumerate(panels):
            box=p['box'] if isinstance(p,dict) else p
            l,t,r,bot=box
            if l<=x<=r and t<=y<=bot:candidates.append(((r-l)*(bot-t),i))
        return min(candidates)[1] if candidates else -1
    ap,bp=panel_id(acx,acy),panel_id(bcx,bcy)
    at,bt=str(a['text']),str(b['text']);sa,sb=set(at),set(bt)
    jaccard=len(sa&sb)/max(1,len(sa|sb))
    return [ax1,ay1,ax2,ay2,bx1,by1,bx2,by2,aw,ah,bw,bh,
            bcx-acx,bcy-acy,abs(bcx-acx),abs(bcy-acy),math.hypot(bcx-acx,bcy-acy),
            iw/aw,iw/bw,ih/ah,ih/bh,iw*ih/(aw*ah+bw*bh-iw*ih+1e-8),
            math.log(bw/aw),math.log(bh/ah),bx1-ax2,by1-ay2,
            float(ap==bp and ap!=-1),float(ap==-1),float(bp==-1),len(at),len(bt),jaccard,
            float(at==bt),float(bool(at and bt) and at[-1]==bt[0]),
            sum('\u30a0'<=c<='\u30ff' for c in at)/max(1,len(at)),
            sum('\u30a0'<=c<='\u30ff' for c in bt)/max(1,len(bt))]


def page_pairs(page,training=False,rng=None):
    fragments=page['fragments'];panels=page.get('panels',[])
    assert len({f['id'] for f in fragments})==len(fragments)
    pairs=[];features=[];labels=[]
    for i,a in enumerate(fragments):
        destinations=[j for j in range(len(fragments)) if j!=i]
        if training and len(destinations)>13:
            positive=[j for j in destinations if fragments[j]['id']==a['next']]
            negative=[j for j in destinations if j not in positive]
            destinations=positive+rng.choice(negative,size=min(12,len(negative)),replace=False).tolist()
        for j in destinations:
            b=fragments[j];pairs.append((a['id'],b['id']))
            features.append(fragment_features(a,b,panels))
            if training:labels.append(int(a['next']==b['id']))
    return pairs,np.asarray(features,dtype=np.float32).reshape(-1,36),np.asarray(labels,dtype=np.int64)


def first_cycle(links):
    finished=set()
    for start in links:
        if start in finished:continue
        path=[];where={};node=start
        while node in links and node not in finished:
            if node in where:return path[where[node]:]
            where[node]=len(path);path.append(node);node=links[node]
        finished.update(path)
    return []


def decode_links(ids,pairs,probabilities,threshold,assignment=False):
    if not pairs:return {}
    probabilities=np.clip(np.asarray(probabilities),1e-6,1-1e-6)
    gains=np.log(probabilities/(1-probabilities))-math.log(threshold/(1-threshold))
    if not assignment:
        links={};taken=set()
        for k in np.argsort(-gains):
            a,b=pairs[k]
            if gains[k]<=0:break
            if a in links or b in taken:continue
            node=b
            while node in links:node=links[node]
            if node==a:continue
            links[a]=b;taken.add(b)
    else:
        n=len(ids);index={v:i for i,v in enumerate(ids)}
        matrix=np.full((n,2*n),-1e6);matrix[:,n:]=0
        for (a,b),gain in zip(pairs,gains):matrix[index[a],index[b]]=float(gain)
        for _ in range(n*n+1):
            rows,cols=linear_sum_assignment(matrix,maximize=True)
            links={ids[i]:ids[j] for i,j in zip(rows,cols) if j<n and matrix[i,j]>0}
            cycle=first_cycle(links)
            if not cycle:break
            weakest=min(cycle,key=lambda a:matrix[index[a],index[links[a]]])
            matrix[index[weakest],index[links[weakest]]]=-1e6
        else:raise RuntimeError('cycle removal did not terminate')
    assert not first_cycle(links) and len(set(links.values()))==len(links)
    assert all(a!=b for a,b in links.items())
    return links


def link_f1(pages,links):
    truth={f['id']:f['next'] for page in pages for f in page['fragments'] if f['next']!='none'}
    correct=sum(truth.get(a)==b for a,b in links.items())
    return 2*correct/max(1,len(truth)+len(links))


def run_task(run):
    assert run in [1,2,3]
    cfg=dict(idea={1:'directed_pair_logistic_greedy',2:'directed_pair_catboost_greedy',3:'same_catboost_assignment_dummy_none_cycle_cuts'}[run],
             kind='tabular_pair_training' if run<3 else 'decoder_ablation',pretrained=False,
             negative_sample_per_source=12,threshold_grid=[.05,.1,.2,.3,.4,.5,.6,.7,.8],validation='provided_validation_pages',test_fit=False)
    device,out,info=begin('put-the-sounds-back-together',run,cfg,cuda=False)
    root=data_root('put-the-sounds-back-together-aicc-round-12')
    candidates=[p.parent for p in root.rglob('train.json') if (p.parent/'validation.json').exists() and (p.parent/'test.json').exists()]
    assert len(candidates)==1,'inspect actual data layout before training'
    base=candidates[0]
    train,validation,test=[json.loads((base/(split+'.json')).read_text()) for split in ['train','validation','test']]
    for pages in [train,validation,test]:
        assert isinstance(pages,list)
        all_ids=[f['id'] for page in pages for f in page['fragments']]
        assert len(set(all_ids))==len(all_ids)
        for page in pages:
            for f in page['fragments']:
                assert len(f['box'])==4 and 'text' in f
    if run==3:
        from catboost import CatBoostClassifier
        model=CatBoostClassifier();model.load_model(str(out.parent/'R02'/'model.cbm'))
    else:
        rng=np.random.default_rng(SEED);samples=[page_pairs(p,True,rng) for p in train]
        x=np.concatenate([s[1] for s in samples]);y=np.concatenate([s[2] for s in samples]);assert set(y)=={0,1}
        print('PAIR_DATA '+json.dumps(dict(rows=len(y),positives=int(y.sum()),features=x.shape[1])),flush=True)
        if run==1:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=400,class_weight='balanced',random_state=SEED)).fit(x,y)
            import pickle
            with (out/'model.pkl').open('wb') as f:pickle.dump(model,f)
        else:
            from catboost import CatBoostClassifier
            model=CatBoostClassifier(iterations=700,depth=7,learning_rate=.06,loss_function='Logloss',auto_class_weights='Balanced',thread_count=4,random_seed=SEED,verbose=False).fit(x,y)
            model.save_model(str(out/'model.cbm'))
    def score_pages(pages):
        result=[]
        for page in pages:
            pairs,x,_=page_pairs(page)
            probs=model.predict_proba(x)[:,1] if len(x) else np.empty(0)
            result.append((page,pairs,probs))
        return result
    validation_scores=score_pages(validation)
    def decode_all(pages_scores,threshold):
        links={}
        for page,pairs,probs in pages_scores:
            ids=[f['id'] for f in page['fragments']]
            links.update(decode_links(ids,pairs,probs,threshold,assignment=run==3))
        return links
    history=[]
    for threshold in cfg['threshold_grid']:
        links=decode_all(validation_scores,threshold)
        history.append(dict(threshold=threshold,validation_link_F1=link_f1(validation,links)))
    best=max(history,key=lambda r:(r['validation_link_F1'],r['threshold']))
    cfg['selected_threshold']=best['threshold']
    validation_links=decode_all(validation_scores,best['threshold'])
    pd.DataFrame([dict(id=f['id'],truth=f['next'],prediction=validation_links.get(f['id'],'none')) for p in validation for f in p['fragments']]).to_csv(out/'validation_predictions.csv',index=False)
    links=decode_all(score_pages(test),best['threshold'])
    sub=pd.DataFrame([dict(id=f['id'],next=links.get(f['id'],'none')) for p in test for f in p['fragments']])
    return finish(info,out,dict(metric='link_F1',value=best['validation_link_F1'],direction='maximize',samples=len(validation),split='provided_validation_pages'),sub,
                  dict(ids_unique=sub.id.is_unique,schema_valid=list(sub)==['id','next'],row_count=len(sub),acyclic=True,indegree_at_most_one=True),history,
                  artifacts=dict(train_sha256=file_hash(base/'train.json'),test_fit=False,external_weights=False,decoder_only=run==3,threshold_calibrated_on_validation=True))
