"""Recover supplied shuffled CLIP positions. No original CLIP is downloaded.

Adapted from cowile's MIT-licensed official AICC solution:
https://github.com/AI-Community-Contest/solutions/blob/main/round-9/shuffled.ipynb
R01 raw positional vectors; R02 layer7 q/k; R03 a wider mutual-neighbour graph.
Anchor holdout is a diagnostic proxy, not an unseen competition test score.
"""
import itertools
from scipy.optimize import linear_sum_assignment


def path_order(distance):
    distance=np.asarray(distance);n=len(distance)
    if n<=1:return list(range(n))
    paths=[]
    for start in range(n):
        path=[start];left=set(range(n))-{start}
        while left:
            nxt=min(left,key=lambda j:(distance[path[-1],j],j))
            path.append(nxt);left.remove(nxt)
        paths.append(path)
    path=min(paths,key=lambda p:sum(distance[a,b] for a,b in zip(p,p[1:])))
    for _ in range(100):
        improved=False
        for i in range(n-1):
            for j in range(i+2,n+1):
                old=(distance[path[i-1],path[i]] if i else 0)+(distance[path[j-1],path[j]] if j<n else 0)
                new=(distance[path[i-1],path[j-1]] if i else 0)+(distance[path[i],path[j]] if j<n else 0)
                if new+1e-10<old:path[i:j]=path[i:j][::-1];improved=True
        if not improved:break
    return path


def recover_grid(features,neighbours=9):
    m=len(features);g=math.isqrt(m);assert g*g==m
    normal=F.normalize(features,dim=-1);similarity=normal@normal.T
    similarity.fill_diagonal_(-2)
    adjacency=torch.zeros(m,m).scatter_(1,similarity.topk(neighbours,1).indices,1.)
    adjacency=torch.minimum(adjacency,adjacency.T)
    degree=adjacency.sum(1)
    if (degree==0).any():
        # Connect isolated vertices using their strongest observed neighbour.
        for i in torch.where(degree==0)[0].tolist():
            j=int(similarity[i].argmax());adjacency[i,j]=adjacency[j,i]=1
    inverse=adjacency.sum(1).clamp_min(1).rsqrt()
    _,vectors=torch.linalg.eigh(torch.eye(m)-inverse[:,None]*adjacency*inverse[None,:])
    rows=vectors[:,1].argsort().argsort()*g//m
    cols=vectors[:,2].argsort().argsort()*g//m
    cells=torch.stack([torch.arange(m)//g,torch.arange(m)%g],1)
    for _ in range(20):
        assert all((rows==r).any() and (cols==r).any() for r in range(g))
        rmean=torch.stack([features[rows==r].mean(0) for r in range(g)])
        cmean=torch.stack([features[cols==r].mean(0) for r in range(g)])
        templates=(rmean[:,None]+cmean[None,:]-cmean.mean(0)).reshape(m,-1)
        patches,assignment=linear_sum_assignment(torch.cdist(features,templates).numpy())
        rows=torch.empty(m,dtype=torch.long);cols=torch.empty(m,dtype=torch.long)
        rows[patches]=cells[assignment,0];cols[patches]=cells[assignment,1]
    rmean=F.normalize(torch.stack([features[rows==r].mean(0) for r in range(g)]),dim=-1)
    cmean=F.normalize(torch.stack([features[cols==r].mean(0) for r in range(g)]),dim=-1)
    rp=path_order(torch.cdist(rmean,rmean).numpy());cp=path_order(torch.cdist(cmean,cmean).numpy())
    rr=torch.tensor([rp.index(int(r)) for r in rows]);cc=torch.tensor([cp.index(int(c)) for c in cols])
    candidates=[]
    for swap,flipr,flipc in itertools.product([False,True],repeat=3):
        r=g-1-rr if flipr else rr;c=g-1-cc if flipc else cc
        candidates.append((c*g+r if swap else r*g+c).numpy())
    return candidates


def anchor_hits(pred,anchors):return sum(int(pred[i])==int(p) for i,p in anchors.items())


def run_task(run):
    assert run in [1,2,3]
    cfg=dict(idea={1:'raw_position_grid',2:'layer7_qk_reference',3:'layer7_qk_wider_graph'}[run],
             kind='structure_recovery_no_neural_training',external_weights=False,
             model='competition_supplied_clip_shuffled_only',neighbours=13 if run==3 else 9)
    device,out,info=begin('shuffled',run,cfg,cuda=False)
    root=data_root('shuffled-aicc-round-9')
    anchors=pd.read_csv(root/'anchors.csv');assert set(['row_id','position']).issubset(anchors)
    assert anchors.row_id.is_unique
    from transformers import CLIPModel
    model=CLIPModel.from_pretrained(root/'clip_shuffled',local_files_only=True).eval().requires_grad_(False)
    vision=model.vision_model.embeddings.position_embedding.weight.detach()[1:].float().clone()
    text=model.text_model.embeddings.position_embedding.weight.detach().float().clone()
    features=vision
    if run>=2:
        layer=model.vision_model.encoder.layers[7]
        with torch.no_grad():
            x=layer.layer_norm1(vision)
            features=torch.cat([layer.self_attn.q_proj(x),layer.self_attn.k_proj(x)],1)
    vcandidates=recover_grid(features,cfg['neighbours'])
    order=path_order(torch.cdist(text,text).numpy())
    forward=np.empty(len(text),dtype=int);forward[order]=np.arange(len(text))
    tcandidates=[forward,len(text)-1-forward]
    result={};diagnostics={};correct=0;count=0
    for prefix,candidates,n in [('vision',vcandidates,len(vision)),('text',tcandidates,len(text))]:
        known={int(str(r.row_id).split('_')[-1]):int(r.position) for r in anchors.itertuples() if str(r.row_id).startswith(prefix+'_')}
        assert all(0<=i<n and 0<=p<n for i,p in known.items())
        ids_sorted=sorted(known);rng=np.random.default_rng(SEED);rng.shuffle(ids_sorted)
        nval=max(1,len(ids_sorted)//5) if len(ids_sorted)>1 else 0
        hold=set(ids_sorted[:nval]);fit={i:p for i,p in known.items() if i not in hold}
        diagnostic=max(candidates,key=lambda p:anchor_hits(p,fit))
        hits=anchor_hits(diagnostic,{i:known[i] for i in hold})
        correct+=hits;count+=len(hold)
        prediction=max(candidates,key=lambda p:anchor_hits(p,known))
        assert sorted(prediction.tolist())==list(range(n))
        result[prefix]=prediction
        diagnostics[prefix]=dict(anchors=len(known),orientation_fit_anchors=len(fit),held_out_anchors=len(hold),held_out_hits=hits,final_all_anchor_hits=anchor_hits(prediction,known))
    sub=pd.DataFrame({'row_id':[f'vision_{i}' for i in range(len(vision))]+[f'text_{i}' for i in range(len(text))],
                      'position':np.concatenate([result['vision'],result['text']])})
    (out/'anchor_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    return finish(info,out,dict(metric='anchor_holdout_accuracy_proxy',value=correct/count if count else None,direction='maximize',samples=count,not_unseen_test_accuracy=True),sub,
                  dict(ids_unique=sub.row_id.is_unique,schema_valid=list(sub)==['row_id','position'],row_count=len(sub),per_type_permutation_valid=True),
                  artifacts=dict(neural_training=False,original_unshuffled_model_downloaded=False,anchors_sha256=file_hash(root/'anchors.csv'),diagnostics=diagnostics))
