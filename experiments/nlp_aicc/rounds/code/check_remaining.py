"""CPU canaries independent of competition access and dataset labels."""
from pathlib import Path

def check_remaining(base):
    ns={'__name__':'remaining_architecture_checks'}
    for name in ['core','autocorrect','essay_gap','pair_tasks']:
        exec(compile((Path(base)/(name+'.py')).read_text(),name+'.py','exec'),ns)
    torch=ns['torch'];F=ns['F'];torch.set_num_threads(2);torch.manual_seed(42)
    for length in [0,1,223,224,225,4099]:
        covered=[]
        for start in range(0,max(1,length),224):covered.extend(range(start,min(start+224,length)))
        assert covered==list(range(length))
    char=ns['CharConv'](32).eval();x=torch.tensor([[2,3,4,5]])
    assert torch.allclose(char(x),char(F.pad(x,(0,17)))[:,:4],atol=1e-5)
    checks=['full_length_chunk_coverage','CharCNN_padding_invariance']
    before=torch.tensor([[2,3,0,0],[4,5,6,0]])
    option=torch.randint(2,31,(2,4,5));after=torch.tensor([[7,8,9,0],[3,4,0,0]])
    for mode in [1,2,3]:
        model=ns['EssayScorer'](32,mode,dim=16).eval();perm=torch.tensor([2,0,3,1])
        scores=model(before,option,after)
        assert scores.shape==(2,4)
        assert torch.allclose(scores[:,perm],model(before,option[:,perm],after),atol=1e-5)
        F.cross_entropy(scores,torch.tensor([0,1])).backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        checks.append('Essay_R'+str(mode)+'_candidate_equivariance_and_backward')
    for symmetric in [False,True]:
        for mode in [2,3]:
            model=ns['PairScorer'](32,mode,symmetric,2 if symmetric else 3,dim=16).eval()
            score=model(before,after);assert torch.isfinite(score).all()
            if symmetric:assert torch.allclose(score,model(after,before),atol=1e-6)
            F.cross_entropy(score,torch.tensor([0,1])).backward()
            assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            checks.append('Pair_'+str(symmetric)+'_'+str(mode)+'_backward')
    print('REMAINING_ARCHITECTURE_CHECKS_PASSED '+ns['json'].dumps(checks),flush=True)
    return checks
