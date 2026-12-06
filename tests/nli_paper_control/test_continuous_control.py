"""Matched continuous interface: no fake symbols, shared skip, exact parameter control."""
from dataclasses import replace

import pytest
import torch

from experiments.nli_paper_control.model import make_pair, objective
from experiments.nli_paper_control.run import evaluate
from experiments.nli_paper_control.search import execute_program, search_support
from language_regularisation.common.interfaces import Program
from language_regularisation.common.provenance import module_hash
from language_regularisation.models.symbolic import SymbolicConfig


def pair(channel):
    cfg=SymbolicConfig(observation_vocab=12,max_observation_length=6,width=8,heads=2,
                       feedforward=16,encoder_layers=1,executor_layers=1,alphabet_size=7,
                       continuous_dim=7,program_length=2,channel=channel,consumer_mode='categorical',
                       sample_relaxed=True)
    schedule={'strategy':'exponential','steps':20,'producer':{'start':8.,'end':.5},
              'interpreter':{'start':2.,'end':.5}}
    torch.manual_seed(0)
    return (*make_pair(cfg,schedule),schedule)


def test_same_initial_parameters_and_skip_gate_with_signed_controls():
    cg,cd,_=pair('relaxed')
    g,d,_=pair('continuous')
    assert module_hash(cg)==module_hash(g)
    assert module_hash(cd)==module_hash(d)
    e=torch.randn(4,2,8)
    for training in [False,True]:
        cg.train(training);g.train(training)
        torch.manual_seed(91);a=cg.from_embeddings(e)
        torch.manual_seed(91);b=g.from_embeddings(e)
        torch.testing.assert_close(a.values[...,0],b.values[...,0],rtol=0,atol=0)
        assert (b.values[...,1:]<0).any()
        assert not torch.allclose(b.values.sum(-1),torch.ones(4,2))
        assert b.channel=='continuous'
    assert sum(p.numel() for p in cg.parameters())+sum(p.numel() for p in cd.parameters()) == sum(p.numel() for p in g.parameters())+sum(p.numel() for p in d.parameters())


def test_continuous_skip_exact_and_all_fold_gradients_finite():
    g,d,_=pair('continuous')
    x=torch.randint(1,12,(3,4,6));y=torch.randint(1,12,(3,4,6))
    loss,_=objective(g,d,x,y,0.)
    loss.backward()
    for model in [g,d]:
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    d.eval()
    v=torch.zeros(3,2,7);v[...,0]=1
    p=Program(v,torch.ones(3,2,dtype=torch.bool),'continuous')
    assert torch.equal(d(x[:,0],p).argmax(-1),x[:,0])
    with pytest.raises(ValueError,match='reuse'):
        objective(g,d,x,y,1e-5)


def test_evaluation_has_no_symbol_statistics_or_hard_projection(tmp_path):
    g,d,_=pair('continuous')
    a={k:torch.randint(0,11,(3,6,6)) for k in ['x','y']}
    result=evaluate(g,d,a,2,'cpu',output=tmp_path/'out.npz')
    assert result['interface']=='continuous' and 'symbols_used' not in result
    assert 'mean_slot_entropy_bits' not in result
    with pytest.raises(ValueError,match='undefined'):
        evaluate(g,d,a,2,'cpu',condition='hard_code')
    with pytest.raises(ValueError,match='no hard'):
        execute_program(d,a['x'][0,:3].long()+1,torch.zeros(2,7),hard=True)


def test_search_continuous_uses_support_only_and_freezes_weights():
    g,d,schedule=pair('continuous')
    before=[module_hash(x) for x in [g,d]]
    cfg={'starts':3,'chunk_size':2,'steps':2,'learning_rate':.1,'initial_std':.2,
         'annealing':{**schedule,'steps':2}}
    x=torch.randint(1,12,(3,6));y=torch.randint(1,12,(3,6))
    result=search_support(g,d,x,y,cfg,seed=1)
    assert result['costs']['query_targets_used']==0
    assert [module_hash(x) for x in [g,d]]==before
    for values in result['programs'].values():
        assert execute_program(d,x,values).shape==x.shape


def test_continuous_rejects_unmatched_dimension():
    g,_,schedule=pair('continuous')
    with pytest.raises(ValueError,match='matched'):
        make_pair(replace(g.config,continuous_dim=5),schedule)
