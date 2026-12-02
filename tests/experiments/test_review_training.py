import copy
from types import SimpleNamespace
import pytest
import torch
from researchclaw.experiments.review_training import validate_snapshot,sequence_log_probability,dpo_loss,sft_loss

class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__();self.table=torch.nn.Embedding(6,6)
    def forward(self,input_ids):return SimpleNamespace(logits=self.table(input_ids))

def test_actual_dpo_gradient_improves_chosen_margin_and_reference_stays_frozen():
    torch.manual_seed(4);policy=TinyPolicy();reference=copy.deepcopy(policy)
    for p in reference.parameters():p.requires_grad_(False)
    chosen=torch.tensor([[1,2,3]]);rejected=torch.tensor([[1,2,4]])
    old=sequence_log_probability(policy,chosen,2)-sequence_log_probability(policy,rejected,2)
    before={k:v.clone() for k,v in reference.state_dict().items()}
    optimizer=torch.optim.SGD(policy.parameters(),lr=.2)
    loss=dpo_loss(policy,reference,chosen,rejected,2);loss.backward();optimizer.step()
    after=sequence_log_probability(policy,chosen,2)-sequence_log_probability(policy,rejected,2)
    assert after.item()>old.item()
    assert all(torch.equal(before[k],v) for k,v in reference.state_dict().items())

def test_sft_completion_only_mask_does_not_train_prompt_tokens():
    torch.manual_seed(4);policy=TinyPolicy()
    loss=sft_loss(policy,torch.tensor([[1,2,3]]),2);loss.backward()
    assert policy.table.weight.grad[1].abs().sum()==0
    assert policy.table.weight.grad[2].abs().sum()>0

def test_training_family_leakage_silver_and_exposed_a14_are_fenced():
    rows=[dict(prompt=f,chosen='good',rejected='bad',metadata=dict(family=f,split=s,provenance='human',accepted=True)) for f,s in [('f1','train'),('f2','validation'),('f3','holdout')]]
    assert len(validate_snapshot(rows,mode='dpo')['train'])==1
    rows[1]['metadata']['family']='f1'
    with pytest.raises(ValueError):validate_snapshot(rows,mode='dpo')
    rows[1]['metadata']['family']='f2';rows[0]['metadata']['provenance']='llm_delegate'
    with pytest.raises(ValueError):validate_snapshot(rows,mode='dpo')
    assert validate_snapshot(rows,mode='dpo',allow_silver=True)
    rows[0]['metadata']['family']='a14-regression'
    with pytest.raises(ValueError):validate_snapshot(rows,mode='dpo',allow_silver=True)

def test_renamed_family_cannot_hide_duplicate_training_prompt():
    rows=[dict(prompt='same evidence',chosen='good',rejected='bad',metadata=dict(family=f,split=s,provenance='human',accepted=True)) for f,s in [('a','train'),('b','validation'),('c','holdout')]]
    with pytest.raises(ValueError):validate_snapshot(rows,mode='dpo')
