"""Offline causal-LM SFT/DPO primitives; no serving updates or remote weights.

Accepted examples must carry provenance and family-disjoint split metadata.
An exported JSON file is not evidence that model weights were trained.
"""
from __future__ import annotations
import json
from pathlib import Path

def validate_snapshot(rows,*,mode,allow_silver=False):
    if mode not in ('sft','dpo'):raise ValueError('sft/dpo only')
    if not rows:raise ValueError('No accepted training records; do not fabricate preferences')
    families={};content_splits={};packet_splits={};splits={'train':[],'validation':[],'holdout':[]}
    for row in rows:
        meta=row['metadata'];family=meta['family'];split=meta['split']
        if meta.get('accepted') is not True:raise ValueError('Pending or rejected feedback cannot enter optimization')
        if split not in splits or not family:raise ValueError('Explicit family and split required')
        if family.lower().startswith('a14') or meta.get('contains_exposed_holdout'):raise ValueError('A14/exposed evaluation is regression-only')
        if family in families and families[family]!=split:raise ValueError('Family leakage between training/validation/holdout')
        families[family]=split
        from researchclaw.core.artifacts import canonical_hash
        prompt=row.get('prompt') or row.get('messages',[{}])[0].get('content','')
        content_id=canonical_hash(' '.join(prompt.split()))
        if content_id in content_splits and content_splits[content_id]!=split:raise ValueError('Duplicate evidence prompt across renamed families')
        content_splits[content_id]=split
        packet_id=meta.get('packet_hash')
        if packet_id and packet_id in packet_splits and packet_splits[packet_id]!=split:raise ValueError('Same evidence packet across training and evaluation')
        if packet_id:packet_splits[packet_id]=split
        if meta['provenance']!='human' and not allow_silver:raise ValueError('Teacher silver requires explicit opt-in')
        if mode=='dpo' and (not row.get('chosen') or not row.get('rejected') or row['chosen']==row['rejected']):raise ValueError('Actual distinct accepted/rejected pair required')
        if mode=='sft' and (len(row.get('messages',[]))!=2 or row['messages'][0]['role']!='user' or row['messages'][1]['role']!='assistant'):raise ValueError('Expected user/accepted assistant pair')
        splits[split].append(row)
    if any(not rows for rows in splits.values()):raise ValueError('Train, validation and heldout families required before optimization')
    return splits

def sequence_log_probability(model,ids,prompt_length):
    import torch
    logits=model(input_ids=ids).logits[:,:-1,:]
    targets=ids[:,1:]
    values=torch.log_softmax(logits,dim=-1).gather(-1,targets.unsqueeze(-1)).squeeze(-1)
    if not 1<=prompt_length<ids.shape[1]:raise ValueError('Nonempty prompt and completion required')
    return values[:,prompt_length-1:].sum(dim=-1)

def dpo_loss(policy,reference,chosen,rejected,prompt_length,beta=.1):
    import torch
    chosen_log=sequence_log_probability(policy,chosen,prompt_length)
    rejected_log=sequence_log_probability(policy,rejected,prompt_length)
    with torch.no_grad():
        reference_margin=sequence_log_probability(reference,chosen,prompt_length)-sequence_log_probability(reference,rejected,prompt_length)
    return -torch.nn.functional.logsigmoid(beta*(chosen_log-rejected_log-reference_margin)).mean()

def sft_loss(policy,ids,prompt_length):
    return -sequence_log_probability(policy,ids,prompt_length).mean()/(ids.shape[1]-prompt_length)

def train(snapshot,model_path,output,*,mode,max_steps=20,allow_silver=False,max_length=4096):
    """Bounded offline training; heldout read after the final fixed step only."""
    if type(max_steps) is not int or not 1<=max_steps<=100:raise ValueError('Training step ceiling is 100')
    rows=json.loads(Path(snapshot).read_text(encoding='utf8'));splits=validate_snapshot(rows,mode=mode,allow_silver=allow_silver)
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from researchclaw.core.artifacts import file_hash,write_json
    target=Path(output)
    if target.exists() and any(target.iterdir()):raise ValueError('Refuse to overwrite trained experiment')
    torch.manual_seed(71)
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    policy=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False)
    reference=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,trust_remote_code=False) if mode=='dpo' else None
    if reference:
        reference.eval()
        for parameter in reference.parameters():parameter.requires_grad_(False)
    for module in policy.modules():
        if isinstance(module,torch.nn.Dropout):module.p=0.0
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-6)
    def encoded(row):
        prompt=row['prompt'] if mode=='dpo' else row['messages'][0]['content']
        context=tokenizer.apply_chat_template([dict(role='user',content=prompt)],tokenize=True,add_generation_prompt=True)
        answers=[row['chosen'],row['rejected']] if mode=='dpo' else [row['messages'][1]['content']]
        ids=[context+tokenizer.encode(answer,add_special_tokens=False)+[tokenizer.eos_token_id] for answer in answers]
        if any(len(x)>max_length for x in ids):raise ValueError('Evidence exceeds training context; reject instead of silently truncating')
        return [torch.tensor([x]) for x in ids],len(context)
    def loss(row):
        ids,n=encoded(row)
        return dpo_loss(policy,reference,*ids,n) if mode=='dpo' else sft_loss(policy,ids[0],n)
    # Validate context before taking any optimization steps.
    for row in rows:encoded(row)
    policy.train();history=[]
    for step in range(max_steps):
        value=loss(splits['train'][step%len(splits['train'])]);optimizer.zero_grad();value.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(),1.0);optimizer.step();history.append(float(value.detach()))
    policy.eval()
    with torch.no_grad():
        metrics={split:sum(float(loss(row)) for row in examples)/len(examples) for split,examples in splits.items()}
    target.mkdir(parents=True,exist_ok=True);policy.save_pretrained(target/'model');tokenizer.save_pretrained(target/'model')
    report=dict(mode=mode,steps=max_steps,seed=71,snapshot_sha256=file_hash(snapshot),train_losses=history,loss_by_split=metrics,
        model_path=str(model_path),allow_silver=allow_silver,auto_deploy=False,promoted=False,
        limitation='Loss is not scientific-review quality. Require independent schema/citation/decision/novelty calibration and regression evaluation before promotion.')
    write_json(target/'training-report.json',report);return report
