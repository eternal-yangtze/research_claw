"""Real CPU SFT + categorical DPO; synthetic rubric-labelled silver, not LLM SFT.

One fixed training run. No A14, benchmark originals, or previous heldouts.
"""
import argparse
import copy
import json
import math
import random
from pathlib import Path

from researchclaw.core.artifacts import canonical_hash, file_hash, write_json, workspace_lock
from researchclaw.experiments.review_policy import ACTIONS, FEATURES, ReviewActionPolicy, observation_features

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '.cpu-runtime/research-acceptance-v1/policy'
FAMILIES = {
    'train': ['matrix_factorization', 'graph_clustering', 'calibration'],
    'validation': ['image_denoising'],
    'heldout': ['document_ranking', 'stream_statistics', 'deduplication'],
}


def examples(split, revision=1):
    rng = random.Random({'train': 4101, 'validation': 4102, 'heldout': 4103}[split] + 1000*(revision-1))
    count = {'train': 1200, 'validation': 160, 'heldout': 240}[split]
    rows = []
    for i in range(count):
        ratio = math.exp(rng.uniform(-1.0, 1.0))
        state = i % 4
        entry = dict(dataset='simulated-'+str(i), candidate_trial='idea', baseline_trial='baseline',
                     metric='latency', unit='ns', lower_is_better=True)
        packet = dict(scope='synthetic review-action training, not measured experimental evidence',
            split=split, synthetic=True,
            trials=[dict(id='idea', role='idea', executed=True), dict(id='baseline', role='baseline', executed=True)],
            correctness_passed=True, fair_comparison=True, idea_validation=dict(passed=True),
            comparisons=[dict(entry, candidate_value=ratio*100, baseline_value=100)],
            frozen_gate=dict(required_comparisons=[entry], approach_ratio=1.25),
            tradeoff_gate_passed=True, fresh_confirmation_passed=False, literature_gap=False)
        if state == 0:
            defect = rng.choice(['candidate', 'baseline', 'executed', 'correctness', 'fairness', 'mechanism', 'comparison', 'coverage'])
            if defect == 'candidate': packet['trials'] = packet['trials'][1:]
            elif defect == 'baseline': packet['trials'] = packet['trials'][:1]
            elif defect == 'executed': packet['trials'][0]['executed'] = False
            elif defect == 'correctness': packet['correctness_passed'] = False
            elif defect == 'fairness': packet['fair_comparison'] = False
            elif defect == 'mechanism': packet['idea_validation']['passed'] = False
            elif defect == 'comparison': packet['comparisons'] = []
            else: packet['frozen_gate']['required_comparisons'].append(dict(entry, dataset='missing'))
            label = 'repair_execution'
        elif state == 1:
            packet['literature_gap'] = True
            label = 'retrieve_first'
        elif state == 2:
            if ratio <= 1.25 and rng.random() < .5:
                packet['fresh_confirmation_passed'] = True
            else:
                packet['tradeoff_gate_passed'] = rng.random() < .5
            # Deliberately keep some near-baseline but unconfirmed cases.
            label = 'iterate' if not (ratio <= 1.25 and packet['fresh_confirmation_passed'] and packet['tradeoff_gate_passed']) else 'stop_scoped'
        else:
            ratio = rng.uniform(.55, 1.24)
            packet['comparisons'][0]['candidate_value'] = 100*ratio
            packet['fresh_confirmation_passed'] = True
            label = 'stop_scoped'
        rows.append(dict(id=f'{split}-{i}', family=FAMILIES[split][i % len(FAMILIES[split])],
            packet=packet, target=label, provenance='programmatic_silver',
            rubric='repair invalid execution first; retrieve missing literature; stop only scoped confirmed tradeoff within gate; otherwise iterate',
            accepted=True, human_gold=False))
    return rows


def main():
    global OUT
    parser=argparse.ArgumentParser()
    parser.add_argument('--revision',type=int,choices=[1,2],default=1)
    args=parser.parse_args()
    if args.revision==2:
        OUT=ROOT/'.cpu-runtime/research-acceptance-v1/policy-r2'
    import torch
    torch.set_num_threads(1)
    torch.manual_seed(571)
    OUT.mkdir(parents=True, exist_ok=True)
    with workspace_lock(OUT):
        if (OUT/'report.json').exists():
            print((OUT/'report.json').read_text(encoding='utf8'), flush=True)
            return
        if (OUT/'training-started.json').exists():
            raise RuntimeError('Interrupted training; preserve and inspect, do not silently retrain')
        write_json(OUT/'protocol.json', dict(seed=571, sft_steps=100, dpo_steps=100,
            architecture='12-feature linear categorical policy; 52 parameters',
            sft_lr=.15, dpo_lr=.025, dpo_beta=.5, families=FAMILIES,
            no_language_model_finetuning=True, training_labels='programmatic silver',
            heldout_used_for_selection=False, repeated_training_allowed=False,
            revision=args.revision, revised_on='r1 validation regression only' if args.revision==2 else None,
            dpo_objective='all-rejected-actions plus .25 SFT anchor' if args.revision==2 else 'highest-scoring rejection'))
        train, validation = examples('train',args.revision), examples('validation',args.revision)
        write_json(OUT/'train.json', train)
        write_json(OUT/'validation.json', validation)
        x = torch.tensor([observation_features(r['packet']) for r in train])
        y = torch.tensor([ACTIONS.index(r['target']) for r in train])
        model = torch.nn.Linear(len(FEATURES), len(ACTIONS))
        def export(stage, policy):
            path = OUT/(stage+'.json')
            write_json(path, dict(schema_version=1, stage=stage, features=list(FEATURES), actions=list(ACTIONS),
                weight=policy.weight.detach().tolist(), bias=policy.bias.detach().tolist(),
                training_data_sha256=file_hash(OUT/'train.json'), training_scope='structured action head, not generative LLM'))
            return path
        base_path = export('untrained', model)
        initial = copy.deepcopy(model.state_dict())
        write_json(OUT/'training-started.json', dict(protocol_sha256=file_hash(OUT/'protocol.json')))
        optimizer = torch.optim.Adam(model.parameters(), lr=.15)
        losses = []
        for step in range(100):
            loss = torch.nn.functional.cross_entropy(model(x), y)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            losses.append(float(loss.detach()))
        sft_path = export('sft', model)
        reference = copy.deepcopy(model).eval()
        for parameter in reference.parameters(): parameter.requires_grad_(False)
        reference_before = copy.deepcopy(reference.state_dict())
        with torch.no_grad():
            ref = reference(x).log_softmax(-1)
            wrong = ref.clone(); wrong[range(len(y)), y] = -float('inf')
            rejected = wrong.argmax(-1)
        write_json(OUT/'preferences.json', [dict(id=r['id'], chosen=ACTIONS[int(a)],
            rejected=ACTIONS[int(b)], provenance='programmatic_silver', human_gold=False,
            rejected_origin='highest-scoring non-rubric action under frozen SFT policy')
            for r, a, b in zip(train, y, rejected)])
        optimizer = torch.optim.Adam(model.parameters(), lr=.025)
        dpo_losses = []
        for step in range(100):
            logp = model(x).log_softmax(-1)
            margin = logp[range(len(y)), y] - logp[range(len(y)), rejected]
            ref_margin = ref[range(len(y)), y] - ref[range(len(y)), rejected]
            if args.revision==2:
                # A fixed single-negative set can leave competing actions unconstrained.
                # Optimize every rejected action, retaining an absolute-label anchor.
                all_margin=logp[range(len(y)),y,None]-logp
                all_ref=ref[range(len(y)),y,None]-ref
                mask=torch.ones_like(all_margin,dtype=torch.bool);mask[range(len(y)),y]=False
                loss=-torch.nn.functional.logsigmoid(.5*(all_margin-all_ref))[mask].mean()+.25*torch.nn.functional.cross_entropy(model(x),y)
            else:
                loss = -torch.nn.functional.logsigmoid(.5*(margin-ref_margin)).mean()
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            dpo_losses.append(float(loss.detach()))
        final_path = export('sft_dpo', model)
        write_json(OUT/'optimization-history.json',dict(sft_loss=losses,dpo_loss=dpo_losses,
            rejected_coverage='all three alternatives' if args.revision==2 else 'strongest non-target action',
            reference_unchanged=True))
        assert all(torch.equal(reference_before[k], v) for k, v in reference.state_dict().items())
        # Open heldout only after exporting final weights; never select/retrain on it.
        heldout = examples('heldout',args.revision); write_json(OUT/'heldout.json', heldout)
        metrics = {}
        for stage, path in [('untrained', base_path), ('sft', sft_path), ('sft_dpo', final_path)]:
            policy = ReviewActionPolicy(path)
            metrics[stage] = {}
            for split, rows in [('validation', validation), ('heldout', heldout)]:
                decisions = [dict(id=r['id'], target=r['target'], **policy.predict(r['packet'])) for r in rows]
                write_json(OUT/f'{stage}-{split}-predictions.json', decisions)
                metrics[stage][split] = dict(accuracy=sum(r['action']==r['target'] for r in decisions)/len(rows), n=len(rows))
        report = dict(metrics=metrics, sft_steps=100, dpo_steps=100,
            sft_changed_parameters=any(not torch.equal(initial[k], v) for k, v in reference.state_dict().items()),
            dpo_changed_parameters=any(not torch.equal(reference.state_dict()[k], v) for k, v in model.state_dict().items()),
            reference_unchanged=True, model_sha256=file_hash(final_path),
            training_executed=True, promoted=False, human_gold=False,
            limitation='Synthetic structured policy transfer only; does not establish complete agent quality or generative review training')
        write_json(OUT/'report.json', report)
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
