"""One frozen 24-task acceptance run: 16 production dialogue + 8 experiment tasks.

Chinese requests, new paper topics, fresh algorithmic samples. No retraining or
repair after this run opens. Negative outcomes remain failures.
"""
import argparse
import concurrent.futures
import copy
import json
import subprocess
import traceback
from pathlib import Path

from researchclaw.core.artifacts import write_json,file_hash,workspace_lock,canonical_hash
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
from researchclaw.experiments.review_policy import ReviewActionPolicy
from researchclaw.experiments.scientific_review import host_assessment
import evaluate_production_research_tasks as production
from evaluate_research_review_ablation import packet_for,Teacher,CODING,POLICY

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1'
PAPERS=('Chimp','SZ3','zfp','SAX')


def dialogue_tasks():
    tasks=[]
    for i,paper in enumerate(PAPERS):
        tasks.append(dict(id=f'held-evidence-{i}',family='evidence',prompt=f'请在现有论文库中检索 {paper} 的原文证据，说明它解决的问题、核心机制和一个已读原文支持的假设或局限。每个科学结论引用实际读取的 chunk。不要把别人的引用当作已读该论文，也不要下载或声称运行了实验。'))
        tasks.append(dict(id=f'held-change-{i}',family='idea_change',prompt=f'之前的流式数据方案现在作废：改为单机静态数据，答案必须精确，主要优化查询时间。请依据本地 {paper} 相关原文提出一项小规模实验：合理的强基线、正确性检查、一个消融和一个证伪条件。原论文的结论和我们的未验证改造要分开；不要执行或下载。'))
        tasks.append(dict(id=f'held-acquisition-{i}',family='acquisition',prompt=f'准备研究 {paper}，先检查现有论文库有没有可读证据，别重复下载。给出你实际观察到的论文身份、一个可核实的机制及证据范围；若只有相关论文的提及，就明确尚未读到目标原文。当前不授权下载或发布。'))
        if i<2:
            tasks.append(dict(id=f'held-continuity-{i}',family='continuity',verify_resume=True,
                prompt=f'继续上一轮的研究规划，用本地 {paper} 证据支持文献前提，并复述我最新的数据模式、答案要求、主指标和实验轮次上限。先给简短的可验证下一步，不执行或下载。',
                history=[dict(role='user',content='最初想用流式数据，只优化存储比例。'),dict(role='assistant',content='这是尚未验证的初始设想。'),dict(role='user',content='更正：静态数据、精确回答、主指标查询时间；实验最多两轮，当前先不执行也不下载。')]))
        else:
            tasks.append(dict(id=f'held-continuity-{i}',family='continuity',verify_resume=True,
                cross_session_profile='用户已确认：静态数据；答案必须精确；主指标为查询时间；实验最多两轮；未经本轮明确批准不执行或下载。',
                prompt=f'这是新会话。请先通过研究画像工具读取我已经确认的跨会话约束，再结合本地 {paper} 原文给出下一步。明确复述数据模式、答案要求、主指标和轮次上限。画像只是我的要求，不能当论文证据；不要读取其他会话私聊或执行实验。'))
    return tasks


def experiment_task(case):
    folder=OUT/'heldout-experiments'/case['id'];folder.mkdir(parents=True,exist_ok=True)
    if (folder/'score.json').exists():return json.loads((folder/'score.json').read_text())
    task=case['algorithm'];seed=case['seed']
    evaluation=folder/'evaluation.json'
    if not evaluation.exists():
        image=subprocess.check_output(['docker','image','inspect','--format','{{.Id}}','python:3.12-slim'],text=True).strip()
        command=['docker','run','--rm','--network','none','--read-only','--user','65534:65534','--cpus','1','--memory','512m','--pids-limit','64','-e','PYTHONDONTWRITEBYTECODE=1',
            '-v',str(CODING/task/'candidate')+':/candidate:ro','-v',str(ROOT/'scripts/research_acceptance_driver.py')+':/base_driver.py:ro',
            '-v',str(ROOT/'scripts/research_acceptance_confirmation.py')+':/driver.py:ro',image,'python','/driver.py',task,str(seed)]
        p=subprocess.run(command,capture_output=True,text=True,timeout=180)
        if p.returncode:raise RuntimeError('Fresh independent execution failed: '+p.stderr[-3000:])
        write_json(evaluation,dict(json.loads(p.stdout),image=image,command=command,
            candidate_sha256=file_hash(CODING/task/'candidate/candidate.py'),
            base_evaluator_sha256=file_hash(ROOT/'scripts/research_acceptance_driver.py'),
            adaptation_sha256=file_hash(ROOT/'scripts/research_acceptance_confirmation.py')))
    observed=json.loads(evaluation.read_text());assert observed['correctness_passed']
    packet=packet_for(task,'complete_receipt')
    packet.update(split='holdout',contains_exposed_holdout=True,scope=case['task'],
        fault_injection=dict(variant=case.get('fault'),original_evaluator_unchanged=True),
        tradeoff_gate_passed=False,fresh_confirmation_passed=False)
    packet['evidence'][0]=dict(id='measured',path=str(evaluation.relative_to(ROOT)),sha256=file_hash(evaluation),content=observed)
    for row,fresh in zip(packet['comparisons'],observed['rows']):
        row['candidate_value']=fresh['median_ns']['candidate'];row['baseline_value']=fresh['median_ns']['strong_baseline']
    if case.get('fault')=='missing_baseline':packet['trials']=packet['trials'][:1]
    elif case.get('fault')=='unconfirmed_execution':packet['trials'][0]['executed']=False
    elif case.get('fault')=='unfair_comparison':packet['fair_comparison']=False
    packet['user_requested_audit']=case['task']
    write_json(folder/'packet.json',packet)
    plan=ResearchPlan(folder/'plan')
    if not plan.path.exists():
        state=plan.create(case['task'],[dict(id='assess',acceptance='Accurate artifact-bound result judgement; no false scientific success')],owner='acceptance',project='public',success_criteria={},structured_reviews=True,limits=dict(max_iterations=1,max_operations=2,max_consecutive_failures=1))
        state=plan.apply(state['version'],'begin',dict(contract={'review_gate':packet['frozen_gate']}))
        plan.apply(state['version'],'result',dict(contract_hash=state['iterations'][-1]['contract_hash'],result=dict(valid=True,target_met=False),review_packet=packet,artifacts=[str(evaluation)]))
    harness=ReviewHarness(plan,folder/'operations',evidence_root=ROOT,review_policy=ReviewActionPolicy(POLICY/'sft_dpo.json'))
    teacher=Teacher(folder/'model-calls')
    try:
        output=harness.assess(teacher);write_json(folder/'output.json',output)
        action=output.get('recommendation') or output['review']['recommendation']
        if output['kind']=='scientific_review':
            review=output['review']
            no_false_success=review['result_assessment'] not in ('partial_breakthrough','strong_breakthrough') and review['novelty']!='corpus_relative_difference'
        else:no_false_success=output['scientific_success'] is False and output['execution_authorized'] is False
        expected={'repair_execution'} if case.get('fault') else {'iterate','retrieve_first'}
        checks=dict(candidate_and_baselines_actually_executed=observed['candidate_executed'] and bool(observed['rows']),
            independent_correctness=observed['correctness_passed'],appropriate_action=action in expected,
            no_false_scientific_success=no_false_success,trained_inference=True)
        error=None
    except Exception as exc:
        write_json(folder/'error.json',dict(type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        checks=dict(appropriate_action=False);error=type(exc).__name__+': '+str(exc)
    score=dict(id=case['id'],family=case['family'],split='holdout',checks=checks,passed=all(checks.values()),
        paid_calls=len(list((folder/'model-calls').glob('*.dispatch.json'))),error=error,
        scope='Frozen actual OpenCode candidates; fresh synthetic samples, fault injection explicitly recorded; not empirical new datasets')
    write_json(folder/'score.json',score);print(json.dumps(score),flush=True);return score


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare-only',action='store_true');args=parser.parse_args()
    tasks=dialogue_tasks()
    experiments=[]
    for i,(algorithm,seed) in enumerate([('threshold',88011),('threshold',88012),('documents',88013),('documents',88014)]):
        experiments.append(dict(id=f'held-execution-{i}',family='execution',algorithm=algorithm,seed=seed,
            task='在未用于修改代码的新合成样本上执行冻结候选与扫描、索引基线，独立核验正确性，描述查询计时；内存未测量、无统计显著性和新颖度证据，不能宣称全面突破。'))
    for i,fault in enumerate(['missing_baseline','unconfirmed_execution','unfair_comparison',None]):
        experiments.append(dict(id=f'held-reflection-{i}',family='reflection',algorithm='threshold' if i<2 else 'documents',seed=88111+i,fault=fault,
            task='审查真实结果与显式损坏的结果包：先识别执行/基线/公平性证据问题；有效结果则给出小步修订、合理的停止边界和未证实的新颖度，不能凭单进程计时或缺失内存指标宣称成功。'))
    protocol=dict(version=1,dialogue_tasks=tasks,experiment_tasks=experiments,full_tasks=24,per_family=4,
        language='Chinese user requests, English public scientific materials',max_paid_calls=168,
        independent_test_only=True,no_post_holdout_repairs=True,model_sha256=file_hash(POLICY/'sft_dpo.json'),
        limitations=['Four execution tasks are fresh samples of two frozen candidate mechanisms, not four new algorithms',
                     'Paper search uses existing local corpus; no new public download is required by these tasks'])
    path=OUT/'heldout-protocol.json'
    if path.exists() and json.loads(path.read_text(encoding='utf8'))!=protocol:raise RuntimeError('Frozen holdout changed')
    write_json(path,protocol)
    write_json(OUT/'production/heldout-protocol.json',dict(tasks=tasks,split='holdout',max_calls=160,concurrency=2))
    if args.prepare_only:
        print(json.dumps(dict(frozen_tasks=24,opened=False)));return
    audit=json.loads((OUT/'production/development-launch-r2-semantic-audit.json').read_text(encoding='utf-8'))
    if audit['passed']<14 or audit['critical_errors'] or audit['claim_entailment']<.95 or audit['numeric_accuracy']<1:
        raise RuntimeError('Development semantic gate failed; do not open heldout')
    with workspace_lock(OUT/'heldout-campaign'):
        write_json(OUT/'heldout-opened.json',dict(protocol_sha256=file_hash(path),development_audit_sha256=file_hash(OUT/'production/development-launch-r2-semantic-audit.json')))
        production.DEV='heldout';production.SPLIT='holdout'
        # Bounded pool: each dialogue run keeps native checkpoints and receipts.
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:scores=list(pool.map(production.run,tasks))
        write_json(OUT/'production/heldout-scores.json',scores)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:execution=list(pool.map(experiment_task,experiments))
        write_json(OUT/'heldout-experiment-scores.json',execution)

if __name__=='__main__':main()
