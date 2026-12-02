"""Hash-bind v0.5/v0.6 model metrics and obtain one bounded teacher analysis."""
import argparse,json
from pathlib import Path
from researchclaw.core.artifacts import write_json,file_hash
from researchclaw.experiments.research_plan import ResearchPlan
from researchclaw.experiments.review_harness import ReviewHarness
import run_a14_reflection as provider
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/harness-v4-a14'
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--live',action='store_true');args=parser.parse_args()
    files=['self-revisev0.6/artifacts/'+name+'/summary.json' for name in ('p0-local-inference-r1','p1-routing-server-r1','p2-query-planner-r1','p3-evidence-selector-r1','p4t-trained-relevance-r1')]
    files+=['self-revisev0.6/artifacts/p4g-adequacy-gate-r1/preflight.json','self-revisev0.6/artifacts/p4t-r2-natural-relevance-r1/protocol.json',
        'self-revisev0.5/官方test原题评测与优化结论_v20261116.md']
    rows=[]
    for name in files:
        path=ROOT/name
        rows.append(dict(path=name,sha256=file_hash(path),content=json.loads(path.read_text(encoding='utf8')) if path.suffix=='.json' else path.read_text(encoding='utf8')))
    write_json(OUT/'legacy-model-evidence.json',dict(sources=rows,quantized_model_online=False,training_auto_promotion=False))
    if args.live:
        harness=ReviewHarness(ResearchPlan(OUT/'plan'),OUT/'operations')
        provider.OUT=OUT
        request=dict(task='Return JSON: actual_quantized_metrics, failed_components_and_causes, useful_v05_training_results, proposed_low_risk_task, teacher_label_protocol, family_split_policy, bounded_training_protocol, promotion_gates, blockers. Distinguish quantized Qwen inference from MiniLM trained fusion head and Qwen3 Reranker LoRA. Do not call a model online when unpromoted. Never retrain on old heldout/A14; never claim training was executed. Propose teacher silver supervision, genuine edited-preference DPO and uncertainty-aware labels without turning unlabeled qrels into negatives.',evidence=rows)
        output=harness.operation('legacy-model-review','review',request,lambda q:provider.review('legacy-model-review',q))
        write_json(OUT/'legacy-model-teacher-analysis.json',dict(kind='llm_delegate',human_gold=False,analysis=output,training_executed=False))
    print(json.dumps(dict(sources=len(rows),output=str(OUT/'legacy-model-evidence.json'),live=args.live)),flush=True)
if __name__=='__main__':main()
