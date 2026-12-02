"""Render local-only acceptance evidence, including complete supplied dialogue."""
import argparse
import html
import json
from pathlib import Path
from researchclaw.core.artifacts import write_json

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'.cpu-runtime/research-acceptance-v1'


def load(path):
    return json.loads(path.read_text(encoding='utf8')) if path.exists() else {'pending':str(path.relative_to(ROOT))}


def main():
    global OUT
    campaign=OUT
    parser=argparse.ArgumentParser();parser.add_argument('--confirmation',action='store_true');parser.add_argument('--confirmation-round',type=int,choices=(2,3),default=2);args=parser.parse_args()
    if args.confirmation:OUT=campaign/('confirmation' if args.confirmation_round==2 else 'confirmation-r3')
    sections=[]
    def add(title, value):
        text=value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,indent=2)
        sections.append('<details><summary>'+html.escape(title)+'</summary><pre>'+html.escape(text)+'</pre></details>')
    add('冻结标准',load(ROOT/'config/benchmarks/research_acceptance_v1.json'))
    add('最终门槛与限制',load(OUT/'acceptance-summary.json'))
    for revision in ('policy','policy-r2'):
        add(revision+' 训练协议',load(campaign/revision/'protocol.json'))
        add(revision+' 训练结果（含退化）',load(campaign/revision/'report.json'))
    add('三配置成对消融',load(campaign/'review-ablation/summary.json'))
    for name in ('revision-protocol','documents/public-request','loop-summary','documents/factorial-evaluation','post-revision-review','evidence-binding-addendum'):
        add('真实review驱动重跑 / '+name,load(campaign/'review-driven-revision'/(name+'.json')))
    revised_source=campaign/'review-driven-revision/documents/candidate/candidate.py'
    if revised_source.exists():add('review驱动修改后的实际源码',revised_source.read_text(encoding='utf8'))
    if args.confirmation:add('原独立轮失败记录',load(campaign/'acceptance-summary.json'))
    for suite in ('development-launch-r2','heldout'):
        protocol=load(OUT/'production'/(suite+'-protocol.json'))
        for task in protocol.get('tasks',[]):
            base=OUT/'production'/suite/task['id']
            add(suite+' / '+task['id']+' 用户问题、已知对话与约束',task)
            add(suite+' / '+task['id']+' RC完整回答',load(base/'result.json'))
            add(suite+' / '+task['id']+' RC任务、工具及观察轨迹',load(base/'agent.json'))
            add(suite+' / '+task['id']+' 机械检查',load(base/'score.json'))
        add(suite+' 独立语义评审',load(OUT/'production'/(suite+'-semantic-audit.json')))
    for task in ('threshold','documents'):
        base=campaign/'coding-launch-r2'/task
        add(task+' OpenCode输入',load(base/'public-request.json'))
        candidate=base/'candidate/candidate.py'
        if candidate.exists():add(task+' 实际候选源码',candidate.read_text(encoding='utf8'))
        add(task+' 原始独立评测',load(base/'evaluation.json'))
    protocol=load(OUT/'heldout-protocol.json')
    for task in protocol.get('experiment_tasks',[]):
        base=OUT/'heldout-experiments'/task['id']
        for name in ('evaluation','packet','output','score'):
            add(task['id']+' '+name,load(base/(name+'.json')))
    add('实验评审的独立审计',load(OUT/'heldout-experiment-audit.json'))
    add('已知bad case与修复边界',[
        '单负例DPO验证退化：保留旧权重，开发阶段改全负例偏好与SFT anchor；第二轮DPO准确率未超过SFT。',
        'Windows .cmd参数包含特殊字符导致CLI未启动：改为不可变JSON附件；失败证据保留。',
        '生产工具适配器误将(registry,executor)元组当registry：调用前失败，修复拆包。',
        'Windows GBK读取UTF-8审查结果导致验收启动失败：显式UTF-8；当时未付费。',
        '合成策略、受控故障和两个算法的计时不能外推科研突破；规则路由也可能实现相同节省。',
        '正式保留题打开后不根据其结果修改模型、任务或验收线。'])
    target=OUT/'full-process.html'
    document='<!doctype html><meta charset="utf-8"><title>RC 科研验收全流程</title><style>body{max-width:1100px;margin:2em auto;font:16px/1.6 sans-serif;padding:1em}summary{cursor:pointer;font-weight:600;padding:.6em}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f5f5f5;padding:1em}details{border-bottom:1px solid #ddd}</style><h1>RC 科研验收全流程</h1><p>本地证据报告。开发与独立保留、训练与整机、流程完成与科学突破分别报告。展开查看用户问题、完整回答、工具证据、实际源码、评测与评审。</p>'+''.join(sections)
    # Publish a local UTF-8 artifact; no external upload.
    temporary=target.with_suffix('.html.tmp')
    temporary.write_text(document,encoding='utf8')
    temporary.replace(target)
    print(target)


if __name__=='__main__':main()
