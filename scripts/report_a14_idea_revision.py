"""Render exact recorded RC questions/answers and all candidate experiments."""
import html,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/('.cpu-runtime/a14-float-idea-v3' if os.environ.get('RC_A14_VARIANT')=='float_v3' else '.cpu-runtime/a14-idea-revision-v2')
def pretty(value):return html.escape(json.dumps(value,ensure_ascii=False,indent=2))
def main():
    sections=['<!doctype html><meta charset="utf-8"><title>A14 Idea 修订真实实验记录</title><style>body{max-width:1150px;margin:40px auto;font:16px/1.7 system-ui;padding:0 20px}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #bbb}pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f4f5f7;padding:16px}summary{cursor:pointer}details{margin:12px 0}</style><h1>A14 Idea 修订真实实验记录</h1><p>这里展示候选方法实验，不把基线当作我们的方法。LLM 评审不等于人工金标；静态单序列 SUM/MEAN，不代表已复现 NeaTS、流式系统或完整 Plato 定理。</p>']
    for name in ('frozen-contract.json','completion.json','batch-pause.json','closest-confirmation-summary.json','stop-signal.json','review-fact-check.json','experience-receipt.json'):
        p=OUT/name
        if p.exists():sections.append(f'<h2>{html.escape(name)}</h2><pre>{pretty(json.loads(p.read_text(encoding="utf8")))}</pre>')
    sections.append('<h2>所有真实候选实验</h2><table><tr><th>轮次/分区</th><th>数据</th><th>n</th><th>候选 p95(ns)</th><th>最强基线 p95(ns)</th><th>延迟比</th><th>持久化体积比</th><th>逼近门槛</th></tr>')
    for p in sorted(OUT.glob('iteration-*/*-evaluation.json')):
        report=json.loads(p.read_text(encoding='utf8'))
        for row in report.get('rows',[]):
            perf=row['performance'];baseline=min(perf['optimized_certified_prefix']['p95_ns'],perf['legacy_certified_prefix']['p95_ns'])
            cells=[p.parent.name+'/'+p.name,row['dataset'],row['n'],perf['compressed_candidate']['p95_ns'],baseline,round(row['latency_ratio_to_strongest'],3),round(row['sizes']['ratio'],3),row['approach_target_met']]
            sections.append('<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in cells)+'</tr>')
        if report.get('failures'):sections.append('<tr><td colspan="8"><pre>'+pretty(report['failures'])+'</pre></td></tr>')
    sections.append('</table><p>体积比指同样 zlib 压缩的 JSON 查询索引，不代表 Python 驻留内存压缩。构建成本和误差详情见完整评估。v2 的 CO2 确认失败保持原判；v3 把 CO2 移为开发集，以 Macrodata GDP 独立确认。v3 的体积门槛按全部真实开发集总字节量判定，同时逐集列出大小，不回改 v2 的逐数据集门槛。</p><p><a href="../a14-idea-revision-v2/full-process.html">查看 v2 全部负结果及六轮过程</a></p>')
    for filename,title in [('same-kernel-prefix-audit.json','更强的相同查询内核前缀和补充审计'),('supplemental-compression-baselines.json','分段常数与原优化 PLA 补充比较')]:
        path=OUT/filename
        if path.exists():sections.append('<h2>'+title+'</h2><pre>'+pretty(json.loads(path.read_text(encoding='utf8')))+'</pre>')
    sections.append('<h2>完整交互：问题、RC 回答、LLM 分析和实验回执</h2>')
    for p in sorted((OUT/'interaction-transcript').glob('*.json')):
        row=json.loads(p.read_text(encoding='utf8'))
        sections.append('<details><summary>'+html.escape(p.stem+' '+row['kind'])+'</summary><h3>问题 / 请求</h3><pre>'+pretty(row['question'])+'</pre><h3>回答 / 结果</h3><pre>'+pretty(row['answer'])+'</pre></details>')
    target=OUT/'full-process.html';target.write_text('\n'.join(sections),encoding='utf8');print(target)
if __name__=='__main__':main()
