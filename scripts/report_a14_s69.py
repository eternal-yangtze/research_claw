"""Render every recorded RC question/answer locally, with raw artifacts and diffs."""
import difflib,html,json
from pathlib import Path
from researchclaw.core.artifacts import file_hash,write_json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'.cpu-runtime/a14-s6-s9-v1'
def main():
    completion=json.loads((OUT/'completion.json').read_text(encoding='utf8'))
    entries=[]
    for path in sorted((OUT/'interaction-transcript').glob('*.json')):
        row=json.loads(path.read_text(encoding='utf8'));row['artifact']=path.name;entries.append(row)
    for path in sorted(OUT.glob('iteration-*/candidate/compression.py')):
        previous=ROOT/'.cpu-runtime/a14-query-research-v1/query-project/compression.py' if path.parts[-3]=='iteration-1' else OUT/f"iteration-{int(path.parts[-3].split('-')[-1])-1}/candidate/compression.py"
        diff=''.join(difflib.unified_diff(previous.read_text(encoding='utf8').splitlines(True),path.read_text(encoding='utf8').splitlines(True),fromfile=str(previous),tofile=str(path)))
        (path.parent.parent/'source.diff').write_text(diff,encoding='utf8')
    claims=[];sources=json.loads((ROOT/'.cpu-runtime/a14-query-research-v1/library-first-evidence.json').read_text(encoding='utf8'))['sources']
    for source in sources:
        if not source.get('pages'):continue
        page=next((p for p in source['pages'] if len(p['text'].strip())>100),source['pages'][0])
        quote=page['text'].strip()[:100]
        claims.append(dict(text='Bounded-error functional compression/analytics is already covered by '+source['title'],status='directly_covered',evidence=[dict(sha256=source['sha256'],page=page['page'],quote=quote)]))
    from researchclaw.experiments.corpus_assessment import assess_claims
    assessment=assess_claims(claims,sources);assessment['semantic_limitation']='Exact quotations resolve, but title-page quotes establish subject coverage only; use final silver review for claim-level analysis, no human gold or global originality claim.'
    write_json(OUT/'corpus-relative-assessment.json',assessment)
    usage=[]
    for path in sorted(OUT.glob('*-response.json')):
        payload=json.loads(path.read_text(encoding='utf8'));usage.append(dict(call=path.name,kind='LLM delegated review',usage=payload.get('usage'),pricing='not supplied; no invented currency cost'))
    for folder in sorted(OUT.glob('iteration-*')):
        path=folder/'opencode.jsonl'
        if path.exists():usage.append(dict(call=str(path.relative_to(OUT)),kind='real OpenCode',usage='see raw provider step records; not inferred from review usage'))
    write_json(OUT/'usage-index.json',usage)
    artifacts=[dict(path=str(p.relative_to(OUT)),sha256=file_hash(p),bytes=p.stat().st_size) for p in OUT.rglob('*') if p.is_file() and not {'opencode','raw-data'}.intersection(p.relative_to(OUT).parts) and p.name not in ('artifact-manifest.json','full-process.html') and not p.name.startswith('.')]
    write_json(OUT/'artifact-manifest.json',dict(files=artifacts,completion=completion,private_originals_included=False))
    blocks=[]
    for row in entries:
        blocks.append('<details><summary>'+html.escape(f"{row['sequence']:04d} · {row['kind']} · {row['artifact']}")+'</summary><h3>实际问题／请求</h3><pre>'+html.escape(json.dumps(row['question'],ensure_ascii=False,indent=2))+'</pre><h3>RC 实际回答／结果</h3><pre>'+html.escape(json.dumps(row['answer'],ensure_ascii=False,indent=2))+'</pre></details>')
    document='''<!doctype html><meta charset="utf-8"><title>A14 × RC 全流程记录</title><style>body{max-width:1100px;margin:32px auto;font:16px/1.6 system-ui;background:#f7f8fa;color:#202734}details{background:white;margin:12px 0;padding:14px;border:1px solid #d6dce4;border-radius:8px}summary{cursor:pointer}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:13px/1.6 monospace}input{width:90%;padding:12px}</style><h1>A14 × RC：完整交互与迭代记录</h1><p>每条记录包含实际请求和回答，不以总结替代原文。所有人工节点均为用户授权的 LLM 代理评审，人工 gold 数为零。原始 OpenCode 事件、逐轮源码、diff、冻结数据和独立评估 JSON 位于相邻目录。确认集只在候选选择后开启，没有用于后续模型调参。</p><pre>'''+html.escape(json.dumps(completion,ensure_ascii=False,indent=2))+'''</pre><input id="filter" placeholder="筛选交互记录：例如 contract、review、sunspots"><p>展开记录可以查看完整内容；较长内容来自真实完整回答。</p>'''+''.join(blocks)+'''<script>document.getElementById('filter').oninput=e=>{for(const d of document.querySelectorAll('details'))d.hidden=!d.textContent.toLowerCase().includes(e.target.value.toLowerCase())}</script>'''
    (OUT/'full-process.html').write_text(document,encoding='utf8')
    print(json.dumps(dict(transcript_entries=len(entries),artifacts=len(artifacts),viewer=str(OUT/'full-process.html'))))
if __name__=='__main__':main()
