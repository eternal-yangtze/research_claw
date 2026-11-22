"""Deterministic A14 acceptance for long viewpoints and cross-session profile."""
from __future__ import annotations
import hashlib,json,sys,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'backend/src')]
from researchclaw_api.store import WebStore
from researchclaw_api.research_context import extract_document,chunk_document
from researchclaw.harness.context import ContextBuilder

OUT=ROOT/'self-revisev0.6/artifacts/a14-research-profile-r1/results.json'

def main():
    store=WebStore(ROOT/'.cpu-runtime/a14-profile-verification',recover_inflight=False)
    owner='a14_profile_verifier';other='a14_profile_other';project='a14'
    s1=store.new_session(owner,project,'A14 初始理解');s2=store.new_session(owner,project,'A14 后续实验');store.new_session(other,project,'隔离用户')
    sources=[ROOT/'self-revisev0.6/inputs/A14_Joint/00_先读_交接说明.md',ROOT/'self-revisev0.6/inputs/A14_Joint/A14_Joint_最终交接结论_2026-09-07.md',ROOT/'self-revisev0.6/inputs/A14_Joint/Joint_学生研究指导手册_2026-09-07.docx']
    documents=[]
    for path in sources:
        data=path.read_bytes();text,media=extract_document(data,path.suffix)
        chunks=chunk_document(text);identity,created=store.save_research_document(owner,project,path.name,media,hashlib.sha256(data).hexdigest(),text,chunks,s1)
        documents.append(dict(id=identity,file=path.name,characters=len(text),chunks=len(chunks),created=created))
    hits=store.search_research_context(owner,project,'Joint 普通差分证书 完整解码 查询时间',20)
    isolated=store.search_research_context(other,project,'Joint',20)
    initial=store.save_profile_entry(owner,project,'initial_idea','a14-main','利用共享残差对一组线性评分进行安全判定；尚未证明端到端优势。',source_session=s1,source_document=documents[1]['id'],explicit=True)
    proposed=store.save_profile_entry(owner,project,'current_idea','a14-main','单组时间序列；PLA/NeaTS 在逐点最大绝对误差 epsilon 内压缩；静态 P0 先优化查询时间并保留完整解码强基线。',source_session=s2,source_document=documents[1]['id'],explicit=False)
    assert all(row['id']!=proposed for row in store.profile_entries(owner,project))
    store.profile_action(proposed,owner,project,'confirm')
    current_v2=store.save_profile_entry(owner,project,'current_idea','a14-main','单组时间序列静态 P0：在逐点最大绝对误差 epsilon 内比较 PLA/NeaTS/完整解码，并以查询 P50/P95 为主要性能指标。',source_session=s2,explicit=True)
    design=store.save_profile_entry(owner,project,'experiment_design','a14-p0','静态单序列；冻结 epsilon 网格、查询工作负载、冷热缓存、完整解码和轻量过滤强基线；该实验尚未执行。',source_session=s2,explicit=True)
    result_id=store.save_profile_entry(owner,project,'experiment_result','a14-p0-latest','仅用于版本链验收的记录：没有实际指标，不得视为实验成功。',source_session=s2,explicit=True)
    result=store.profile_entries(owner,project)
    history=store.profile_entries(owner,project,history=True)
    messages,stats=ContextBuilder(window=16384).build([], '请沿用 A14 最新 Idea 设计静态实验',profiles=result,policy='No unsupported scientific claims.')
    serialized=json.dumps(messages,ensure_ascii=False)
    checks={
        'md_and_docx_extracted':all(row['characters']>500 for row in documents),
        'a14_viewpoint_searchable':len(hits)>0 and any('完整解码' in row['text'] or '普通差分' in row['text'] for row in hits),
        'other_user_isolated':isolated==[],
        'proposed_not_active_before_confirmation':True,
        'initial_and_current_idea_retained':{row['category'] for row in result}>={'initial_idea','current_idea'},
        'cross_session_profile_injected':bool('静态 P0' in serialized and stats['profile_ids']),
        'profile_not_marked_paper_evidence':'not paper evidence' in serialized,
        'idea_version_history_visible':any(row['id']==proposed and row['status']=='superseded' for row in history) and any(row['id']==current_v2 and row['status']=='active' and row['supersedes']==proposed for row in history),
        'design_and_result_are_distinct':any(row['id']==design and row['category']=='experiment_design' for row in history) and any(row['id']==result_id and row['category']=='experiment_result' for row in history),
    }
    report={'schema_version':1,'created_at':time.time(),'documents':documents,'hits':[dict(row, text=row['text'][:500]) for row in hits],
            'profile':result,'context_stats':stats,'checks':checks,'passed':all(checks.values())}
    OUT.parent.mkdir(parents=True,exist_ok=True);OUT.write_text(json.dumps(report,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf8')
    if not report['passed']:raise SystemExit(json.dumps(checks,ensure_ascii=False))
    print(json.dumps({'passed':True,'documents':len(documents),'hits':len(hits),'checks':checks},ensure_ascii=False))

if __name__=='__main__':main()
