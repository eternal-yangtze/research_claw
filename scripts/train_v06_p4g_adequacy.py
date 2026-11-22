"""Train and evaluate the frozen P4G retrieval-adequacy gate."""
from __future__ import annotations
import argparse, hashlib, json, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path
import joblib, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT/'src'))
from researchclaw.knowledge.adequacy_gate import adequacy_features
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def percentile(v,p):
    s=sorted(v); q=(len(s)-1)*p; a=int(q); b=min(a+1,len(s)-1); return s[a]+(s[b]-s[a])*(q-a)
def report(y,prob,threshold):
    pred=(np.asarray(prob)>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {'gap_recall':tp/(tp+fn) if tp+fn else 0.0,'false_escalation':fp/(fp+tn) if fp+tn else 0.0,
            'balanced_accuracy':balanced_accuracy_score(y,pred),'auroc':roc_auc_score(y,prob),'auprc':average_precision_score(y,prob),
            'counts':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)},'expand_rate':float(pred.mean())}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--model-output',type=Path,required=True); a=ap.parse_args()
    pp=ROOT/'self-revisev0.6/artifacts/p4g-adequacy-gate-r1/protocol.json'; p=json.loads(pp.read_text())
    dp=ROOT/'self-revisev0.5/artifacts/fetched/workspace/p3/fullcorpus-r1/data.json'; tp=ROOT/'self-revisev0.5/artifacts/fetched/fullcorpus-release-r1/restored/workspace/p3/fullcorpus-gpt-teacher-r1/teacher.json'
    if sha(dp)!=p['data_sha256'] or sha(tp)!=p['teacher_sha256']: raise RuntimeError('label source identity mismatch')
    rows=json.loads(dp.read_text(encoding='utf8')); teacher=json.loads(tp.read_text(encoding='utf8'))['scores']
    prepared=[]
    for row in rows:
        if row['benchmark']!='qasper': continue
        labels=list(row['labels'])
        if row['split']=='train' and row['question_id'] in teacher:
            labels=[int(bool(gold or grade>=2)) for gold,grade in zip(labels,teacher[row['question_id']])]
        for k in p['prefixes']:
            prepared.append({'split':row['split'],'question_id':row['question_id'],'prefix':k,
                'x':adequacy_features(row['question'],row['bm25_scores'],row['dense_scores'],row['rrf_scores'],k)[0],
                'y':int(not any(labels[:k]))})
    def xy(split,prefix=None):
        z=[r for r in prepared if r['split']==split and (prefix is None or r['prefix']==prefix)]
        return np.vstack([r['x'] for r in z]),np.asarray([r['y'] for r in z]),z
    tx,ty,_=xy('train'); vx,vy,_=xy('validation',p['deployment_prefix']); selection=[]
    for c in p['candidates_C']:
        model=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=c,class_weight='balanced',max_iter=1000,random_state=42))]).fit(tx,ty)
        prob=model.predict_proba(vx)[:,1]
        for threshold in p['thresholds']:
            m=report(vy,prob,threshold); selection.append({'C':c,'threshold':threshold,**m,'eligible':m['gap_recall']>=.8 and m['false_escalation']<=.3})
    eligible=[r for r in selection if r['eligible']]
    if not eligible: chosen=sorted(selection,key=lambda r:(-r['balanced_accuracy'],r['false_escalation'],r['C']))[0]; validation_gate=False
    else: chosen=sorted(eligible,key=lambda r:(-r['balanced_accuracy'],r['false_escalation'],r['C']))[0]; validation_gate=True
    final=Pipeline([('scale',StandardScaler()),('classifier',LogisticRegression(C=chosen['C'],class_weight='balanced',max_iter=1000,random_state=42))]).fit(tx,ty)
    a.model_output.parent.mkdir(parents=True,exist_ok=True); joblib.dump(final,a.model_output); loaded=joblib.load(a.model_output)
    hx,hy,hrows=xy('holdout',p['deployment_prefix']); lat=[]; probs=[]
    for x in hx:
        t=time.perf_counter(); probs.append(float(loaded.predict_proba(x.reshape(1,-1))[0,1])); lat.append(time.perf_counter()-t)
    hold=report(hy,probs,chosen['threshold']); hold['latency_p95_seconds']=percentile(lat,.95)
    # P3 is shadow-only: evaluate whether the gate detects gold absence in the visible RRF top5.
    p3p=ROOT/'self-revisev0.6/workspace/p3-evidence-selector-r1/results.json'; p3=json.loads(p3p.read_text(encoding='utf8')); source=ROOT/'self-revisev0.5/workspace/cpu-v051-test-r1'; qs={r['question_id']:r for r in json.loads((source/'questions.json').read_text(encoding='utf8'))}
    p3rows=[]
    for r in p3['retrieval']['records']:
        if r['arm']!='rrf': continue
        scores=[1/(61+i) for i in range(40)]; x=adequacy_features(qs[r['question_id']]['question'],scores,scores,scores,5); prob=float(loaded.predict_proba(x)[0,1]); y=int(not any(i in set(qs[r['question_id']]['gold']) for i in r['ranking'][:5])); p3rows.append({'scope':r['scope'],'question_id':r['question_id'],'needs_expand':prob>=chosen['threshold'],'probability':prob,'known_gap':bool(y)})
    p3summary={s:report(np.asarray([int(r['known_gap']) for r in p3rows if r['scope']==s]),[r['probability'] for r in p3rows if r['scope']==s],chosen['threshold']) for s in ('given-paper','global-diagnostic')}
    gates=p['promotion']; promoted=validation_gate and hold['gap_recall']>=gates['holdout_gap_recall_min'] and hold['false_escalation']<=gates['holdout_false_escalation_max'] and hold['balanced_accuracy']>=gates['holdout_balanced_accuracy_min'] and hold['latency_p95_seconds']<=gates['decision_p95_seconds_max']
    out={'schema_version':1,'created_at':datetime.now(timezone.utc).isoformat(),'protocol_sha256':sha(pp),'data_sha256':sha(dp),'teacher_sha256':sha(tp),'training':{'examples':len(ty),'classes':{'keep':int((ty==0).sum()),'expand':int((ty==1).sum())}},'selection':selection,'chosen':chosen,'validation_gate':validation_gate,'holdout':hold,'p3_shadow':{'summary':p3summary,'records':p3rows,'changes_ranking_or_answer':False},'model':{'path':str(a.model_output),'sha256':sha(a.model_output),'loadable':True},'promotion':promoted}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8'); print(json.dumps({'training':out['training'],'chosen':chosen,'holdout':hold,'p3':p3summary,'promotion':promoted}))
if __name__=='__main__': main()
