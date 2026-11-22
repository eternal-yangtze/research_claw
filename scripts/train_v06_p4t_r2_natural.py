"""Run the frozen P4T-R2 natural-candidate relevance experiment."""
from __future__ import annotations

import argparse, hashlib, json, os, statistics, sys, time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from researchclaw.knowledge.benchmark_metrics import retrieval_metrics
from researchclaw.knowledge.cpu_models import CPUReranker
from researchclaw.knowledge.gpu_client import MINILM_REVISION
from researchclaw.knowledge.trained_relevance import relevance_features

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def pct(xs, p):
    xs=sorted(xs); q=(len(xs)-1)*p; a=int(q); b=min(a+1,len(xs)-1)
    return xs[a]+(xs[b]-xs[a])*(q-a)
def avg(rows): return {k:sum(r[k] for r in rows)/len(rows) for k in rows[0]}
def metrics(labels, scores):
    order=sorted(range(len(scores)), key=lambda i:(-scores[i],i))
    return retrieval_metrics(order,{i:int(v) for i,v in enumerate(labels)},k=5)
def deltas(a,b): return {k:a[k]-b[k] for k in ("Recall@5","MRR@5","nDCG@5")}
def scaled(values):
    x=np.asarray(values,dtype=float); lo=float(x.min()); hi=float(x.max())
    return ((x-lo)/(hi-lo)).reshape(-1,1) if hi>lo else np.zeros((len(x),1))
def matrix(row, neural):
    base=relevance_features(row["question"],[x[:600] for x in row["documents"]],neural)
    return np.hstack((base,scaled(row["bm25_scores"]),scaled(row["dense_scores"]),scaled(row["rrf_scores"])))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output",type=Path,required=True); ap.add_argument("--model-output",type=Path,required=True); a=ap.parse_args()
    pp=ROOT/"self-revisev0.6/artifacts/p4t-r2-natural-relevance-r1/protocol.json"; p=json.loads(pp.read_text(encoding="utf8"))
    dp=ROOT/p["data"]["path"]
    if sha(dp)!=p["data"]["sha256"]: raise RuntimeError("natural candidate data hash mismatch")
    groups=[x for x in json.loads(dp.read_text(encoding="utf8")) if x["benchmark"]=="qasper"]
    counts={s:sum(x["split"]==s for x in groups) for s in ("train","validation","holdout")}
    if counts!={"train":120,"validation":64,"holdout":96}: raise RuntimeError(f"split mismatch: {counts}")
    os.environ.update(HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",RESEARCHCLAW_CPU_LOCAL_ONLY="true")
    mini=CPUReranker("cross-encoder/ms-marco-MiniLM-L6-v2",MINILM_REVISION); prepared=[]; lat=[]
    for n,g in enumerate(groups,1):
        t=time.perf_counter(); scores=mini.score(g["question"],[x[:600] for x in g["documents"]]); lat.append(time.perf_counter()-t)
        prepared.append({**g,"mini":scores,"x":matrix(g,scores)}); print("features",n,len(groups),g["split"],flush=True)
    train=[x for x in prepared if x["split"]=="train"]
    tx=np.vstack([x["x"] for x in train]); ty=np.asarray([y for x in train for y in x["labels"]])
    validation=[x for x in prepared if x["split"]=="validation"]
    selection=[]
    for c in p["model"]["candidates_C"]:
        model=Pipeline([("scale",StandardScaler()),("classifier",LogisticRegression(C=c,class_weight="balanced",max_iter=1000,random_state=42))]).fit(tx,ty)
        for threshold in p["model"]["gate_thresholds"]:
            base=[]; gated=[]; applied=0
            for row in validation:
                prob=model.predict_proba(row["x"])[:,1]; use=float(prob.max())>=threshold; applied+=use
                base.append(metrics(row["labels"],row["mini"])); gated.append(metrics(row["labels"],prob if use else row["mini"]))
            bm,gm=avg(base),avg(gated); ds=deltas(gm,bm)
            selection.append({"C":c,"threshold":threshold,"apply_rate":applied/len(validation),"baseline":bm,"gated":gm,"deltas":ds,"eligible":min(ds.values())>=-p["promotion_gates"]["maximum_primary_regression"]})
    eligible=[x for x in selection if x["eligible"]]
    chosen=sorted(eligible,key=lambda x:(-x["gated"]["nDCG@5"],x["apply_rate"],x["C"]))[0]
    final=Pipeline([("scale",StandardScaler()),("classifier",LogisticRegression(C=chosen["C"],class_weight="balanced",max_iter=1000,random_state=42))]).fit(tx,ty)
    a.model_output.parent.mkdir(parents=True,exist_ok=True); joblib.dump(final,a.model_output); loaded=joblib.load(a.model_output)
    def evaluate(rows):
        base=[]; gated=[]; applied=0
        for row in rows:
            prob=loaded.predict_proba(row["x"])[:,1]; use=float(prob.max())>=chosen["threshold"]; applied+=use
            base.append(metrics(row["labels"],row["mini"])); gated.append(metrics(row["labels"],prob if use else row["mini"]))
        bm,gm=avg(base),avg(gated); return {"groups":len(rows),"apply_rate":applied/len(rows),"baseline":bm,"gated":gm,"deltas":deltas(gm,bm)}
    hold=evaluate([x for x in prepared if x["split"]=="holdout"])
    p3p=ROOT/"self-revisev0.6/workspace/p3-evidence-selector-r1/results.json"; p3=json.loads(p3p.read_text(encoding="utf8"))
    src=ROOT/"self-revisev0.5/workspace/cpu-v051-test-r1"; qs={x["question_id"]:x for x in json.loads((src/"questions.json").read_text(encoding="utf8"))}; docs={x["id"]:x for x in json.loads((src/"documents.json").read_text(encoding="utf8"))}
    bases={(x["scope"],x["question_id"]):x for x in p3["retrieval"]["records"] if x["arm"]=="rrf"}; minis={(x["scope"],x["question_id"]):x for x in p3["minilm"]["records"]}; records=[]; combined=[]
    for key,b in bases.items():
        top=b["ranking"][:10]; views=[f'{docs[i]["title"]}\n{docs[i]["section"]}\n{docs[i]["text"][:600]}' for i in top]; mr=minis[key]
        fake={"question":qs[key[1]]["question"],"documents":views,"bm25_scores":[1/(i+1) for i in range(10)],"dense_scores":mr["scores"],"rrf_scores":[1/(60+i+1) for i in range(10)]}
        t=time.perf_counter(); x=matrix(fake,mr["scores"]); prob=loaded.predict_proba(x)[:,1]; use=float(prob.max())>=chosen["threshold"]; head=time.perf_counter()-t; combined.append(mr["latency_seconds"]+head)
        score=prob if use else mr["scores"]; order=sorted(range(10),key=lambda i:(-score[i],top[i])); ranking=[top[i] for i in order]+b["ranking"][10:]
        records.append({"scope":key[0],"question_id":key[1],"applied":use,"metrics":retrieval_metrics(ranking,{i:1 for i in qs[key[1]]["gold"]},k=5)})
    p3sum={}
    for scope in ("given-paper","global-diagnostic"):
        gm=avg([x["metrics"] for x in records if x["scope"]==scope]); bm=p3["retrieval"]["summary"][scope]["cpu-minilm"]
        p3sum[scope]={"groups":sum(x["scope"]==scope for x in records),"apply_rate":sum(x["scope"]==scope and x["applied"] for x in records)/sum(x["scope"]==scope for x in records),"baseline":bm,"gated":gm,"deltas":deltas(gm,bm)}
    all_ds=[hold["deltas"],*[x["deltas"] for x in p3sum.values()]]; gain=max(v for d in all_ds for v in d.values()); regression=min(v for d in all_ds for v in d.values()); p95=pct(combined,.95)
    promoted=regression>=-p["promotion_gates"]["maximum_primary_regression"] and gain>=p["promotion_gates"]["minimum_one_primary_gain"] and p95<=p["promotion_gates"]["combined_p95_seconds"]
    out={"schema_version":1,"created_at":datetime.now(timezone.utc).isoformat(),"protocol_sha256":sha(pp),"data":{"sha256":sha(dp),"counts":counts},"selection":selection,"chosen":chosen,"model":{"path":str(a.model_output),"sha256":sha(a.model_output),"loadable":loaded.predict_proba(tx[:2]).shape==(2,2)},"natural_holdout":hold,"p3_regression":{"source_sha256":sha(p3p),"summary":p3sum,"combined_p95_seconds":p95,"records":records},"feature_latency_p95_seconds":pct(lat,.95),"promotion":promoted,"promotion_reason":{"worst_delta":regression,"best_gain":gain,"p95_seconds":p95}}
    a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n",encoding="utf8"); print(json.dumps({"chosen":chosen,"holdout":hold,"p3":p3sum,"promotion":promoted,"reason":out["promotion_reason"]}))
if __name__=="__main__": main()
