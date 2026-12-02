"""Reconcile the ORIGINAL iteration-6 timeout; never replay a paid dispatch."""
import hashlib,json,subprocess
import run_a14_idea_revision as campaign
from researchclaw.core.artifacts import write_json,file_hash,workspace_lock
OUT=campaign.OUT;ROOT=campaign.ROOT
def normalized(source):return source.replace('\\','/').lower().rstrip('/')
def main():
    with workspace_lock(OUT):
        folder=OUT/'iteration-6';receipt=folder/'development-evaluation.json'
        if receipt.exists():print('Already reconciled; no execution replay');return
        stderr=ROOT/'.cpu-runtime/a14-idea-revision-v2.stderr';text=stderr.read_text(encoding='utf8')
        if 'timed out after 600 seconds' not in text or 'iteration-6' not in text or '/driver.py' not in text:raise RuntimeError('Original timeout evidence missing')
        coding=json.loads((folder/'coding-receipt.json').read_text(encoding='utf8'))
        assert coding['source_hash']==file_hash(folder/'candidate/compression.py')
        source=normalized(str(folder/'candidate'))
        allowed={source,'/run/desktop/mnt/host/'+source[0]+source[2:],'/host_mnt/'+source[0]+source[2:]}
        stopped=[];image='sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016'
        for cid in subprocess.check_output(['docker','ps','-q'],text=True).split():
            row=json.loads(subprocess.check_output(['docker','inspect',cid],text=True))[0]
            mounts=row.get('Mounts',[])
            own=any(m.get('Destination')=='/candidate' and normalized(m['Source']) in allowed for m in mounts)
            if own:
                if row['Image']!=image or row['Config']['Cmd']!=['python','/driver.py','development']:raise RuntimeError('Experiment process identity mismatch')
                subprocess.run(['docker','stop','--time','5',cid],capture_output=True,check=True,timeout=20);stopped.append(cid)
        report=dict(valid=False,target_met=False,approach_target_met=False,rows=[],failures=[dict(kind='independent_runner_timeout',seconds=600,error='Actual sixth candidate exceeded evaluator wall-time; no completed correctness/latency result; beam compression search is a bad case',owned_containers_stopped=stopped)],candidate_sha256=coding['source_hash'],runner_image=image,dataset_packet_hash=file_hash(folder/'development-dataset-packet.json'),reconciled_from_original_stderr_sha256=file_hash(stderr),new_paid_calls=0,full_research_complete=False)
        write_json(receipt,report);write_json(folder/'timeout-reconciliation.json',report)
        campaign.rc.record('RC.independent_evaluator.timeout_reconciled',dict(original_stderr_sha256=file_hash(stderr),iteration=6,no_model_or_code_replay=True),report)
        print(json.dumps(report),flush=True)
if __name__=='__main__':main()
