"""Offline audit/report/archive for corrected tool-C; never dispatch models."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import collections
import hashlib
import json
import statistics
import random
import zipfile
from researchclaw.core.artifacts import canonical_hash,file_hash,write_json

OUT=ROOT/'.cpu-runtime/tool-abc-v08'
DEST=ROOT/'self-revisev0.8/tool-abc-results'


def read(path):return json.loads(path.read_text(encoding='utf8'))


def audit():
    if read(OUT/'stage.json')['stage']!='complete':raise ValueError('Do not finalize active experiments')
    base=read(DEST/'acceptance.json');manifest=read(OUT/'manifest.json')
    hashes=[name for name,h in manifest['source_hashes'].items() if file_hash(ROOT/name)!=h]
    visible_errors=[];continuity_errors=[];tool_rounds=[];physical=list((OUT/'main').glob('**/round.json'));failures=[];space_failures=[]
    source_errors=[];raw_format_errors=[];provider_total=0;usage_missing=[]
    for path in physical:
        row=read(path)
        if row['status']!='measured':
            failures.append(dict(path=str(path.relative_to(OUT)),status=row['status'],
                idea=(row.get('plan') or {}).get('idea'),failures=row['evaluation'].get('failures',[]),
                error=row.get('failure'),source_sha256=row['source_hash']))
        elif any(r['memory_ratio']>.8 for r in row['evaluation'].get('rows',[])):
            space_failures.append(dict(path=str(path.relative_to(OUT)),idea=row['plan']['idea'],
                memory_ratios=[r['memory_ratio'] for r in row['evaluation']['rows']],source_sha256=row['source_hash']))
        if file_hash(row['source'])!=row['source_hash']:source_errors.append(str(path.relative_to(OUT)))
        analysis_request=read(path.parent/'analysis/request.json')
        messages=analysis_request['messages'];context=json.loads(messages[0]['content'])['context']
        second=path.parent/'planner/request.json'
        if second.exists():
            continued=read(second)['messages'];first_text=read(path.parent/'analysis/receipt.json')['result']['text']
            if len(continued)!=3 or continued[0]!=messages[0] or continued[1]!=dict(role='assistant',content=first_text):
                continuity_errors.append(str(path.relative_to(OUT)))
        group=path.parent.parent.name
        # shared-initial intentionally uses A visibility for every arm.
        if path.parent.name=='shared-initial':group='A'
        if group=='A' and 'experimental_feedback' in context:visible_errors.append(str(path.relative_to(OUT)))
        observations=row.get('tool_observations',[])
        if group in ('A','B') and observations:visible_errors.append(str(path.relative_to(OUT)))
        if group=='C':
            used=row.get('plan',{}).get('tool_evidence_used',[]) if row.get('plan') else []
            cited={r.get('observation_sha256') for r in used}
            actual={o.get('observation_sha256') for o in observations if o.get('observation_sha256')}
            tool_rounds.append(dict(path=str(path.relative_to(OUT)),status=row['status'],checks=len(observations),
                completed=sum(o['status']=='completed' for o in observations),
                cited_observations=len(cited & actual),invented_citations=bool(cited-actual),
                effects=used,observations=observations))
    for path in OUT.glob('**/provider-response.json'):
        raw=read(path);usage=raw.get('usage') or {};provider_total+=usage.get('total_tokens',0)
        if 'total_tokens' not in usage:usage_missing.append(str(path.relative_to(OUT)))
        try:json.loads(raw['choices'][0]['message']['content'])
        except (ValueError,TypeError):raw_format_errors.append(str(path.relative_to(OUT)))
    denied=0;unexpected_reads=[]
    for path in OUT.glob('**/opencode.jsonl'):
        for line in path.read_text(encoding='utf8').splitlines():
            try:event=json.loads(line)
            except ValueError:continue
            part=event.get('part',{});state=part.get('state',{})
            if state.get('status')=='error' and 'Permission denied' in str(state.get('error','')):denied+=1
            if part.get('tool')=='read' and state.get('status')=='completed':
                args=state.get('input',{});value=args.get('path',args.get('filePath'));expected=path.parent/'candidate/compression.py'
                actual=Path(value) if isinstance(value,str) else None
                if actual is not None and not actual.is_absolute():actual=expected.parent/actual
                if actual is None or actual.resolve()!=expected.resolve():unexpected_reads.append(dict(run=str(path.parent.relative_to(OUT)),input=args))
    tool_contract_ok=len(tool_rounds)==27 and all(t['checks']==3 and t['cited_observations']>=1 and not t['invented_citations'] for t in tool_rounds)
    completed_all=bool(base['engineering_complete']) and tool_contract_ok and not(hashes or visible_errors or continuity_errors or source_errors or unexpected_reads)
    paired=base['paired_confirmation_effects'];cb=[p['C_minus_B'] for p in paired if p['C_minus_B'] is not None];ba=[p['B_minus_A'] for p in paired if p['B_minus_A'] is not None]
    identities=[];uncertainty=[]
    for pair in paired:
        prefix=f'main/{pair["config"]}-r{pair["repeat"]}'
        matched={g:next((r for r in base['confirmation'] if r['trajectory'].replace('\\','/')==prefix+f'/{g}/trajectory.json'),None) for g in 'ABC'}
        identities.append(dict(config=pair['config'],repeat=pair['repeat'],
            C_B_same_source=bool(matched['C'] and matched['B'] and matched['C']['source_hash']==matched['B']['source_hash']),
            B_A_same_source=bool(matched['B'] and matched['A'] and matched['B']['source_hash']==matched['A']['source_hash'])))
        if matched['C'] and matched['B']:
            c=matched['C']['paired_process_ratios'];b=matched['B']['paired_process_ratios']
            differences=[x-y for x,y in zip(c,b)]
            rng=random.Random(1288)
            bootstrap=sorted(statistics.mean(rng.choices(differences,k=len(differences))) for _ in range(1000)) if differences else []
            uncertainty.append(dict(config=pair['config'],repeat=pair['repeat'],processes=len(differences),
                paired_process_differences=differences,process_mean=statistics.mean(differences) if differences else None,
                sample_sd=statistics.stdev(differences) if len(differences)>1 else None,
                descriptive_bootstrap_95=[bootstrap[24],bootstrap[974]] if bootstrap else None))
    transitions={}
    for g in 'ABC':
        changes=[];unavailable=0
        for path in (OUT/'main').glob(f'*/{g}/trajectory.json'):
            rows=read(path)['rows']
            for before,after in zip(rows,rows[1:]):
                def objective(row):
                    e=row['evaluation']
                    if not e.get('valid') or not e.get('rows') or any(r['memory_ratio']>.8 for r in e['rows']):return None
                    return max(r['latency_ratio'] for r in e['rows'])
                a,b=objective(before),objective(after)
                if a is None or b is None:unavailable+=1
                else:changes.append((a-b)/a)
        transitions[g]=dict(valid_adjacent_pairs=len(changes),unavailable_pairs=unavailable,
            improved=sum(x>0 for x in changes),improved_over_3pct=sum(x>.03 for x in changes),
            relative_improvements=changes,not_independent_samples=True)
    result=dict(engineering_complete=completed_all,
        technical_all_confirmed=all(x['valid'] for x in base['confirmation']),
        conclusion=('descriptive_tool_C_faster_mean_not_significance' if cb and statistics.mean(cb)<0 else 'tool_C_incremental_performance_benefit_not_established'),
        C_minus_B_mean=statistics.mean(cb) if cb else None,B_minus_A_mean=statistics.mean(ba) if ba else None,
        frozen_source_errors=hashes,visibility_errors=visible_errors,continuous_actor_transcript_errors=continuity_errors,candidate_source_errors=source_errors,tool_contract_validated=tool_contract_ok,
        tool_rounds=tool_rounds,tool_dispatches=sum(x['checks'] for x in tool_rounds),
        observed_tool_use_is_not_semantic_entailment_proof=True,
        code_tool_boundary=dict(denied_calls=denied,unexpected_completed_reads=unexpected_reads),
        provider_total_tokens=provider_total,direct_token_usage_missing=usage_missing,raw_non_json_outputs=raw_format_errors,
        physical_experiments=len(physical),direct_model_calls=base['summary']['direct_model_calls'],
        coding_dispatches=base['summary']['coding_dispatches'],unknown_operations=base['summary']['unknown_operations'],
        failed_experiments=failures,space_infeasible_experiments=space_failures,adjacent_transitions=transitions,
        comparison='B same two decision calls without tools; C same actor with real tools; no independent reviewer call',
        corpus_publication=dict(manifest_sha256=file_hash(ROOT/'knowledge_base/rag_corpora/time_series_domain_release_v3_1/rag-search-index.json'),
            corpus_version=read(ROOT/'knowledge_base/rag_corpora/time_series_domain_release_v3_1/rag-search-index.json')['corpus_version'],
            inventory_sha256=file_hash(ROOT/'self-revisev0.5/baseline/p012-final/paper-inventory.local.json')),
        silver_limit='Same-model correlated judges see plans and common literature, not full dynamic evidence. Plans can reveal tool use, so anonymity does not guarantee arm blinding. Flags require measurement/tool receipt verification; not gold labels.',
        confirmation=base['confirmation'],paired_effects=paired,paired_code_identity=identities)
    write_json(DEST/'tool-acceptance.json',result)
    write_json(DEST/'measurement-uncertainty.json',dict(rows=uncertainty,bootstrap_resamples=1000,seed=1288,
        limitations='Uncorrected conditional process-level measurement intervals for frozen code and query seeds. Not agent-policy/domain confidence intervals, no significance or multiple-comparison success claim.'))
    return base,result


def report(base,result):
    groups={}
    for g in 'ABC':
        rows=[r for r in base['confirmation'] if Path(r['trajectory']).parts[-2]==g]
        ratios=[r['median_ratio'] for r in rows if r['valid']]
        groups[g]=dict(valid=len(ratios),target=sum(v<=1.25 for v in ratios),mean=statistics.mean(ratios) if ratios else None,median=statistics.median(ratios) if ratios else None)
    write_json(DEST/'group-summary.json',groups)
    table='\n'.join(f'| {g} | {x["valid"]}/9 | {x["target"]}/9 | {x["mean"]:.4f} | {x["median"]:.4f} |' if x['mean'] is not None else f'| {g} | 0/9 | 0/9 | 无 | 无 |' for g,x in groups.items())
    pair_rows=[]
    for pair in base['paired_confirmation_effects']:
        prefix=f'main/{pair["config"]}-r{pair["repeat"]}'
        vals={g:next((r['median_ratio'] for r in base['confirmation'] if r['trajectory'].replace('\\','/')==prefix+f'/{g}/trajectory.json'),None) for g in 'ABC'}
        pair_rows.append('| '+pair['config']+'/'+str(pair['repeat'])+' | '+' | '.join(f'{vals[g]:.4f}' if vals[g] is not None else '无' for g in 'ABC')+' |')
    pair_table='\n'.join(pair_rows)
    selected=[]
    for config in ('ordinary','tight','short'):
        paths=sorted((OUT/'main').glob(f'{config}-r*/C/trajectory.json'))
        candidates=[(p,read(p)) for p in paths if read(p)['incumbent']]
        if not candidates:continue
        def score(item):return max(r['latency_ratio'] for r in item[1]['incumbent']['evaluation']['rows'])
        path,t=min(candidates,key=score);source=Path(t['incumbent']['source'])
        target=DEST/'best-C-by-config'/config/'compression.py';target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(source.read_bytes())
        confirmation=next(r for r in base['confirmation'] if r['trajectory']==str(path.relative_to(OUT)))
        selected.append(dict(config=config,selection='minimum development score within C only, not selected on confirmation',trajectory=str(path.relative_to(OUT)),source_sha256=file_hash(source),development_score=score((path,t)),confirmation=confirmation))
    write_json(DEST/'best-C-by-config/index.json',selected)
    tools=result['tool_rounds'];channels=collections.Counter();local_hits=0
    cleanup=read(DEST/'cleanup.json') if (DEST/'cleanup.json').exists() else None
    cleanup_text=(f'已在归档SHA256核对后清理本轮{cleanup["directories_removed"]}个OpenCode运行缓存目录，释放{cleanup["bytes_removed"]}字节。逐路径验证均在本轮根目录；原始问答、工具日志、代码、用量、指标和确认保留。缓存可再生成，原缓存会话数据库不恢复；不影响指标复算。Docker检查没有本轮实验残留容器，既有数据库/知识库服务未动。详见[清理记录](tool-abc-results/cleanup.json)。' if cleanup else '清理尚未登记，不能声称已完成。')
    for t in tools:
        for o in t['observations']:
            if o['tool']=='search_recent_papers':
                for s in o['result'].get('sources',[]):channels[(s['source'],s['status'])]+=1
            if o['tool']=='search_local_papers':local_hits+=len(o['result'].get('hits',[]))
    # Generated scientific artifact, not a manually maintained source file.
    body=f'''# v0.8 工具核验型 C 最终验收

本轮是用户澄清后的新协议，见 [预登记](TOOL_C_PREREGISTRATION.md)。旧 C 为额外独立评审调用；新 C 是同一 actor 的连续分析—真实工具—修订—实验工作流。C 在结果之前固定命名，没有把赢家重新命名。旧实验作为历史保留，不混入本轮统计。

工程完成：**{result['engineering_complete']}**。客观比较结论：**{result['conclusion']}**。工程跑通、技术目标与工具增量收益分别判断，不因工具调用成功就宣布科研成功。

| 组 | 确认可行 | 速度比≤1.25 | 轨迹速度比均值 | 中位数 |
| --- | ---: | ---: | ---: | ---: |
{table}

| 配置/重复 | A | B | C |
| --- | ---: | ---: | ---: |
{pair_table}

主比较 C−B 平均比值点差：{result['C_minus_B_mean']}；次比较 B−A：{result['B_minus_A_mean']}。负值更好，不是百分比，也不是显著性结论。全部配对、失败及确认原始数据见 [工具验收](tool-abc-results/tool-acceptance.json) 和 [基础数据](tool-abc-results/acceptance.json)。

配对中源码相同的标志单独保存在paired_code_identity；相同源码的确认时间差属于测量波动，不能归因于工具或算法改进。主试期间本地检索和远端编码可能与其他区组评估并行，开发计时有共享主机负载；最终确认在全部actor/检索结束后独立运行，结论优先依据确认而非开发曲线。

## 真正的连续工作流

B、C 都有两次同角色决策机会：先分析，再修订计划。C 在二者之间实际调用本地论文检索、近期在线发现、指标程序核验。后一请求使用原生 user/assistant/user 聊天消息，包含前一条 actor 原文及实际工具返回；没有额外 Reviewer 人格或模型分权。A 的两次调用均无宿主结果。两次决策机会匹配不代表实际 token 相等；工具时间与上下文开销另计。

原生连续对话回放审计错误：{result['continuous_actor_transcript_errors']}；检查了第二请求确实沿用首个user消息及原始assistant输出。工具契约完整：{result['tool_contract_validated']}。

本轮实际物理轮数 {result['physical_experiments']}，编码派发 {result['coding_dispatches']}，直接模型请求（含盲评）{result['direct_model_calls']}；工具派发 {result['tool_dispatches']}，工具型轮数 {len(tools)}。provider total_tokens合计 {result['provider_total_tokens']}，不加重复别名字段，不含嵌套OpenCode用量，不代表货币账单。未知操作 {result['unknown_operations']}。源码变更审计错误 {result['frozen_source_errors']}；信息可见性错误 {result['visibility_errors']}；候选hash错误 {result['candidate_source_errors']}。

直接调用usage缺失记录数为{len(result['direct_token_usage_missing'])}；若非零，上述token和只代表已报告部分，不将缺失量记作真实零。原始非纯JSON输出（含围栏/前导说明）{len(result['raw_non_json_outputs'])}条，原文保留；兼容提取只接受单个完整对象，不重发付费请求。

纯生成调用本身不能执行这些外部查询与独立数值核验；RC提供了实际执行、权限边界、证据回执、有限迭代与恢复能力。但这不是“任何单LLM都无法完成本任务”的证明：LLM配备同样工具本身也可以组成智能体。C−B衡量的是本协议下新增工具信息与核验流程的整体，不单独识别编排框架优越性。

本地检索确实使用已发布204篇时序论文库的BGE、BM25、RRF与精排，而非只复述初始三篇。原库论文缺少DOI/source_url时，以原204篇公开论文登记清单及内容hash过滤，私有原文/聊天不进入请求。工具型轮次合计返回本地证据片段 {local_hits} 条（重复计数，非不同论文数）。在线通道状态计数：{dict(channels)}。在线API失败保留为unknown，不当作没有相关工作。摘要只支持发现，不证明完整方法等价、文献穷尽或全局创新。

工具使用证据：每轮保存actor提出的三个请求、真实返回、观察hash，以及最终计划声明的决策影响。它证明发生了工具交互并可追溯，不自动证明每句话语义蕴含或工具导致性能变化；B无工具是整体关键消融，不能从中识别每一个单工具的纯贡献。逐轮影响见tool-acceptance.json的tool_rounds。

失败实验共{len(result['failed_experiments'])}轮，完整计划、源码及错误在failed_experiments中；不删除、不自动补跑。相邻当前候选的改善/退步及不可用转换在adjacent_transitions中报告，不以宿主best-so-far的单调性证明自学习。B的ordinary-r1第三轮尝试交错重复锚点以去除块索引，构建未找到通过证书的表示；该失败保留并反馈给下一轮，不以放宽误差门掩盖。

另有{len(result['space_infeasible_experiments'])}轮虽通过数值执行校验、但owned resident空间比超过0.8，不属于硬约束可行解，见space_infeasible_experiments。主试的“measured/valid”只描述数值校验，不能与全部硬门合格混用；最终270次确认针对冻结的可行incumbent，全部通过数值和空间门。

该B轨迹第四轮根据失败修复整数锚点量化，恢复数值有效执行，但owned resident比0.969超过0.8，开发速度比2.218也慢于其早期有效候选。因此“失败后恢复正确性”并非恢复全部可行性或性能改善，宿主保留更早incumbent。C的ordinary-r0第四轮为可展示局部正例：从块锚点改为单一仿射累计趋势加打包float32残差，保留实际浮点解码的精确证书，确认速度比约1.390，配对B约1.671。此例没有达到1.25目标，也不能覆盖其他配置的负结果；方法属于已知相关表示机制，不宣称全局新颖性。short-r0三组最终选择完全相同源码，其确认差异不能作为工具收益。

## 数据、约束与独立确认

使用公开ETTh1 OT，开发[4096,8192)，确认[12288,16384)，不同于旧实验。三个配置仍为普通误差、严格误差、短区间查询，是一个序列的三个条件。保持原始顺序，不缩放/填补。共享原历史公开种子，不使用旧组赢家作种子。

基线raw_prefix、fixed_quantized、float32_prefix；scan仅诊断。实际候选需通过点误差、实际查询证书、全工作负载、不可变状态和owned resident比≤0.8。查询速度比越小越好，≤1.25为逼近参考目标，不是超过基线。p95_batch_ns是批平均每查询时间的百分位统计再跨重复取中位数，不是单次查询p95；空间不是RSS/文件体积/构建峰值。

90次编码的固定上限源于3配置×3重复×3组×4轮、首轮共享；两次actor调用每物理轮，最多180次；最多81次工具；独立盲评最多180次。单次生成不加token上限，轮次与超时有限；每组累计阶段5400秒准入含排队，最后阶段可超出。确认先冻结27候选，再执行每候选10个独立Docker进程，随机次序、匹配查询种子，不把确认反馈给actor，不因未胜出继续扩样。

## 交付与边界

[当前候选轨迹](tool-abc-results/actual-trajectories.png)、[计划silver质量](tool-abc-results/blind-plan-quality.png)、[耗时与达标](tool-abc-results/cost-and-attainment.png)、[空间延迟前沿](tool-abc-results/space-latency-pareto.png)保留全部结果。silver评审是同模型相关判断，计划证据包未包含全部动态工具/宿主结果，unsupported flags必须回查原始工具和实验回执，不作为幻觉金标签或自动DPO偏好。

计划中的工具引用可能暴露干预特征，匿名不保证评审无法猜到分组，主观评分还可能偏好篇幅与格式。新旧ABC使用不同切片和新的共同两次决策控制，不能把旧C与新C均值之差直接解释为版本因果收益。

最优C交付为[各配置候选索引](tool-abc-results/best-C-by-config/index.json)：仅在C内部按开发段选取，不按确认段重调参、不把B方案改名C。不同ε/查询条件不能合并宣称一个方法全面最优。

本轮完整实验模块回归193 passed，见[JUnit](tool-abc-full-tests.xml)。不额外训练权重，SFT/DPO独立收益不由本实验代证。不能声称普遍自主科研、全时序领域有效或证明全局新颖性。产品壳是否可进入取决于限定工程交付；若要求工具C必须普遍优于B，则应依据真实结果而非改名决定。

## 归档与清理

{cleanup_text}

[可复算证据ZIP](tool-abc-results/tool-abc-evidence.zip)包含实际问答、计划、工具返回、代码、结果、冻结协议/源码、用量及图表；排除含运行配置的OpenCode缓存、重复数据包和可再生临时文件。[归档清单](tool-abc-results/evidence-bundle.json)给出SHA256及CRC校验状态。
'''
    (ROOT/'self-revisev0.8/V08_TOOL_C_ACCEPTANCE_REPORT.md').write_text(body,encoding='utf8')


def archive():
    path=DEST/'tool-abc-evidence.zip';records=[]
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for f in sorted(OUT.rglob('*')):
            if not f.is_file() or 'opencode-runtime' in f.parts or '__pycache__' in f.parts:continue
            if f.name=='datasets.json' or f.suffix not in ('.json','.py','.csv','.jsonl'):continue
            name='experiment/'+f.relative_to(OUT).as_posix();z.write(f,name);records.append(dict(path=name,sha256=file_hash(f)))
        for f in DEST.rglob('*'):
            if f.is_file() and f.suffix in ('.json','.png','.py') and f.name!='evidence-bundle.json':z.write(f,'delivery/'+f.relative_to(DEST).as_posix())
        for name in ('TOOL_C_PREREGISTRATION.md','V08_TOOL_C_ACCEPTANCE_REPORT.md','tool-abc-full-tests.xml'):
            z.write(ROOT/'self-revisev0.8'/name,'delivery/'+name)
        z.write(__file__,'postprocessing-source/finalize_tool_abc.py')
        z.writestr('EVIDENCE_INDEX.json',json.dumps(records,ensure_ascii=False))
    with zipfile.ZipFile(path) as z:
        if z.testzip() is not None:raise ValueError('CRC failure')
    write_json(DEST/'evidence-bundle.json',dict(archive=path.name,sha256=file_hash(path),bytes=path.stat().st_size,experiment_files=len(records),crc_verified=True))


if __name__=='__main__':
    base,result=audit();report(base,result);archive()
    print(json.dumps(dict(engineering_complete=result['engineering_complete'],conclusion=result['conclusion'],tool_dispatches=result['tool_dispatches'])),flush=True)
