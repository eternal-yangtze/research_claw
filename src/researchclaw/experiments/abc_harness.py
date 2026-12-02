"""Finite ABC experiment controls. No group shares model conversation state.

The host alone reads measurements; models receive materialized allowlists.
Paid operations are receipt-first and unknown-effect attempts never replay.
"""
from __future__ import annotations
import ast
import copy
import json
import time
from pathlib import Path
from researchclaw.core.artifacts import canonical_hash, write_json


def visible_packet(group, common, history, feedback, reviews):
    if group not in ('A','B','C'): raise ValueError('Unknown arm')
    result = dict(common=copy.deepcopy(common), own_history=copy.deepcopy(history))
    if group in ('B','C'): result['experimental_feedback'] = copy.deepcopy(feedback)
    if group == 'C': result['independent_reviews'] = copy.deepcopy(reviews)
    return result


def paid_operation(folder, request, action):
    folder = Path(folder)
    receipt, marker = folder/'receipt.json', folder/'dispatch.json'
    if receipt.exists():
        saved = json.loads(receipt.read_text(encoding='utf8'))
        if saved['request_hash'] != canonical_hash(request): raise ValueError('Frozen request changed')
        return saved['result']
    if marker.exists(): raise RuntimeError('Unknown-effect dispatch fenced: '+str(folder))
    write_json(folder/'request.json', request)
    write_json(marker, dict(request_hash=canonical_hash(request), started=time.time(), status='unknown_until_receipt'))
    started=time.monotonic()
    result=action()
    write_json(receipt,dict(request_hash=canonical_hash(request),elapsed_seconds=time.monotonic()-started,result=result))
    return result


def validate_candidate(source):
    """Reject filesystem/runtime introspection before sandbox execution.

    Runtime also replaces builtins/imports. This is a restricted Python method
    family, not an arbitrary hostile-Python security claim.
    """
    tree=ast.parse(source)
    allowed={'math','sys','array','fractions','struct','bisect'}
    forbidden={'open','eval','exec','compile','globals','locals','vars','getattr','setattr','delattr','__import__','input','breakpoint','help','type','object','super'}
    for node in ast.walk(tree):
        if isinstance(node,(ast.Global,ast.Nonlocal,ast.ClassDef)):raise ValueError('Hidden mutable state/classes prohibited')
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            names=[a.name for a in node.names] if isinstance(node,ast.Import) else [node.module]
            if any(n not in allowed for n in names): raise ValueError('Candidate import outside allowlist')
        if isinstance(node,ast.Attribute) and node.attr.startswith('__'): raise ValueError('Introspection prohibited')
        if isinstance(node,ast.Attribute) and isinstance(node.ctx,(ast.Store,ast.Del)):raise ValueError('Mutation of modules/functions prohibited')
        if isinstance(node,ast.Name) and node.id=='__builtins__':raise ValueError('Builtin namespace access prohibited')
        if isinstance(node,ast.Name) and node.id in forbidden: raise ValueError('Unsafe builtin: '+node.id)
    return tree


def parse_object(text):
    text=text.strip()
    if text.startswith('```'):text=text.split('\n',1)[1].rsplit('```',1)[0]
    result=json.loads(text)
    if not isinstance(result,dict):raise ValueError('Expected JSON object')
    return result


def validate_plan(value):
    if not all(isinstance(value.get(k),str) and value[k].strip() for k in ('idea','mechanism','prediction','falsifier')):raise ValueError('Incomplete plan')
    axes=value.get('change_axes')
    if not isinstance(axes,list) or not 1<=len(axes)<=2 or not all(isinstance(x,str) for x in axes):raise ValueError('One or two local axes required')
    return value


def validate_review(value):
    for k in ('experiment_review','method_review','research_review','failure_cause','next_change'):
        if not isinstance(value.get(k),str):raise ValueError('Missing reviewer lens: '+k)
    if value.get('decision') not in ('iterate','rollback','stop'):raise ValueError('Invalid review decision')
    if not isinstance(value.get('claims_supported'),list):raise ValueError('Claims must be explicit')
    return value
