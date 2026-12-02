"""Explicit fresh-seed adaptation of the frozen independent evaluator.

The original evaluator file is mounted read-only and its hash is recorded.
Only its Random constructor is replaced in that module's globals, reproducibly;
candidate and baseline code, query count and checks are identical.
"""
import contextlib
import importlib.util
import io
import json
import random
import sys
from types import SimpleNamespace

task,seed=sys.argv[1],int(sys.argv[2])
spec=importlib.util.spec_from_file_location('frozen_driver','/base_driver.py')
driver=importlib.util.module_from_spec(spec);spec.loader.exec_module(driver)
driver.random=SimpleNamespace(Random=lambda ignored_seed:random.Random(seed))
sys.argv=['/base_driver.py',task]
buffer=io.StringIO()
with contextlib.redirect_stdout(buffer):driver.main()
result=json.loads(buffer.getvalue())
result['data_source']=f'Fresh synthetic algorithmic confirmation; explicit seed={seed}; same frozen generators/checks, no source changes'
result['seed']=seed
result['confirmation_scope']='New samples within known algorithmic generators; not new real-world datasets or independent-process statistical replication'
print(json.dumps(result))
