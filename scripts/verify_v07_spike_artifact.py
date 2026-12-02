"""Host-owned acceptance for the S0 synthetic RLE fixture (not a scientific study)."""
import ast
import hashlib
import json
from pathlib import Path
import random
import runpy

ROOT = Path(__file__).resolve().parents[1]
artifact = ROOT / '.cpu-runtime/opencode-v07/job/compression.py'
source = artifact.read_text(encoding='utf-8')
tree = ast.parse(source)
# This tiny fixture needs no imports or access to host facilities.
for node in ast.walk(tree):
    if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
        raise ValueError('fixture contains unsupported host access')
    if isinstance(node, ast.Name) and node.id in {'open', 'eval', 'exec', 'compile', '__import__', 'globals', 'getattr'}:
        raise ValueError('fixture contains unsupported host access')
namespace = runpy.run_path(str(artifact))
encode, decode = namespace['encode'], namespace['decode']
assert encode([]) == [] and decode([]) == []
assert encode([1, 1, -2, -2, -2, 1]) == [[1, 2], [-2, 3], [1, 1]]
rng = random.Random(7)
for length in range(101):
    values = [rng.randrange(-3, 4) for _ in range(length)]
    original = list(values)
    assert decode(encode(values)) == original
    assert values == original
for invalid in (0, -1, True, False, 1.5, '2', None):
    try:
        decode([[5, invalid]])
    except (ValueError, TypeError):
        continue
    raise AssertionError(f'invalid count accepted: {invalid!r}')
print(json.dumps({'acceptance': 'passed', 'random_roundtrips': 101, 'invalid_counts': 7,
                  'sha256': hashlib.sha256(source.encode()).hexdigest(),
                  'scientific_result': False}))
