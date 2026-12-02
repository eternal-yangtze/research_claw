"""Runs only inside the no-network Docker boundary. Its output is untrusted."""
import importlib.util
import json
import sys


def main():
    request = json.load(sys.stdin)
    spec = importlib.util.spec_from_file_location('candidate', '/work/compression.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if request['mode'] == 'engineering':
        results = []
        for values in [[], [0], [1, 1, -3, -3, -3, 7], [True]]:
            try:
                encoded = module.encode(values)
                results.append(dict(encoded=encoded, decoded=module.decode(encoded)))
            except Exception as exc:
                results.append(dict(error=type(exc).__name__))
        invalid = []
        for value in [[[1, 0]], [[1, -1]], [[1, True]], [[1, 1.5]], [[True, 1]], [[1]], 'invalid']:
            try:
                module.decode(value)
                invalid.append(False)
            except (ValueError, TypeError):
                invalid.append(True)
        print(json.dumps(dict(cases=results, invalid=invalid), separators=(',', ':')))
    else:
        results = []
        for values in request['samples']:
            encoded = module.encode(values)
            results.append(dict(encoded=encoded, decoded=module.decode(encoded)))
        print(json.dumps(dict(samples=results), separators=(',', ':')))


if __name__ == '__main__':
    main()
