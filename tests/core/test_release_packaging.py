import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location('packaging_v07', Path(__file__).resolve().parents[2] / 'scripts/package_production_release.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_release_selector_excludes_hidden_docker_state_and_populated_env():
    selected = {path.relative_to(module.ROOT).as_posix() for path in module.selected()}
    assert 'deploy/.env.production.example' in selected
    assert 'deploy/.env.public.example' in selected
    assert 'runtime-assets/tokenizers/9b5ad71b2ce5302211f9c61530b329a4922fc6a4' in selected
    assert not any('/.docker-' in path or '.token_seed' in path or path.startswith('self-revise') for path in selected)
    assert not any('/.env' in path and not path.endswith('.example') for path in selected)
    assert 'RUNNING.md' in selected and 'docs/V08_SYSTEM.md' in selected
    assert 'config/gpu/known_hosts' not in selected
    assert not any(path.startswith('docs/private/') for path in selected)
