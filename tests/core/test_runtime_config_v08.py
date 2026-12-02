from researchclaw.core import config


def test_shared_config_preserves_explicit_and_primary_values(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(config,'PROJECT_ROOT',tmp_path)
    (tmp_path/'.env').write_text('RC_TEST_PRIMARY=primary\nRC_TEST_EXPLICIT=file\n',encoding='utf8')
    folder=tmp_path/'config/runtime';folder.mkdir(parents=True)
    (folder/'.env.web').write_text('RC_TEST_PRIMARY=old\nRC_TEST_EXPLICIT=old\nRC_TEST_WEB=web\n',encoding='utf8')
    for key in ['RC_TEST_PRIMARY','RC_TEST_WEB']:monkeypatch.delenv(key,raising=False)
    monkeypatch.setenv('RC_TEST_EXPLICIT','process')
    config.load_project_env()
    import os
    assert os.environ['RC_TEST_PRIMARY']=='primary'
    assert os.environ['RC_TEST_EXPLICIT']=='process'
    assert os.environ['RC_TEST_WEB']=='web'


def test_runtime_config_works_with_process_only_provider(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);monkeypatch.setattr(config,'PROJECT_ROOT',tmp_path)
    folder=tmp_path/'config/runtime';folder.mkdir(parents=True)
    (folder/'.env.web').write_text('RC_TEST_RUNTIME_ONLY=ok\n',encoding='utf8')
    monkeypatch.delenv('RC_TEST_RUNTIME_ONLY',raising=False)
    assert config.load_project_env() is None
    import os
    assert os.environ['RC_TEST_RUNTIME_ONLY']=='ok'
