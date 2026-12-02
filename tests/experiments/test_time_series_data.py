import hashlib
import io
import json
import pytest
from researchclaw.experiments import time_series_data as module

def public_source(monkeypatch):
    # Synthetic unit-test source only, not a scientific dataset.
    content=('YEAR,SUNACTIVITY\n'+''.join(f'{year},{year-1700}.5\n' for year in range(1700,2009))).encode()
    monkeypatch.setattr(module,'SUNSPOTS_SHA256',hashlib.sha256(content).hexdigest())
    return content

def test_source_is_one_series_in_original_units(monkeypatch):
    content=public_source(monkeypatch);packet=module.parse_sunspots(content)
    assert packet['series_count']==1 and len(packet['values'])==309
    assert packet['values'][:2]==[.5,1.5] and packet['timestamps']==list(range(1700,2009))
    assert 'no scaling' in packet['value_units']
    with pytest.raises(ValueError,match='checksum'): module.parse_sunspots(content+b'changed')

def test_checked_download_cache_and_tamper_never_silently_redownload(tmp_path,monkeypatch):
    content=public_source(monkeypatch);requests=[]
    def download(url,timeout):
        requests.append(url);return io.BytesIO(content)
    monkeypatch.setattr(module.urllib.request,'urlopen',download)
    first=module.prepare_time_series_dataset(tmp_path)
    second=module.prepare_time_series_dataset(tmp_path)
    assert first['content_hash']==second['content_hash'] and first['network_downloads']==1
    assert second['cached_source'] and second['network_downloads']==0 and len(requests)==1
    assert json.loads(__import__('pathlib').Path(first['path']).read_text())['values'][0]==.5
    __import__('pathlib').Path(first['source_path']).write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='checksum'): module.prepare_time_series_dataset(tmp_path)
    assert len(requests)==1

def test_unknown_dataset_never_opens_arbitrary_url(tmp_path,monkeypatch):
    monkeypatch.setattr(module.urllib.request,'urlopen',lambda *a,**k:pytest.fail('must not download'))
    with pytest.raises(ValueError,match='Unsupported'): module.prepare_time_series_dataset(tmp_path,'https://example.com/private')

def test_tool_requires_explicit_host_confirmation(tmp_path,monkeypatch):
    from researchclaw.application.workflow import ResearchClawApp
    monkeypatch.setattr(module.urllib.request,'urlopen',lambda *a,**k:pytest.fail('unconfirmed tool must not download'))
    app=ResearchClawApp(tmp_path)
    result=app.call('prepare_time_series_dataset',dict(dataset='statsmodels_sunspots_annual'))
    assert result['status']=='denied'
