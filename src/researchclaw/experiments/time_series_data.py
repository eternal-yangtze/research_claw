"""Small public series catalog; no arbitrary URLs or download scripts.

Preserves original value units and one series. This prepares data, not an
experiment result or an assertion that a dataset is scientifically sufficient.
"""
import csv
import hashlib
import io
import math
from pathlib import Path
import urllib.request
from researchclaw.core.artifacts import write_json,canonical_hash,workspace_lock

SUNSPOTS_URL='https://raw.githubusercontent.com/statsmodels/statsmodels/main/statsmodels/datasets/sunspots/sunspots.csv'
SUNSPOTS_SHA256='f67889b1d9002cd5227f0e0ef54e35b419cdd85a31279adef6f73fb41e5c0a9b'
MAX_BYTES=1024*1024

def parse_sunspots(content):
    if hashlib.sha256(content).hexdigest()!=SUNSPOTS_SHA256:
        raise ValueError('Public source checksum differs; do not silently accept changed data')
    rows=list(csv.DictReader(io.StringIO(content.decode('utf8'))))
    times=[int(row['YEAR']) for row in rows];values=[float(row['SUNACTIVITY']) for row in rows]
    if len(rows)!=309 or times!=list(range(1700,2009)) or not all(math.isfinite(value) for value in values):
        raise ValueError('Expected one finite annual 1700-2008 series')
    return dict(schema='researchclaw-single-series-v1',name='statsmodels_sunspots_annual',series_count=1,
        timestamps=times,values=values,value_units='original SUNACTIVITY units; no scaling or normalization',
        missing_values=0,alignment='one series; no cross-series alignment',
        provenance=dict(url=SUNSPOTS_URL,sha256=SUNSPOTS_SHA256,
            citation='statsmodels sunspots annual activity 1700-2008',license='Distributed with statsmodels BSD-3-Clause; upstream attribution retained; declaration, not legal review',
            transformation='CSV YEAR to integer; SUNACTIVITY to finite float, chronological order preserved'),
        intended_use='small static pilot only; not a streaming or multi-dataset performance benchmark')

def prepare_time_series_dataset(root,dataset='statsmodels_sunspots_annual'):
    if dataset!='statsmodels_sunspots_annual':
        raise ValueError('Unsupported public dataset; request a catalog adapter or supply a local source explicitly')
    root=Path(root).resolve()/dataset
    with workspace_lock(root):
        source=root/'source.csv';cached=source.exists()
        if cached: content=source.read_bytes()
        else:
            # Fixed public catalog address, no user-supplied endpoint or script.
            with urllib.request.urlopen(SUNSPOTS_URL,timeout=60) as response:
                content=response.read(MAX_BYTES+1)
            if len(content)>MAX_BYTES: raise ValueError('Public series exceeds catalog size limit')
        packet=parse_sunspots(content)
        if not cached: source.write_bytes(content)
        path=root/'series.json';write_json(path,packet)
        manifest=dict(schema=packet['schema'],dataset=dataset,content_hash=canonical_hash(packet),
            source_sha256=SUNSPOTS_SHA256,series_count=1,points=len(packet['values']),
            value_units=packet['value_units'],provenance=packet['provenance'],path=str(path),
            source_path=str(source),status='prepared',scientific_result='not_run')
        write_json(root/'manifest.json',manifest)
        return dict(**manifest,cached_source=cached,network_downloads=0 if cached else 1)
