#!/usr/bin/env python3
"""Download the official Eurostat HICP series or normalise a saved response.
Never overwrites an input or changes the historical calibration. Standard library only.
"""
import argparse, csv, hashlib, json, math, urllib.request
from pathlib import Path
from datetime import datetime, timezone
from decimal import Decimal
from urllib.parse import urlencode

BASE='https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/prc_hicp_minr'
FILTERS=dict(lang='EN',freq='M',unit='I25',coicop18='TOTAL',geo='IT')
URL=BASE+'?'+urlencode(FILTERS)

def indices(cat):
    idx=cat['index']
    return {k:i for i,k in enumerate(idx)} if isinstance(idx,list) else idx

def normalise(raw):
    obj=json.loads(raw,parse_float=Decimal)
    dims=obj['id']; sizes=obj['size']; d=obj['dimension']
    if set(dims)!={'freq','unit','coicop18','geo','time'} or len(dims)!=5:
        raise ValueError(f'Unexpected dimensions {dims}')
    for key in ('freq','unit','coicop18','geo'):
        if indices(d[key]['category'])!={FILTERS[key]:0} or sizes[dims.index(key)]!=1:
            raise ValueError(f'Unexpected selection {key}')
    time=indices(d['time']['category']); n=sizes[dims.index('time')]
    if sorted(time.values())!=list(range(n)) or len(time)!=n: raise ValueError('Invalid time indices')
    vals=obj['value']; flags=obj.get('status',{})
    def get(x,i):return x[i] if isinstance(x,list) and i<len(x) else x.get(str(i)) if isinstance(x,dict) else None
    rows=[]
    for t,i in sorted(time.items()):
        if t<'1997-01' or t>'2026-10':continue
        value=get(vals,i)
        if value is None or not Decimal(str(value)).is_finite() or Decimal(str(value))<=0:raise ValueError(f'Missing/invalid observation {t}')
        rows.append((t+'-01',str(value),get(flags,i) or ''))
    expected=[f'{y}-{m:02d}-01' for y in range(1997,2027) for m in range(1,13) if (y,m)<=(2026,10)]
    if [r[0] for r in rows]!=expected:raise ValueError('Historical monthly coverage incomplete')
    return obj,rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);p.add_argument('--saved-json',type=Path);a=p.parse_args()
    if a.output.exists():raise FileExistsError('Use a new output directory to preserve the vintage')
    raw=a.saved_json.read_bytes() if a.saved_json else urllib.request.urlopen(URL,timeout=60).read()
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'eurostat_raw.json').write_bytes(raw)
    obj,rows=normalise(raw)
    with (a.output/'hicp_normalized.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['date','hicp_index','status']);w.writerows(rows)
    meta=dict(source_url=URL,mode='saved JSON; origin must be independently verified' if a.saved_json else 'official API download',processed_utc=datetime.now(timezone.utc).isoformat(),dataset_updated=obj.get('updated'),raw_sha256=hashlib.sha256(raw).hexdigest(),normalized_sha256=hashlib.sha256((a.output/'hicp_normalized.csv').read_bytes()).hexdigest(),rows=len(rows),flags=sum(bool(r[2]) for r in rows))
    (a.output/'provenance.json').write_text(json.dumps(meta,indent=2)+'\n');print(json.dumps(meta,indent=2))
if __name__=='__main__':main()
