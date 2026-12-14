"""Synthetic test: not an independent check of Eurostat observations."""
from fetch_hicp import normalise
import json
months=[f'{y}-{m:02d}' for y in range(1996,2027) for m in range(1,13) if (y,m)<=(2026,11)]
dims=['freq','unit','coicop18','geo','time']; cats=[['M'],['I25'],['TOTAL'],['IT'],months]
obj={'id':dims,'size':list(map(len,cats)),'dimension':{k:{'category':{'index':dict(zip(v,range(len(v))))}} for k,v in zip(dims,cats)},'value':{str(i):50+i/10 for i in range(len(months))},'status':{str(months.index('2026-10')):'p'}}
_,r=normalise(json.dumps(obj).encode());assert len(r)==358 and r[0][:2]==('1997-01-01','51.2') and r[-1][0]=='2026-10-01' and r[-1][2]=='p'
# Also test list-valued JSON-stat and reordered dimensions with singleton axes.
obj['value']=list(obj['value'].values());obj['id']=dims[::-1];obj['size']=obj['size'][::-1]
assert normalise(json.dumps(obj).encode())[1]==r
obj['value'][months.index('2026-10')]=None
try:normalise(json.dumps(obj).encode())
except ValueError:pass
else:raise AssertionError('missing data accepted')
print('PASS: 358-month coverage, sparse/list JSON-stat, reordered dimensions, flag retention and missing data rejection (synthetic only)')
