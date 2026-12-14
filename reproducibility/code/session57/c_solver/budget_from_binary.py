"""Read existing header/layer sizes only, without regenerating the operator."""
from pathlib import Path
import struct,json,sys
from export_model import c_budget
for path in map(Path,sys.argv[1:]):
    with path.open('rb') as f:
        assert f.read(8)==b'GPLC0001';N,life,nx,nv,interval,renew=struct.unpack('<6i',f.read(24));f.seek(8*(8+3*N+2*(N+1)+nx),1)
        sizes=[];width=[]
        for n in range(N+1):
            v,z=struct.unpack('<2i',f.read(8));assert v==(nv if n else 1) and z>0;f.seek(8*(v+z),1);sizes.append(8*v*z*nx*nx);width.append(z)
    peak,calls=c_budget(N,life,interval,renew,sizes);meta=path.with_suffix(path.suffix+'.json');a=json.loads(meta.read_text());a.update(estimated_peak_value_bytes=peak,propagations=calls,largest_rate_width=max(width),max_value_bytes=max(sizes));meta.write_text(json.dumps(a,indent=2)+'\n');print(path.name,peak/2**30,calls)
