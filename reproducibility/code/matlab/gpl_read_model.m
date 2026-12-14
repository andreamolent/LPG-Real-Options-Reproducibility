function M=gpl_read_model(file)
f=fopen(file,'rb','ieee-le'); assert(f>=0,'Cannot open model'); clean=onCleanup(@()fclose(f));
assert(strcmp(char(fread(f,8,'*char').'),'GPLC0001'),'Bad model magic');
h=rd(f,6,'int32'); M.N=h(1); M.life=h(2); M.nx=h(3); M.nv=h(4); M.interval=h(5); M.renew=logical(h(6)); N=M.N;
assert(N>0 && N<=2*M.life && M.nx>1 && M.nv>0 && M.interval>=1 && mod(M.life,M.interval)==0);
q=rd(f,8,'double'); M.h=q(1); M.dx=q(2); M.p0=q(3); M.g0=q(4); M.infl=q(5); M.ap=q(6); M.ag=q(7); M.tx=q(8);
M.km=rd(f,N,'double'); M.K=rd(f,N+1,'double'); M.KR=rd(f,N+1,'double'); M.m0=rd(f,N,'double'); M.m1=rd(f,N,'double'); M.x=rd(f,M.nx,'double');
M.V=cell(N+1,1); M.Z=M.V; M.nvDate=zeros(N+1,1); M.nz=M.nvDate;
for n=1:N+1
    vv=rd(f,2,'int32'); M.nvDate(n)=vv(1); M.nz(n)=vv(2);
    M.V{n}=rd(f,vv(1),'double'); M.Z{n}=rd(f,vv(2),'double');
end
assert(M.nvDate(1)==1 && M.nz(1)==1 && all(M.nvDate(2:end)==M.nv));
M.D=cell(N,1);
for n=1:N
    nnzD=rd(f,1,'int32'); ptr=rd(f,M.nz(n)+1,'int32'); col=rd(f,nnzD,'int32')+1; wt=rd(f,nnzD,'double');
    assert(ptr(1)==0 && ptr(end)==nnzD && all(diff(ptr)>=0) && all(col>=1 & col<=M.nz(n+1)) && all(isfinite(wt) & wt>=0));
    M.D{n}=struct('ptr',ptr,'col',col,'wt',wt);
end
M.E=cell(2,1);
for l=1:2
    E.m=1+(l-1)*(M.nv-1); nb=rd(f,1,'int32'); E.b=cell(nb,1);
    for j=1:nb
        h=rd(f,8,'int32'); B.lx=h(1); B.ly=h(2); B.hx=h(3); B.hy=h(4); B.px=h(5); B.py=h(6); B.na=h(7); ng=h(8);
        B.nyh=floor(B.py/2)+1; B.nf=B.px*B.nyh;
        B.active=rd(f,B.na,'int32')+1; B.g=cell(ng,1);
        for k=1:ng
            hh=rd(f,3,'int32'); nc=hh(1); nr=hh(2); nn=hh(3);
            G.ix=rd(f,nc,'int32')+1; G.rows=rd(f,nr,'int32')+1;
            ptr=rd(f,nr+1,'int32'); col=rd(f,nn,'int32')+1; w=rd(f,nn,'double');
            assert(ptr(1)==0 && ptr(end)==nn && all(diff(ptr)>=0));
            G.ix0=uint32(G.ix-1); G.rows0=uint32(G.rows-1); G.ptr0=uint32(ptr); G.col0=uint32(col-1); G.w=w;
            H=rd(f,2*B.nf,'double'); G.ker=complex(H(1:2:end),H(2:2:end));
            B.g{k}=G;
        end
        E.b{j}=B;
    end
    M.E{l}=E;
end
assert(isempty(fread(f,1,'uint8')),'Unexpected trailing bytes');
end
function x=rd(f,n,type)
assert(n>=0 && n==floor(n)); x=fread(f,n,[type '=>double']); assert(numel(x)==n,'Truncated input');
end
