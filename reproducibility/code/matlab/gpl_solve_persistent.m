function R=gpl_solve_persistent(modelFile,opt)
% GPL Bellman solver for trusted exported GPLC0001 models, MATLAB+MEX.
% Dates n are zero-based; MATLAB arrays are indexed n+1. See LEGGIMI_SOLVER.
if nargin<2, opt=struct; end
base=fileparts(mfilename('fullpath'));
if nargin<1 || isempty(modelFile), modelFile=fullfile(base,'smoke10_p0.bin'); end
opt=defaults(opt,struct('threads',12,'tile',512,'storage','hybrid','ramGiB',14,'cache',4, ...
    'scratch',fullfile(tempdir,'GPL_scratch'),'checkpointDir','','checkpointEvery',0, ...
    'rolling',true,'snapshots',true,'dualQueries',[],'pauseAt',-1,'resume','','benchmarkDate',-1,'queryNet',[],'verbose',true,'allowProduction',false));
assert(exist('gpl_spectral_mex','file')==3,'Compile MEX first using gpl_compile_mex');
assert(any(strcmp(opt.storage,{'ram','disk','hybrid'})) && opt.ramGiB>=0 && isfinite(opt.ramGiB));
assert(opt.cache>=0 && opt.cache==floor(opt.cache) && opt.threads>=1 && opt.threads<=256 && opt.threads==floor(opt.threads));
assert(opt.tile>=1 && opt.tile<=1048576 && opt.tile==floor(opt.tile));
assert(opt.checkpointEvery>=0 && opt.checkpointEvery==floor(opt.checkpointEvery));
assert(opt.pauseAt==-1 || (opt.pauseAt>=1 && opt.pauseAt==floor(opt.pauseAt) && ~isempty(opt.checkpointDir)));
assert(opt.checkpointEvery==0 || ~isempty(opt.checkpointDir));
assert(opt.benchmarkDate==-1 || (opt.benchmarkDate>=0 && opt.benchmarkDate==floor(opt.benchmarkDate)));
assert(isempty(opt.queryNet) || (numel(opt.queryNet)==2 && all(isfinite(opt.queryNet)) && all(opt.queryNet>0)));
if isempty(opt.scratch), opt.scratch=tempdir; end
if ~isfolder(opt.scratch), [ok,msg]=mkdir(opt.scratch); assert(ok,msg); end
folder=tempname(opt.scratch); [ok,msg]=mkdir(folder); assert(ok,msg); cleaner=onCleanup(@()cleanDir(folder));
totalTimer=tic; M=gpl_read_model(modelFile); nx=M.nx; N=M.N; calls=0; cursor=N;
assert(opt.pauseAt<N && opt.benchmarkDate<N);
if nx>=100 && N>=60 && opt.benchmarkDate<0 && ~opt.allowProduction
    error('Fine production is disabled by default; run diagnostics and measure resource use first.');
end
ramLive=0; diskLive=0; ramPeak=0; diskPeak=0; totalPeak=0; readBytes=0; writeBytes=0; checkpointBytes=0; energyCalls=0;
snap=cell(N+1,1); snapFiles=cell(N+1,1); Q=opt.dualQueries;
assert(isempty(Q) || (isempty(opt.resume) && isempty(opt.checkpointDir) && opt.benchmarkDate<0),'Dual queries require an uninterrupted run'); skippedEnergy=0; rollingCalls=0; retainedPeak=0; snapshotHits=0; sourceDate=-1; source0=[]; source1=[]; renewal=[]; root=[]; dateLog=zeros(N,4); logN=0;
px=M.p0*exp(reshape(M.x,1,[])); gy=M.g0*exp(M.x(:)); rawBase=M.ap*px-M.ag*gy;
if ~isempty(opt.queryNet)
    queryXY=log(opt.queryNet(:)./[M.p0;M.g0]); assert(all(queryXY>=M.x(1)&queryXY<=M.x(end)),'Query outside grid');
end
if ~isempty(opt.checkpointDir)
    if ~isfolder(opt.checkpointDir), [ok,msg]=mkdir(opt.checkpointDir); assert(ok,msg); end
    store=fullfile(opt.checkpointDir,'snapshot_store'); if ~isfolder(store), [ok,msg]=mkdir(store); assert(ok,msg); end
    checkpointModel=fullfile(opt.checkpointDir,'model.bin');
    if isfile(checkpointModel), assert(sameFile(modelFile,checkpointModel),'Checkpoint model differs');
    else
        assert(isempty(opt.resume),'Missing checkpoint model'); [ok,msg]=copyfile(modelFile,checkpointModel); assert(ok,msg);
    end
end
if opt.benchmarkDate>=0
    bn=opt.benchmarkDate; bv=alloc(bn+1,false); bk=reshape(0:bv.nv-1,1,1,[]); bi=reshape(0:nx-1,1,[]); bj=reshape(0:nx-1,[],1);
    for bz=1:bv.nz, put(bv,bz,10+.02*bk+.03*(bz-1)+sin(.13*bi)+cos(.17*bj)); end
    bt=tic; bw=prop(bn,bv,true); sec=toc(bt); mn=inf; mx=-inf; sm=0; cnt=0;
    for bz=1:bw.nz, bu=get(bw,bz); mn=min(mn,min(bu(:))); mx=max(mx,max(bu(:))); sm=sm+sum(bu(:)); cnt=cnt+numel(bu); end
    R=stats(); R.date=bn; R.rateRows=bw.nz; R.rateCols=M.nz(bn+2); R.stepSeconds=sec; R.min=mn; R.max=mx; R.mean=sm/cnt; drop(bw);
    fprintf('STEP date=%d rows=%d cols=%d seconds=%.6f min=%.12g max=%.12g mean=%.12g\n',bn,R.rateRows,R.rateCols,sec,mn,mx,R.mean); return
end
if isempty(opt.resume)
    a=alloc(N,true); f=alloc(N,true); first=N-1;
else
    assert(isfile(fullfile(opt.resume,'READY')),'Incomplete checkpoint'); savedMeta=load(fullfile(opt.resume,'meta.mat'));
    assert(ismember(savedMeta.version,[1 2 3]) && savedMeta.n>0 && savedMeta.n<N && savedMeta.cursor>=savedMeta.n && savedMeta.cursor<=N,'Checkpoint metadata invalid');
    assert(sameFile(modelFile,fullfile(fileparts(opt.resume),'model.bin')),'Checkpoint model mismatch');
    assert(ismember(savedMeta.version,[1 2 3])); fz=isfield(savedMeta,'fZero') && savedMeta.fZero; az=isfield(savedMeta,'aZero') && savedMeta.aZero;
    f=alloc(savedMeta.n,fz); if ~fz, f.loadRaw(fullfile(opt.resume,'F.bin')); end
    a=alloc(savedMeta.cursor,az); if ~az, a.loadRaw(fullfile(opt.resume,'A.bin')); end
    cursor=savedMeta.cursor; first=savedMeta.n-1; calls=savedMeta.calls; energyCalls=savedMeta.energyCalls; renewal=savedMeta.renewal;
    if savedMeta.version==3
        assert(strcmp(char(opt.checkpointDir),fileparts(char(opt.resume))),'Use the same checkpoint directory when resuming v3');
        snapFiles=savedMeta.snapFiles; assert(iscell(snapFiles)&&numel(snapFiles)==N+1);
        for ii=1:N+1
            name=snapFiles{ii}; if isempty(name), continue; end
            assert(ischar(name)&&~isempty(regexp(name,'^snap_[A-Za-z0-9_-]+[.]bin$','once')),'Invalid snapshot name');
            n=ii-1; assert(M.renew && n>=M.life && n<N && mod(n,M.interval)==0 && n-M.life<savedMeta.n,'Invalid snapshot date');
            snap{ii}=alloc(n,false,~strcmp(opt.storage,'ram'));
            path=fullfile(fileparts(opt.resume),'snapshot_store',name);
            if snap{ii}.inRam, snap{ii}.loadRaw(path); else, snap{ii}.borrowRaw(path); end
        end
        if isfield(savedMeta,'snapshotHits'), snapshotHits=savedMeta.snapshotHits; end
    end
end
fprintf('START N=%d nx=%d nv=%d storage=%s threads=%d\n',N,nx,M.nv,opt.storage,opt.threads);
for outerN=first:-1:0
    outerTimer=tic; f=prop(outerN,f,false);
    if mod(outerN,M.interval)==0
        expiryDate=outerN+M.life;
        if expiryDate>=N
            advance(outerN); cohort=a;
            if opt.snapshots && M.renew && outerN>=M.life && outerN<N && outerN-M.life>=0
                snap{outerN+1}=renewAt(outerN,~strcmp(opt.storage,'ram'));
            end
        else
            if opt.snapshots && M.renew && ~isempty(snap{expiryDate+1})
                cohort=snap{expiryDate+1}; snap{expiryDate+1}=[]; snapFiles{expiryDate+1}=[]; snapshotHits=snapshotHits+1;
                % A is only needed for fallback after restart; discard if all pending expiry snapshots exist.
                pending=expiryDate-M.interval:-M.interval:M.life;
                if all(~cellfun(@isempty,snap(pending+1))) && ~a.zero
                    drop(a); a=alloc(N,true); cursor=N;
                end
            else
                if M.renew, advance(expiryDate); end
                cohort=renewAt(expiryDate,false);
            end
            for cohortDate=expiryDate-1:-1:outerN, cohort=step(cohortDate,cohort,expiryDate); end
        end
        combine(f,cohort,outerN);
        if expiryDate<N, drop(cohort); end
    end
    logN=logN+1; dateLog(logN,:)=[outerN calls toc(outerTimer) toc(totalTimer)];
    if opt.verbose, fprintf('date=%d calls=%d seconds=%.3f elapsed=%.3f\n',dateLog(logN,:)); end
    if outerN>0 && ((opt.checkpointEvery>0 && mod(outerN,opt.checkpointEvery)==0)|| outerN==opt.pauseAt)
        checkpoint(outerN);
    end
    if outerN==opt.pauseAt
        R=stats(); R.paused=true; R.date=outerN; R.checkpoint=fullfile(opt.checkpointDir,sprintf('date_%04d',outerN)); drop(a); drop(f); for zz=1:numel(snap), if ~isempty(snap{zz}), drop(snap{zz}); end, end; return
    end
end
R=stats(); R.root=root; R.renewal=renewal; R.paused=false;
mid=(nx+1)/2; assert(mid==floor(mid)); R.center=[root.immediate(mid,mid) root.wait(mid,mid) root.value(mid,mid) root.gap(mid,mid)];
if ~isempty(opt.queryNet)
    queryXY=log(opt.queryNet(:)./[M.p0;M.g0]); queryB=interp2(M.x,M.x,root.immediate,queryXY(1),queryXY(2),'linear'); queryW=interp2(M.x,M.x,root.wait,queryXY(1),queryXY(2),'linear'); R.query=[queryB queryW max(queryB,queryW) queryB-queryW];
end
fprintf('ROOT immediate=%.12g wait=%.12g value=%.12g gap=%.12g\n',R.center);
fprintf('DONE calls=%d energyCalls=%d seconds=%.3f peakRAM=%.3f GiB peakDisk=%.3f GiB\n',calls,energyCalls,R.seconds,ramPeak/2^30,diskPeak/2^30);
drop(a); drop(f); for zz=1:numel(snap), if ~isempty(snap{zz}), drop(snap{zz}); end, end; assert(ramLive==0 && diskLive==0,'Value accounting mismatch');
    function v=alloc(n,zero,forceDisk)
        if nargin<3, forceDisk=false; end
        bytes=8*nx^2*M.nvDate(n+1)*M.nz(n+1);
        if zero, bytes=0; end
        inRam=~forceDisk && (strcmp(opt.storage,'ram') || (strcmp(opt.storage,'hybrid') && ramLive+bytes<=opt.ramGiB*2^30));
        if ~forceDisk && strcmp(opt.storage,'ram') && ramLive+bytes>opt.ramGiB*2^30, error('RAM tensor budget exceeded; use hybrid'); end
        v=GplValuePersistent(M,n,inRam,folder,zero);
        if inRam, ramLive=ramLive+bytes; else, diskLive=diskLive+bytes; end
        ramPeak=max(ramPeak,ramLive); diskPeak=max(diskPeak,diskLive); totalPeak=max(totalPeak,ramLive+diskLive);
    end
    function drop(v)
        if ~v.zero, if v.inRam, ramLive=ramLive-v.bytes; else, diskLive=diskLive-v.bytes; end, end
        delete(v);
    end
    function u=get(v,z)
        u=v.read(z); if ~v.inRam && ~v.zero, readBytes=readBytes+8*v.count; end
    end
    function put(v,z,u)
        v.write(z,u); if ~v.inRam, writeBytes=writeBytes+8*v.count; end
    end
    function u=energy(n,b)
        u=gpl_energy(M.E{1+(n>0)},b,nx,opt.tile,opt.threads); energyCalls=energyCalls+1;
    end
    function buildSource(n)
        if n==sourceDate, return; end
        source0=M.km(n+1)*max(0,exp(M.infl*M.h*n)*rawBase+M.tx)-M.m0(n+1);
        b=M.km(n+1)*max(0,exp(M.infl*M.h*(n+1))*rawBase+M.tx)-M.m1(n+1);
        source1=energy(n,repmat(b,1,1,M.nv)); sourceDate=n;
    end
    function w=prop(n,v,operate,mode)
        if nargin<4, mode=N; end
        audit=~isempty(Q) && operate && opt.benchmarkDate<0 && mod(n,M.interval)==0;
        if audit, raw=zeros(Q.M,1); end
        assert(v.n==n+1); D=M.D{n+1}; nr=M.nz(n+1);
        % Zero continuation: no energy transform needed. Wait is zero until a decision.
        if v.zero && ~operate && mod(n,M.interval)~=0
            w=alloc(n,true); drop(v); skippedEnergy=skippedEnergy+nr; calls=calls+1; return
        end
        roll=opt.rolling && ~v.zero && v.inRam && M.nvDate(n+1)==v.nv && nr<=v.nz;
        if roll
            w=v; last=zeros(1,v.nz); keep=cell(1,v.nz);
            for i=1:nr, last(D.col(D.ptr(i)+1:D.ptr(i+1)))=i; end
            rollingCalls=rollingCalls+1;
        else
            w=alloc(n,false);
        end
        nc=opt.cache*(~v.inRam && ~v.zero); cache=cell(1,nc); tag=zeros(1,nc); age=zeros(1,nc); tick=0;
        if operate, buildSource(n); end
        for iz=1:nr
            rr=0;
            if ~v.zero, b=zeros(nx,nx,v.nv); end
            for l=D.ptr(iz)+1:D.ptr(iz+1)
                z=D.col(l); wt=D.wt(l); rr=rr+wt;
                if v.zero, continue; end
                if roll && z<iz
                    s=keep{z}; assert(~isempty(s),'Missing retained input slice');
                elseif nc>0
                    c=find(tag==z,1);
                    if isempty(c), [~,c]=min(age); cache{c}=get(v,z); tag(c)=z; end
                    tick=tick+1; age(c)=tick; s=cache{c};
                else
                    s=get(v,z);
                end
                b=b+wt*s;
                
            end
            if roll
                for z=D.col(D.ptr(iz)+1:D.ptr(iz+1)).'
                    if z<iz && last(z)==iz, keep{z}=[]; end
                end
            end
            if v.zero
                skippedEnergy=skippedEnergy+1; u=zeros(nx,nx,M.nvDate(n+1));
            else
                u=energy(n,b);
            end
            if operate
                u=u+.5*M.h*(source0+rr*source1);
                if audit, raw=raw+Q.rawSlice(n,iz,u); end
                if mod(n,M.interval)==0 && opt.benchmarkDate<0, u=max(0,u); end
            end
            assert(all(isfinite(u(:))),'Nonfinite propagation');
            if roll && last(iz)>iz
                keep{iz}=get(v,iz);
                retainedPeak=max(retainedPeak,sum(~cellfun(@isempty,keep)));
            end
            put(w,iz,u);
        end
        if roll
            oldBytes=w.bytes; w.resizeRam(M,n); ramLive=ramLive-oldBytes+w.bytes;
        else
            drop(v);
        end
        calls=calls+1;
        if audit, Q.active(n,mode,w,raw); end
    end
    function w=step(n,v,mode)
        if nargin<3, mode=N; end
        w=prop(n,v,true,mode);
    end
    function advance(target)
        if cursor<target, drop(a); a=alloc(N,true); cursor=N; end
        while cursor>target, cursor=cursor-1; a=step(cursor,a); end
    end
    function j=renewAt(n,forceDisk)
        j=alloc(n,~M.renew,forceDisk);
        if M.renew
            if n==M.life
                [~,iv]=min(abs(M.V{n+1}-M.V{1}(1))); [~,iz]=min(abs(M.Z{n+1}));
                p=get(a,iz); renewal=struct('gap',p(:,:,iv)-M.KR(n+1),'v',M.V{n+1}(iv),'z',M.Z{n+1}(iz),'date',n);
            end
            for z=1:j.nz, put(j,z,max(0,get(a,z)-M.KR(n+1))); end
        end
        if ~isempty(Q), Q.renew(n,j); end
    end
    function combine(w,b,n)
        assert(w.n==b.n && w.nz==b.nz && w.nv==b.nv);
        if ~isempty(Q), Q.installGap(n,w); end
        for z=1:w.nz
            p=get(w,z); q=get(b,z)-M.K(n+1);
            if n==0, root=struct('x',M.x,'immediate',q,'wait',p,'value',max(p,q),'gap',q-p); end
            put(w,z,max(p,q));
        end
        if ~isempty(Q), Q.value(n,1,w); end
    end
    function checkpoint(n)
        assert(f.n==n && a.n==cursor);
        dest=fullfile(opt.checkpointDir,sprintf('date_%04d',n)); assert(~isfolder(dest),'Checkpoint already exists; choose new directory or resume later date');
        tmp=tempname(opt.checkpointDir); [ok,msg]=mkdir(tmp); assert(ok,msg); tempclean=onCleanup(@()cleanDir(tmp));
        if ~f.zero, f.saveRaw(fullfile(tmp,'F.bin')); end; if ~a.zero, a.saveRaw(fullfile(tmp,'A.bin')); end
        % Each immutable snapshot is published once, before the READY marker.
        for ii=1:numel(snap)
            if isempty(snap{ii}), continue; end
            if isempty(snapFiles{ii})
                [~,id]=fileparts(tempname(store)); name=['snap_' id '.bin'];
                final=fullfile(store,name); part=[final '.part'];
                snap{ii}.saveRaw(part); [ok,msg]=movefile(part,final); assert(ok,msg);
                snapFiles{ii}=name; checkpointBytes=checkpointBytes+snap{ii}.bytes;
                if ~snap{ii}.inRam, snap{ii}.borrowRaw(final); end
            end
        end
        S=struct('version',3,'snapFiles',{snapFiles},'snapshotHits',snapshotHits,'fZero',f.zero,'aZero',a.zero,'n',n,'cursor',cursor,'calls',calls,'energyCalls',energyCalls,'renewal',renewal); save(fullfile(tmp,'meta.mat'),'-struct','S');
        fid=fopen(fullfile(tmp,'READY'),'wt'); assert(fid>=0); fprintf(fid,'GPL checkpoint v3\n'); fclose(fid);
        [ok,msg]=movefile(tmp,dest); assert(ok,msg); checkpointBytes=checkpointBytes+f.bytes*(~f.zero)+a.bytes*(~a.zero);
        fprintf('CHECKPOINT %s\n',dest);
    end
    function S=stats()
        S=struct('rollingCalls',rollingCalls,'skippedEnergy',skippedEnergy,'snapshotHits',snapshotHits,'retainedPeakSlices',retainedPeak,'retainedPeakBytes',retainedPeak*8*nx^2*M.nv,'calls',calls,'energyCalls',energyCalls,'seconds',toc(totalTimer),'peakRamBytes',ramPeak,'peakDiskBytes',diskPeak,'peakValueBytes',totalPeak,'readBytes',readBytes,'writeBytes',writeBytes,'checkpointBytes',checkpointBytes,'dateLog',dateLog(1:logN,:),'options',rmfield(opt,'dualQueries'));
    end
end
function o=defaults(o,d)
assert(isstruct(o)&&isscalar(o)); names=fieldnames(o); assert(all(ismember(names,fieldnames(d))),'Unknown option');
for k=1:numel(names), d.(names{k})=o.(names{k}); end; o=d;
end
function cleanDir(p)
if isfolder(p), [ok,msg]=rmdir(p,'s'); if ~ok, warning('GPL:cleanup','%s',msg); end, end
end
function yes=sameFile(a,b)
da=dir(a); db=dir(b); yes=false;
if ~isscalar(da)||~isscalar(db)||da.bytes~=db.bytes, return; end
fa=fopen(a,'rb'); assert(fa>=0); ca=onCleanup(@()fclose(fa)); fb=fopen(b,'rb'); assert(fb>=0); cb=onCleanup(@()fclose(fb));
while true
    x=fread(fa,2^20,'*uint8'); y=fread(fb,2^20,'*uint8'); if ~isequal(x,y), return; end
    if isempty(x), yes=true; return; end
end
end
