function run_gpl72(threads)
% Session 72: one explicitly selected fine diagnostic, T20 phase 0.
% Copy into the original GPL_PC_sessione70 folder; no new model or MEX.
if nargin<1, threads=4; end
validateattributes(threads,{'numeric'},{'scalar','integer','>=',1,'<=',256});
base=fileparts(mfilename('fullpath')); old=pwd; cd(base);
restore=onCleanup(@()cd(old)); %#ok<NASGU>
assert(strcmp(computer('arch'),'win64'),'Windows x64 MEX required.');
assert(exist('gpl_spectral_mex','file')==3,'Windows MEX not found.');
assert(strcmp(fileparts(which('gpl_solve_persistent')),base),'Wrong solver on MATLAB path.');
assert(strcmp(fileparts(which('gpl_spectral_mex')),base),'Wrong MEX on MATLAB path.');
assert(strcmpi(sha256(fullfile(base,'gpl_solve_persistent.m')),'f058b0877093d5b0912580b6fa79e874d9563ff71f3f6a30c3aba1e554f8992e'),'Unexpected gpl_solve_persistent.m bytes.');
assert(strcmpi(sha256(fullfile(base,'gpl_spectral_mex.mexw64')),'c61cc99ec5743a2a94d16a86a1c2763f19082b80fb244e4f448697a8479177bd'),'Unexpected gpl_spectral_mex.mexw64 bytes.');
assert(strcmpi(sha256(fullfile(base,'GplValuePersistent.m')),'e587accd1adae29d239b125d6354415e19ab17ffa3436a28e1f824431d3c81a2'),'Unexpected GplValuePersistent.m bytes.');
assert(strcmpi(sha256(fullfile(base,'gpl_read_model.m')),'035560cda919533fc2b808183b44bbda4b9756ef4feab5bdebf81425321d1b1a'),'Unexpected gpl_read_model.m bytes.');
assert(strcmpi(sha256(fullfile(base,'gpl_energy.m')),'ca196e0e68cba67ac017c56fb247bbbed5a1d77e9ea3401ac03da8e87fd4db35'),'Unexpected gpl_energy.m bytes.');
label='t20_p0_q6_n145_k48_l64';
model=fullfile(base,'models',[label '.bin']);
assert(isfile(model),'Missing original session 70 model.');
meta=jsondecode(fileread([model '.json']));
assert(meta.T==20 && meta.phase==0 && meta.nx==145 && meta.Kcir==48 && meta.L==64 && meta.steps==6 && meta.calendar==1 && abs(meta.dx-.05)<1e-12 && meta.v0==1 && meta.vmax==48 && meta.km==7500 && strcmp(meta.scenario,'central53'));
expected='cd313b90a9812bddd8ff24618a115030ebbdce8aa60bf2772116a8f74f6e0374';
assert(strcmpi(meta.sha256,expected)&&strcmpi(sha256(model),expected),'Unexpected model hash.');
results=fullfile(base,'results72'); scratch=fullfile(base,'scratch72');
if ~isfolder(results), mkdir(results); end
if ~isfolder(scratch), mkdir(scratch); end
ck=fullfile(base,'checkpoints72',label);
if ~isfile(fullfile(results,[label '.complete']))
    disk=javaObject('java.io.File',base); freeGiB=double(disk.getUsableSpace())/2^30;
    fprintf('Free disk space %.2f GiB\n',freeGiB);
    % Conservative starting-space check; not a certified storage bound.
    if ~isfolder(ck), assert(freeGiB>=80,'Need at least 80 GiB free before starting.');
    else, assert(freeGiB>=15,'Need at least 15 GiB free to resume; monitor free space.'); end
end
fprintf('Explicit fine diagnostic: T20 F0 nx145 nv49 L64 q6.\n');
runOne(base,results,scratch,label,threads,false);
pack(base,results);
fprintf('SESSION 72 FINE DIAGNOSTIC COMPLETE. Send the results archive.\n');
end

function pack(base,results)
files=dir(results); names={files(~[files.isdir]).name};
names=names(~contains(names,'.tmp'));
archive=fullfile(base,'GPL_risultati_PC_sessione72.zip');
tmp=fullfile(base,'GPL_risultati_PC_sessione72_tmp.zip');
if isfile(tmp), delete(tmp); end
zip(tmp,names,results); [ok,msg]=movefile(tmp,archive,'f'); assert(ok,msg);
fprintf('Results archive: %s\n',archive);
end

function runOne(base,results,scratch,label,threads,isReference)
model=fullfile(base,'models',[label '.bin']);
assert(isfile(model),'Missing model: %s',model);
meta=jsondecode(fileread([model '.json']));
assert(strcmpi(sha256(model),meta.sha256),'Model SHA256 mismatch: %s',label);
ck=fullfile(base,'checkpoints72',label);
matFile=fullfile(results,[label '.mat']); csvFile=fullfile(results,[label '.csv']);
ready=fullfile(results,[label '.complete']);
refFile=fullfile(base,'references',[label '.csv']);
if isfile(ready)
    assert(isfile(matFile)&&isfile(csvFile),'Incomplete output for %s',label);
    S=load(matFile,'R','modelSHA');
    assert(strcmpi(S.modelSHA,meta.sha256)&&~S.R.paused);
    checkSurface(S.R.root,readtable(csvFile),1e-8);
    if isReference, checkSurface(S.R.root,readtable(refFile),1e-7); end
    fprintf('SKIP completed and checked: %s\n',label); return
end
logFile=fullfile(results,['run_' label '.log']);
diary(logFile); logCleanup=onCleanup(@()diary('off')); %#ok<NASGU>
fprintf('\n=== %s | %s ===\n',label,datestr(now,31));
opt=struct('threads',threads,'tile',512,'storage','hybrid','ramGiB',8, ...
    'scratch',scratch,'checkpointDir',ck,'checkpointEvery',6, ...
    'verbose',true,'allowProduction',true);
if isfolder(ck)
    dirs=dir(fullfile(ck,'date_*')); dates=[]; paths={};
    for i=1:numel(dirs)
        tok=regexp(dirs(i).name,'^date_(\d+)$','tokens','once');
        if dirs(i).isdir && ~isempty(tok)
            path=fullfile(ck,dirs(i).name);
            assert(isfile(fullfile(path,'READY')),'Incomplete checkpoint: %s',path);
            dates(end+1)=str2double(tok{1}); %#ok<AGROW>
            paths{end+1}=path; %#ok<AGROW>
        end
    end
    if ~isempty(dates)
        [~,i]=min(dates); opt.resume=paths{i};
        fprintf('RESUME %s\n',opt.resume);
    end
end
try
    R=gpl_solve_persistent(model,opt);
    assert(~R.paused && all(isfinite(R.center)),'Incomplete/nonfinite result.');
    root=R.root; n=numel(root.x);
    assert(n==meta.nx && isequal(size(root.value),[n n]));
    [ii,jj]=ndgrid(0:n-1,0:n-1); ii=ii(:); jj=jj(:);
    ix=sub2ind([n n],jj+1,ii+1); x=root.x(ii+1); y=root.x(jj+1);
    immediate=root.immediate(ix); wait=root.wait(ix);
    value=root.value(ix); gap=root.gap(ix);
    T=table(ii,jj,x,y,immediate,wait,value,gap, ...
       'VariableNames',{'i','j','x','y','immediate','wait','value','gap'});
    checkSurface(root,T,1e-8);
    if isReference
        checkSurface(root,readtable(refFile),1e-7);
        fprintf('PASS T20 q6 MATLAB/C reference (all four surfaces).\n');
    end
    % Full-precision CSV with the exact C column layout.
    tmpCsv=[csvFile '.tmp']; fid=fopen(tmpCsv,'wt'); assert(fid>=0);
    closeCsv=onCleanup(@()fclose(fid));
    fprintf(fid,'i,j,x,y,immediate,wait,value,gap\n');
    count=fprintf(fid,'%d,%d,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n',table2array(T).');
    assert(count>0); clear closeCsv
    checkSurface(root,readtable(tmpCsv,'FileType','text'),1e-8);
    [ok,msg]=movefile(tmpCsv,csvFile,'f'); assert(ok,msg);
    modelSHA=meta.sha256; %#ok<NASGU>
    tmpMat=[matFile '.tmp.mat']; save(tmpMat,'R','meta','modelSHA','-v7');
    [ok,msg]=movefile(tmpMat,matFile,'f'); assert(ok,msg);
    tmpReady=[ready '.tmp']; fid=fopen(tmpReady,'wt'); assert(fid>=0);
    fprintf(fid,'GPL72 MATLAB complete\n'); fclose(fid);
    [ok,msg]=movefile(tmpReady,ready,'f'); assert(ok,msg);
    fprintf('PASS %s | value=%.10f gap=%.10f\n',label,R.center(3),R.center(4));
catch ME
    fprintf(2,'%s\n',getReport(ME,'extended','hyperlinks','off'));
    rethrow(ME);
end
end

function checkSurface(root,T,tol)
n=numel(root.x); assert(height(T)==n*n);
ix=sub2ind([n n],T.j+1,T.i+1); assert(numel(unique(ix))==n*n);
assert(all(isfinite(table2array(T)),'all'));
assert(max(abs(root.x(T.i+1)-T.x))<1e-12 && max(abs(root.x(T.j+1)-T.y))<1e-12);
assert(max(abs(T.value-max(T.immediate,T.wait)))<1e-8);
assert(max(abs(T.gap-(T.immediate-T.wait)))<1e-8);
err=zeros(1,4); fields={'immediate','wait','value','gap'};
for k=1:4
    a=root.(fields{k}); err(k)=max(abs(a(ix)-T.(fields{k})));
end
fprintf('SURFACE errors [immediate wait value gap] = %.6g %.6g %.6g %.6g\n',err);
assert(all(err<tol),'Surface comparison failed.');
assert(~any((root.gap(ix)>tol & T.gap<-tol)|(root.gap(ix)<-tol & T.gap>tol)),'Decision mismatch.');
end

function out=sha256(path)
md=javaMethod('getInstance','java.security.MessageDigest','SHA-256');
fid=fopen(path,'rb'); assert(fid>=0); c=onCleanup(@()fclose(fid)); %#ok<NASGU>
while true
    bytes=fread(fid,2^20,'*uint8'); if isempty(bytes), break; end
    md.update(typecast(bytes,'int8'));
end
out=lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
