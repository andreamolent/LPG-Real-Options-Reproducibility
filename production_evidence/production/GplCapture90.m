classdef GplCapture90 < handle
    % Non-invasive observer of the existing dualQueries callbacks.
    % All files are little-endian doubles, disk order Y,X,V,Z.
    properties (Constant)
        M=1
    end
    properties (Access=private)
        model
        folder
        fid=-1
        current=-1
        nextZ=1
        part=''
        seenC
        seenW
        seenF
        seenR
    end
    methods
        function obj=GplCapture90(model,folder)
            obj.model=model; obj.folder=folder;
            assert(~isfolder(folder),'Capture folder already exists'); mkdir(folder);
            N=model.N; obj.seenC=false(N+1,N+1); obj.seenW=false(N+1,1);
            obj.seenF=obj.seenW; obj.seenR=obj.seenW;
        end
        function y=rawSlice(obj,n,z,u)
            % Called before the original solver applies max(0,u).
            assert(mod(n,obj.model.interval)==0);
            if obj.fid<0
                assert(z==1 && obj.current==-1);
                obj.current=n; obj.nextZ=1;
                obj.part=fullfile(obj.folder,'current.part');
                assert(~isfile(obj.part)); obj.fid=fopen(obj.part,'wb','ieee-le');
                assert(obj.fid>=0,'Cannot open signed capture file');
            end
            assert(n==obj.current && z==obj.nextZ);
            assert(all(isfinite(u(:))));
            assert(fwrite(obj.fid,u,'double')==numel(u),'Short capture write (quota?)');
            obj.nextZ=z+1; y=0; % audit accumulator intentionally unused
        end
        function active(obj,n,expiry,v,raw)
            m=obj.model; q=m.interval;
            assert(n==obj.current && obj.fid>=0 && obj.nextZ==v.nz+1 && raw==0);
            assert(mod(expiry,q)==0 && n<expiry && expiry<=m.N);
            assert(~obj.seenC(n+1,expiry+1),'Duplicate cohort capture');
            assert(fclose(obj.fid)==0); obj.fid=-1;
            d=dir(obj.part); assert(d.bytes==v.bytes);
            % Read selected slices back and verify the actual clipping performed by the solver.
            for z=unique([1,ceil(v.nz/2),v.nz])
                u=obj.readSlice(obj.part,v,z);
                assert(isequal(max(0,u),v.read(z)),'Signed/active capture mismatch');
            end
            dest=obj.cname(n,expiry); assert(~isfile(dest));
            [ok,msg]=movefile(obj.part,dest); assert(ok,msg);
            obj.current=-1; obj.nextZ=1; obj.part=''; obj.seenC(n+1,expiry+1)=true;
        end
        function renew(obj,n,v)
            m=obj.model; assert(m.renew && obj.seenC(n+1,m.N+1));
            for z=unique([1,ceil(v.nz/2),v.nz])
                u=obj.readSlice(obj.cname(n,m.N),v,z);
                assert(isequal(max(0,max(0,u)-m.KR(n+1)),v.read(z)),'Renewal identity mismatch');
            end
            obj.seenR(n+1)=true;
        end
        function installGap(obj,n,w)
            m=obj.model; e=min(n+m.life,m.N);
            assert(obj.seenC(n+1,e+1) && ~obj.seenW(n+1));
            dst=obj.wname(n); assert(~isfile(dst));
            w.saveRaw([dst '.part']); [ok,msg]=movefile([dst '.part'],dst); assert(ok,msg);
            obj.seenW(n+1)=true;
        end
        function value(obj,n,mode,v)
            assert(mode==1 && obj.seenW(n+1) && ~obj.seenF(n+1));
            m=obj.model; e=min(n+m.life,m.N);
            for z=unique([1,ceil(v.nz/2),v.nz])
                w=obj.readSlice(obj.wname(n),v,z);
                c=obj.readSlice(obj.cname(n,e),v,z);
                assert(isequal(max(w,max(0,c)-m.K(n+1)),v.read(z)),'Free-state identity mismatch');
            end
            obj.seenF(n+1)=true;
        end
        function finish(obj)
            m=obj.model; q=m.interval; N=m.N; expected=false(N+1,N+1);
            for n=0:q:N-q
                if n>=N-m.life, expected(n+1,N+1)=true; end
                for e=max(m.life,n+q):q:min(n+m.life,N-q)
                    expected(n+1,e+1)=true;
                end
            end
            dates=false(N+1,1); dates(1:q:N)=true;
            renewdates=false(N+1,1); renewdates(m.life+1:q:N)=true;
            assert(obj.fid<0 && obj.current==-1 && isequal(obj.seenC,expected));
            assert(isequal(obj.seenW,dates) && isequal(obj.seenF,dates));
            assert(isequal(obj.seenR,renewdates));
            fprintf('CAPTURE_CHECK signed=%d wait=%d renewal=%d\n',nnz(obj.seenC),nnz(obj.seenW),nnz(obj.seenR));
        end
        function delete(obj)
            if obj.fid>=0, fclose(obj.fid); obj.fid=-1; end
        end
    end
    methods (Access=private)
        function p=cname(obj,n,e)
            p=fullfile(obj.folder,sprintf('C_%03d_%03d.bin',n,e));
        end
        function p=wname(obj,n)
            p=fullfile(obj.folder,sprintf('W_%03d.bin',n));
        end
        function u=readSlice(~,p,v,z)
            f=fopen(p,'rb','ieee-le'); assert(f>=0); clean=onCleanup(@()fclose(f));
            assert(fseek(f,8*v.count*(z-1),'bof')==0);
            u=fread(f,v.count,'double=>double'); assert(numel(u)==v.count);
            u=reshape(u,v.nx,v.nx,v.nv);
        end
    end
end
