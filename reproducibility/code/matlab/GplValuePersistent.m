classdef GplValuePersistent < handle
    % Rate-first value store, same binary ordering as GPLC0001 (Y,X,V,Z).
    % Private scratch only; checkpoint files are separate and immutable.
    properties (SetAccess=private)
        n
        nx
        nv
        nz
        count
        bytes
        inRam
        path
        data
        zero
        borrowed=false
    end
    methods
        function obj=GplValuePersistent(M,n,inRam,folder,zero)
            obj.n=n; obj.nx=M.nx; obj.nv=M.nvDate(n+1); obj.nz=M.nz(n+1);
            obj.count=obj.nx^2*obj.nv; obj.bytes=8*obj.count*obj.nz;
            obj.inRam=inRam; obj.zero=zero; obj.path=''; obj.data=[];
            if inRam
                if ~zero, obj.data=cell(1,obj.nz); end
            elseif ~zero
                obj.path=[tempname(folder) '.bin'];
                f=fopen(obj.path,'wb','ieee-le'); assert(f>=0,'Cannot allocate scratch file'); fclose(f);
            end
        end
        function a=read(obj,z)
            assert(z>=1 && z<=obj.nz && z==floor(z));
            if obj.zero
                a=zeros(obj.nx,obj.nx,obj.nv); return
            end
            if obj.inRam
                a=obj.data{z}; assert(~isempty(a),'Unwritten RAM slice');
            else
                f=fopen(obj.path,'rb','ieee-le'); assert(f>=0,'Cannot open scratch input'); c=onCleanup(@()fclose(f));
                assert(fseek(f,8*obj.count*(z-1),'bof')==0,'Scratch seek failed');
                a=fread(f,obj.count,'double=>double'); assert(numel(a)==obj.count,'Short scratch read');
            end
            a=reshape(a,obj.nx,obj.nx,obj.nv);
        end
        function write(obj,z,a)
            assert(~obj.borrowed && ~obj.zero && z>=1 && z<=obj.nz && numel(a)==obj.count);
            if obj.inRam
                obj.data{z}=a(:);
            else
                f=fopen(obj.path,'r+','ieee-le'); assert(f>=0,'Cannot open scratch output'); c=onCleanup(@()fclose(f));
                assert(fseek(f,8*obj.count*(z-1),'bof')==0,'Scratch seek failed');
                assert(fwrite(f,a,'double')==obj.count,'Short scratch write (disk full?)');
            end
        end
        function resizeRam(obj,M,n)
            assert(obj.inRam && ~obj.zero && M.nvDate(n+1)==obj.nv && M.nz(n+1)<=obj.nz);
            obj.n=n; obj.nz=M.nz(n+1); obj.data(obj.nz+1:end)=[]; obj.bytes=8*obj.count*obj.nz;
        end
        function saveRaw(obj,path)
            if ~obj.inRam && ~obj.zero
                [ok,msg]=copyfile(obj.path,path); assert(ok,msg);
            else
                f=fopen(path,'wb','ieee-le'); assert(f>=0); c=onCleanup(@()fclose(f));
                for z=1:obj.nz, a=obj.read(z); assert(fwrite(f,a,'double')==obj.count,'Checkpoint short write'); end
                clear c
            end
            d=dir(path); assert(isscalar(d)&&d.bytes==obj.bytes,'Checkpoint size mismatch');
        end
        function loadRaw(obj,path)
            assert(~obj.zero); d=dir(path); assert(isscalar(d)&&d.bytes==obj.bytes,'Checkpoint size mismatch');
            if obj.inRam
                f=fopen(path,'rb','ieee-le'); assert(f>=0); c=onCleanup(@()fclose(f));
                for z=1:obj.nz, a=fread(f,obj.count,'double=>double'); assert(numel(a)==obj.count); obj.write(z,a); end
            else
                [ok,msg]=copyfile(path,obj.path,'f'); assert(ok,msg);
            end
        end
        function borrowRaw(obj,path)
            assert(~obj.inRam && ~obj.zero && ~obj.borrowed);
            d=dir(path); assert(isscalar(d)&&d.bytes==obj.bytes,'Snapshot size mismatch');
            if isfile(obj.path), delete(obj.path); end
            obj.path=path; obj.borrowed=true;
        end
        function delete(obj)
            if ~obj.borrowed && ~isempty(obj.path) && isfile(obj.path), delete(obj.path); end
            obj.data=[];
        end
    end
end
