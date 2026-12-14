function [U,mixTime]=gpl_energy(E,A,nx,tile,threads)
U=zeros(nx,nx,E.m); mixTime=0;
for j=1:numel(E.b)
    B=E.b{j}; yi=min(nx,max(1,(1+B.ly):(nx+B.hy))); xi=min(nx,max(1,(1+B.lx):(nx+B.hx)));
    P=zeros(B.py,B.px); F=complex(zeros(B.nf,B.na));
    for i=1:B.na
        P(1:numel(yi),1:numel(xi))=A(yi,xi,B.active(i));
        H=fft2(P); F(:,i)=reshape(H(1:B.nyh,:),[],1);
    end
    % MATLAB may drop complex storage for an entirely real FFT.
    % Explicitly restore it before the interleaved-complex MEX call.
    if isreal(F), F=complex(F); end
    tMix=tic; O=gpl_spectral_mex(F,B.g,E.m,tile,threads); mixTime=mixTime+toc(tMix);
    clear F P
    H=complex(zeros(B.py,B.px));
    negx=mod(-(0:B.px-1),B.px)+1;
    negy=B.py-(B.nyh:B.py-1)+1;
    for i=1:E.m
        H(1:B.nyh,:)=reshape(O(:,i),B.nyh,B.px);
        H(B.nyh+1:end,:)=conj(H(negy,negx));
        P=real(ifft2(H)); U(:,:,i)=U(:,:,i)+P(1:nx,1:nx);
    end
    clear O H P
end
end
