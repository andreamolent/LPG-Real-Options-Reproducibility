function gpl_compile_mex
base=fileparts(mfilename('fullpath')); old=pwd; c=onCleanup(@()cd(old)); cd(base);
clear gpl_spectral_mex
assert(strcmp(computer('arch'),'glnxa64'),'Linux x86_64 expected');
mex('-v','-R2018a','CC=gcc','CFLAGS=$CFLAGS -O2 -fopenmp','LDFLAGS=$LDFLAGS -fopenmp','gpl_spectral_mex.c');
rehash
assert(exist('gpl_spectral_mex','file')==3,'MEX build failed');
end
