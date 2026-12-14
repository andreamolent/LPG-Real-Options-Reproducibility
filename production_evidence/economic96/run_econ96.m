function run_econ96
base=getenv('GPL96_SOURCE'); d=getenv('GPL96_CASE'); addpath(fullfile(base,'matlab'));
assert(strcmp(which('gpl_solve_persistent'),fullfile(base,'matlab','gpl_solve_persistent.m')));
assert(strcmp(fileparts(which('gpl_spectral_mex')),fullfile(base,'matlab')));
assert(exist('gpl_spectral_mex','file')==3);
threads=str2double(getenv('SLURM_CPUS_PER_TASK')); assert(threads==16); maxNumCompThreads(threads);
opt=struct('threads',threads,'tile',512,'storage','hybrid','ramGiB',16, 'scratch',fullfile(d,'scratch'),'verbose',true,'allowProduction',true);
R=gpl_solve_persistent(fullfile(d,'model.bin'),opt); assert(~R.paused && all(isfinite(R.center)));
save(fullfile(d,'result.mat'),'R','-v7');
fprintf('PASS_SOLVER96\n');
end
