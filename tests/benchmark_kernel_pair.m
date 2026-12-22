function [stats,scores,decisions,fold]=benchmark_kernel_pair(name,previous,first)
%BENCHMARK_KERNEL_PAIR Compare two KernelBR checkouts on the same data.
%   Run from the current root after addpath('tests'). Pass the old root
%   as previous. first is 1 for old first and 2 for new first on fold 1.
%   Columns are first, old fit, old predict, new fit, new predict,
%   old cutoff, new cutoff, max absolute score difference and changed bits.
if nargin<3, first=1; end
validateattributes(first,{'numeric'},{'integer','scalar','>=',1,'<=',2});
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(fullfile(root,'function','util'));
[X,Y,ids]=read_Data(name,5); fold=ids(:,1);
locations={fullfile(previous,'function','MLCbase','BR'),fullfile(root,'function','MLCbase','BR')};
scores=nan(size(Y')); decisions=false(size(scores));
stats=zeros(max(fold),9);
for k=1:max(fold)
    te=fold==k; A=X(~te,:); B=Y(:,~te); T=X(te,:);
    for j=[first 3-first]
        lib=locations{j};
        addpath(lib);
        clear KernelBR_fit KernelBR_predict kernelbr_block
        if ~strcmp(which('KernelBR_fit'),fullfile(lib,'KernelBR_fit.m'))
            error('MLCT:Path','Use absolute checkout paths and run outside the solver directories.');
        end
        timer=tic; model=KernelBR_fit(A,B); fit(j)=toc(timer);
        threshold(j)=model.threshold;
        timer=tic; [h{j},s{j}]=KernelBR_predict(model,T,1024); predict(j)=toc(timer);
        rmpath(lib);
    end
    stats(k,:)=[first fit(1) predict(1) fit(2) predict(2) threshold ...
        max(abs(s{1}(:)-s{2}(:))) nnz(h{1}~=h{2})];
    scores(te,:)=s{2}'; decisions(te,:)=logical(h{2}');
    first=3-first;
end
end
function reset_session(saved,state)
path(saved); rng(state);
end
