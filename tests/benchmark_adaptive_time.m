function benchmark_adaptive_time(out,previous,names)
%BENCHMARK_ADAPTIVE_TIME Time old and optimized JointGCV and AdaptiveGCV.
%   Supply an absolute path to a trusted checkout of 6160495. Use one BLAS
%   thread. Rotate execution order on trial 1, fold 1. Loading, path changes,
%   the warm-up and comparisons are excluded. Compare paired predictions.
if nargin<3
    names={'flags','emotions','image','CAL500','scene','yeast',...
           'medical','enron','rcv1s1','corel5k','tmc2007'};
end
if ischar(names) || isstring(names), names=cellstr(names); end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(fullfile(root,'function','util'));
dirs={fullfile(previous,'function','MLCbase','BR'),fullfile(root,'function','MLCbase','BR')};
if strcmp(dirs{1},dirs{2}) || ~isfile(fullfile(dirs{1},'br_joint_fit.m'))
    error('MLCT:Path','Supply a separate checkout of 6160495.');
end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,['dataset,repeat,first,n_decisions,old_train,old_test,new_train,new_test,' ...
    'adaptive_train,adaptive_test,max_score_change,changed_decisions\n']);
for i=0:numel(names)
    if i==0, name='flags'; else, name=names{i}; end
    [X,Y,ids]=read_Data(name,5);
    te=ids(:,1)==1; A=X(~te,:); B=double(Y(:,~te)'>0); T=X(te,:);
    clear X Y
    for r=1:(1+2*(i>0))
        order=circshift(1:3,[0 mod(r+i,3)]);
        for j=order
            lib=dirs{1+(j>1)};
            addpath(lib,'-begin');
            clear BalancedBR_train BalancedBR_test KernelBR_fit KernelBR_predict
            clear br_joint_fit br_joint_options br_joint_sample br_set_decode br_fit_cuts br_gcv
            if ~strcmp(which('br_joint_fit'),fullfile(lib,'br_joint_fit.m'))
                error('MLCT:Path','Run from the repository root.');
            end
            p=SetBalancedBRParameter([]);
            p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
            if j==3, p.joint=br_joint_options(true); else, p.joint=br_joint_options(); end
            m=struct('param',{{p}});
            [model,fit(j)]=BalancedBR_train(A,B,m);
            [s{j},predict(j),h{j}]=BalancedBR_test(A,B,T,model,m); %#ok<AGROW>
            clear model
            rmpath(lib);
        end
        if i==0, continue; end
        fprintf(f,'%s,%d,%d,%d',name,r,order(1),numel(h{1}));
        fprintf(f,',%.17g',[reshape([fit;predict],1,[]),max(abs(s{1}(:)-s{2}(:))),nnz(h{1}~=h{2})]);
        fprintf(f,'\n');
        clear s h
    end
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
