function benchmark_adaptive_time(out,previous,names,third)
%BENCHMARK_ADAPTIVE_TIME Compare two revisions and an extra preset.
%   Use an absolute path to a trusted checkout of 6160495 for AdaptiveGCV
%   (default), 8d16941 for F1GCV, or 961acd6 for SetGCV. The last
%   option compares F1GCV across revisions. The other two compare
%   JointGCV across revisions. Use one BLAS thread and rotate
%   execution order on trial 1, fold 1. Loading, path changes,
%   the warm-up and comparisons are excluded. Compare paired predictions.
if nargin<4, third='AdaptiveGCV'; end
third=validatestring(third,{'AdaptiveGCV','F1GCV','SetGCV'});
compareSet=strcmp(third,'SetGCV');
compareF1=strcmp(third,'F1GCV') || compareSet;
if nargin<3 || isempty(names)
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
    error('MLCT:Path','Supply a separate checkout for the baseline.');
end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,repeat,first,n_decisions,old_train,old_test,new_train,new_test,');
if compareSet
    fprintf(f,'set_train,set_test,max_score_change,changed_decisions,old_cpu,new_cpu,set_cpu\n');
elseif compareF1
    fprintf(f,'f1_train,f1_test,max_score_change,changed_decisions,old_cpu,new_cpu,f1_cpu\n');
else
    fprintf(f,'adaptive_train,adaptive_test,max_score_change,changed_decisions\n');
end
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
            clear br_unit_gram br_leverage br_f1_cuts br_tail_cuts br_cut_counts br_support_cuts
            if ~strcmp(which('br_joint_fit'),fullfile(lib,'br_joint_fit.m'))
                error('MLCT:Path','Run from the repository root.');
            end
            p=SetBalancedBRParameter([]);
            p.penaltyScales=[1 .25 .5 2 4 8]; p.shrink=.75;
            p.joint=br_joint_options();
            if j==3 || compareSet
                p.joint=br_joint_options(true);
                if compareF1
                    p.joint.adaptive=false;
                    p.joint.f1Blend=.25;
                    if compareSet && j==3
                        p.joint.weights=[2 1 2 4];
                        p.joint.balanceSupport=true;
                    end
                end
            end
            m=struct('param',{{p}});
            start=cputime;
            [model,fit(j)]=BalancedBR_train(A,B,m);
            [s{j},predict(j),h{j}]=BalancedBR_test(A,B,T,model,m); %#ok<AGROW>
            cpu(j)=cputime-start; %#ok<AGROW>
            clear model
            rmpath(lib);
        end
        if i==0, continue; end
        fprintf(f,'%s,%d,%d,%d',name,r,order(1),numel(h{1}));
        fprintf(f,',%.17g',[reshape([fit;predict],1,[]),max(abs(s{1}(:)-s{2}(:))),nnz(h{1}~=h{2})]);
        if compareF1
            assert(isequal(s{2},s{3}),'Preset changed continuous scores.');
            fprintf(f,',%.17g',cpu);
        end
        fprintf(f,'\n');
        clear s h
    end
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
