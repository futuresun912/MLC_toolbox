function benchmark_br_pair(out,previous,names,evalOut)
%BENCHMARK_BR_PAIR Compare fixed BalancedBR on trial 1, fold 1.
%   Pass the absolute path to a trusted checkout of 5b93350 and a cell
%   array of dataset names. Alternate which implementation runs first.
%   With a fourth filename, also time both evaluators on the old scores
%   and decisions. Times exclude loading, switching paths and warm-up.
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; state=rng;
restore=onCleanup(@()reset_session(saved,state)); %#ok<NASGU>
addpath(fullfile(root,'function','util'));
dirs={fullfile(previous,'function','MLCbase','BR'),fullfile(root,'function','MLCbase','BR')};
if ischar(names) || isstring(names), names=cellstr(names); end
if nargin>=4
    if isfile(evalOut) || strcmp(out,evalOut) || isfile(out)
        error('MLCT:Exists','Choose two distinct fresh output files.');
    end
    e=fopen(evalOut,'w'); assert(e>=0);
    evalOutput=onCleanup(@()fclose(e)); %#ok<NASGU>
    fprintf(e,'dataset,rows,labels,repeat,first,old_wall,new_wall,old_cpu,new_cpu,fields_identical\n');
    evaluators={fullfile(previous,'eval'),fullfile(root,'eval')};
end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
fprintf(f,'dataset,rows,labels,first,old_train,old_test,new_train,new_test,max_abs_score_delta,changed_decisions\n');
for i=1:numel(names)
    name=names{i};
    [X,Y,ids]=read_Data(name,5);
    te=ids(:,1)==1; A=X(~te,:); B=Y(:,~te)'; T=X(te,:); Z=Y(:,te)'; clear X Y
    first=1+mod(i-1,2);
    for j=[first 3-first]
        addpath(dirs{j});
        clear BalancedBR_train BalancedBR_test SetBalancedBRParameter KernelBR_fit KernelBR_predict
        if ~strcmp(which('BalancedBR_train'),fullfile(dirs{j},'BalancedBR_train.m')) || ...
                ~strcmp(which('KernelBR_fit'),fullfile(dirs{j},'KernelBR_fit.m'))
            error('MLCT:Path','Run outside solver directories and use an absolute previous path.');
        end
        m.param={SetBalancedBRParameter([])};
        [model,fit(j)]=BalancedBR_train(A,B,m);
        [s{j},predict(j),h{j}]=BalancedBR_test(A,B,T,model,m);
        rmpath(dirs{j});
    end
    fprintf(f,'%s,%d,%d,%d',name,size(s{1},1),size(s{1},2),first);
    fprintf(f,',%.17g',[fit(1) predict(1) fit(2) predict(2) max(abs(s{1}(:)-s{2}(:))) nnz(h{1}~=h{2})]);
    fprintf(f,'\n');
    if nargin>=4
        compare_eval(e,name,evaluators,Z,s{1},h{1},first);
    end
    clear s h model A B T Z
end
end

function compare_eval(f,name,dirs,Z,S,H,first)
tags={'old','new'};
for r=1:4
    for j=[first 3-first]
        addpath(dirs{j});
        clear Evaluation mlc_auc_rows mlc_rank_rows
        if ~strcmp(which('Evaluation'),fullfile(dirs{j},'Evaluation.m'))
            error('MLCT:Path','Another evaluation function takes precedence.');
        end
        Evaluation(Z,S,H);
        c=cputime; timer=tic;
        result{j}=Evaluation(Z,S,H);
        wall(j)=toc(timer); cpu(j)=cputime-c;
        rmpath(dirs{j});
    end
    assert(isequaln(result{1},result{2}));
    fprintf(f,'%s,%d,%d,%d,%s',name,size(Z,1),size(Z,2),r,tags{first});
    fprintf(f,',%.17g',[wall cpu numel(fieldnames(result{1}))]);
    fprintf(f,'\n');
    first=3-first;
end
end

function reset_session(saved,state)
path(saved); rng(state);
end
