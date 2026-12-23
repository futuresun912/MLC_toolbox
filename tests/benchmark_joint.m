function benchmark_joint(out,names,trial,variants)
%BENCHMARK_JOINT Measure JointBR with optional component comparisons.
%   benchmark_joint('joint.csv',{'flags','scene'},1)
%   Use [] for all packaged benchmark datasets. For the decision and
%   context ablations, set variants to {'Context','Tuned','JointBR'}.
if nargin<4, variants={'JointBR'}; end
if nargin<3, trial=1; end
validateattributes(trial,{'numeric'},{'scalar','positive','finite','integer','real'});
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(root,fullfile(root,'function','MLCbase','BR'));
if nargin<2 || isempty(names)
    f=fopen(fullfile(root,'tests','balanced_results.csv'),'r'); assert(f>=0);
    input=onCleanup(@()fclose(f));
    fgetl(f); rows=textscan(f,'%s%*[^\n]','Delimiter',',');
    names=unique(rows{1},'stable'); clear input
end
if ischar(names) || isstring(names), names=cellstr(names); end
if ischar(variants) || isstring(variants), variants=cellstr(variants); end
methods=variants;
for i=1:numel(methods)
    switch variants{i}
        case {'Context','Tuned'}
            m=SetALLParams(struct('name',{{'BalancedBR'}}));
            opt=br_joint_options();
            opt.maxSets=0;
            if strcmp(variants{i},'Context'), opt.betas=m.param{1}.beta; end
            m.param{1}.joint=opt;
            methods{i}=m;
        case {'BalancedBR','GCVBR','JointBR','JointGCV'}
            % Native runner presets.
        otherwise
            error('MLCT:Variant','Unknown benchmark variant.');
    end
end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
header=true;
for i=1:numel(names)
    name=names{i};
    if trial>1 && strcmp(name,'image'), continue; end
    opts=struct('methods',{methods},'trials',trial,'verbose',false);
    [~,~,v,info]=mlc_run(name,opts);
    if header
        fprintf(f,'dataset,trial,split,method,fold,n_test,penalty,beta,bonus,train,test,eval,%s\n',strjoin(info.metrics(2:end),','));
        header=false;
    end
    for j=1:numel(methods)
        for k=1:size(v,2)
            d=info.decision{k,j};
            if isempty(d)
                beta=.85+.05*strcmp(variants{j},'GCVBR'); bonus=0;
            else
                beta=d.beta; bonus=d.bonus;
            end
            fprintf(f,'%s,%d,%s,%s,%d,%d',name,trial,info.source,variants{j},k,nnz(info.fold==k));
            fprintf(f,',%.17g',[info.penalty(k,j),beta,bonus,info.trainSeconds(k,j),info.testSeconds(k,j),info.evalSeconds(k,j),v(2:end,k,j)']);
            fprintf(f,'\n');
        end
    end
end
end
