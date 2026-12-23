function benchmark_adaptive(out,names,trial,variants)
%BENCHMARK_ADAPTIVE Compare GCV decision rules on identical splits.
%   benchmark_adaptive('holdout.csv',{'CAL500','yeast'},4)
%   benchmark_adaptive('f1.csv',[],5,{'JointGCV','AdaptiveGCV','F1GCV'})
%   Tail metrics include labels with 1 to 20 positives in the full outer
%   training fold. Unsupported labels never enter this evaluation group.
if nargin<4, variants={'JointGCV','AdaptiveGCV'}; end
if nargin<3, trial=1; end
validateattributes(trial,{'numeric'},{'scalar','positive','finite','integer','real'});
root=fileparts(fileparts(mfilename('fullpath')));
saved=path; restore=onCleanup(@()path(saved)); %#ok<NASGU>
addpath(root,fullfile(root,'function','util'));
if nargin<2 || isempty(names)
    f=fopen(fullfile(root,'tests','balanced_results.csv'),'r'); assert(f>=0);
    source=onCleanup(@()fclose(f));
    fgetl(f); rows=textscan(f,'%s%*[^\n]','Delimiter',',');
    names=unique(rows{1},'stable'); clear source
end
if ischar(names) || isstring(names), names=cellstr(names); end
if ischar(variants) || isstring(variants), variants=cellstr(variants); end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
header=true;
auto=any(strcmp(variants,'AutoGCV'));
extra='';
if auto, extra=',strategy'; end
for i=1:numel(names)
    name=names{i};
    if trial>1 && strcmp(name,'image'), continue; end
    opts=struct('methods',{variants},'trials',trial,'verbose',false,'storePredictions',true);
    [~,~,v,info]=mlc_run(name,opts);
    [~,Y]=read_Data(name,5);
    Y=Y'>0;
    if header
        fprintf(f,'dataset,trial,split,method,fold,n_test,penalty,beta,bonus,contextWeight,rareLabels,rareTP,rarePredicted,rarePositives,rareMacroF1,rareMicroF1,train,test,eval,%s%s\n',strjoin(info.metrics(2:end),','),extra);
        header=false;
    end
    for k=1:size(v,2)
        te=info.fold==k;
        support=sum(Y(~te,:),1);
        rare=support>=1 & support<=20;
        truth=Y(te,rare);
        for j=1:numel(variants)
            d=info.decision{k,j}; weight=1;
            if isfield(d,'contextWeight'), weight=d.contextWeight; end
            H=info.predictions{j}(te,rare);
            tp=sum(truth & H,1); den=sum(truth,1)+sum(H,1);
            macro=NaN; micro=NaN;
            if any(rare)
                macro=mean(2*tp./max(1,den));
                micro=2*sum(tp)/max(1,sum(den));
            end
            fprintf(f,'%s,%d,%s,%s,%d,%d',name,trial,info.source,info.methods{j},k,nnz(te));
            fprintf(f,',%.17g',[info.penalty(k,j),d.beta,d.bonus,weight,nnz(rare),sum(tp),nnz(H),nnz(truth),macro,micro,...
                info.trainSeconds(k,j),info.testSeconds(k,j),info.evalSeconds(k,j),v(2:end,k,j)']);
            if auto
                strategy='-';
                if isfield(d,'strategy'), strategy=d.strategy; end
                fprintf(f,',%s',strategy);
            end
            fprintf(f,'\n');
        end
    end
    clear info Y
end
end
