function benchmark_gcv(out,names,trial)
%BENCHMARK_GCV Compare the fixed and GCV presets on matching outer splits.
%   benchmark_gcv('paired.csv',{'enron','scene'},2)
%   Omit names to run all distinct datasets. Image has only trial 1.
if nargin<3, trial=1; end
validateattributes(trial,{'numeric'},{'scalar','real','finite','integer','positive'});
if nargin<2 || isempty(names)
    root=fileparts(mfilename('fullpath'));
    f=fopen(fullfile(root,'balanced_results.csv'),'r'); assert(f>=0);
    input=onCleanup(@()fclose(f));
    fgetl(f); rows=textscan(f,'%s%*[^\n]','Delimiter',',');
    names=unique(rows{1},'stable'); clear input
end
if ischar(names) || isstring(names), names=cellstr(names); end
if isfile(out), error('MLCT:Exists','Choose a fresh output file.'); end
f=fopen(out,'w'); assert(f>=0);
output=onCleanup(@()fclose(f)); %#ok<NASGU>
header=true;
for i=1:numel(names)
    name=names{i};
    if trial>1 && strcmp(name,'image'), continue; end
    methods={'BalancedBR','GCVBR'};
    if mod(sum(double(name))+trial,2), methods=fliplr(methods); end
    opts=struct('methods',{methods},'trials',trial,'verbose',false);
    [~,~,v,info]=mlc_run(name,opts);
    if header
        fprintf(f,'dataset,trial,split,method,fold,n_test,penalty,train,test,eval,%s\n',strjoin(info.metrics(2:end),','));
        header=false;
    end
    for j=1:numel(methods)
        for k=1:size(v,2)
            fprintf(f,'%s,%d,%s,%s,%d,%d',name,trial,info.source,info.methods{j},k,nnz(info.fold==k));
            fprintf(f,',%.17g',[info.penalty(k,j),info.trainSeconds(k,j),info.testSeconds(k,j),info.evalSeconds(k,j),v(2:end,k,j)']);
            fprintf(f,'\n');
        end
    end
end
end
