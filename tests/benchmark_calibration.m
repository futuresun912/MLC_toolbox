function benchmark_calibration(out,names)
%BENCHMARK_CALIBRATION Export KernelBR and BalancedBR fold metrics.
%   From the project root, addpath('tests') and run
%   benchmark_calibration('comparison.csv',{'flags','image'})
%   Omit names to repeat both trials on all distinct datasets.
if nargin<2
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
for trial=1:2
    for i=1:numel(names)
        name=names{i};
        if trial==2 && strcmp(name,'image'), continue; end
        opts=struct('methods',{{'KernelBR','BalancedBR'}},'trials',trial,'verbose',false);
        [~,~,v,info]=mlc_run(name,opts);
        if header
            fprintf(f,'dataset,trial,split,method,fold,n_test,%s\n',strjoin(info.metrics(2:end),','));
            header=false;
        end
        for j=1:2
            for k=1:size(v,2)
                fprintf(f,'%s,%d,%s,%s,%d,%d',name,trial,info.source,info.methods{j},k,nnz(info.fold==k));
                fprintf(f,',%.17g',v(2:end,k,j));
                fprintf(f,'\n');
            end
        end
    end
end
end
