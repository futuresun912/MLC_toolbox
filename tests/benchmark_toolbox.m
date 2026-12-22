function benchmark_toolbox(name,methods,out,mode,paperRoot)
%BENCHMARK_TOOLBOX Save one fold table and held-out decisions per method.
%   From the root, addpath('tests') and run
%   benchmark_toolbox('enron',{'BR','KernelBR'},tempname,'full')
if nargin<5, paperRoot=''; end
if nargin<4, mode='core'; end
if ~isfolder(out), mkdir(out); end
o=struct('methods',{methods},'seed',17,'folds',5,'metrics',mode,...
    'paperRoot',paperRoot,'storePredictions',true,'verbose',false);
[mu,~,v,info]=mlc_run(name,o);
fold=info.fold; source=info.source;
for i=1:numel(info.methods)
    file=fullfile(out,[name '-' info.methods{i}]);
    if isfile([file '.mat']) || isfile([file '.csv'])
        error('MLCT:Exists','Choose a fresh output directory.');
    end
    seconds=[info.trainSeconds(:,i) info.testSeconds(:,i)];
    decisions=info.predictions{i,1};
    save([file '.mat'],'decisions','seconds','fold','source','-v7');
    f=fopen([file '.csv'],'w'); assert(f>=0);
    cleanup=onCleanup(@()fclose(f));
    fprintf(f,'dataset,method,split,fold,train,test,%s\n',strjoin(info.metrics(2:end),','));
    for k=1:size(v,2)
        fprintf(f,'%s,%s,%s,%d',name,info.methods{i},source,k);
        fprintf(f,',%.17g',[seconds(k,:) v(2:end,k,i)']);
        fprintf(f,'\n');
    end
    clear cleanup
    fprintf('DONE %s %s %.3fs  %.5f %.5f %.5f %.5f\n',name,info.methods{i},sum(seconds(:)),mu(2:5,i));
end
end
