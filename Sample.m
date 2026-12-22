% Run all five stored Enron folds without external solvers or executables.
% Edit methods to compare other pipelines, for example {'BR',{'PCA','rCC'}}.
dataname='enron';
numCV=5;
options=struct('methods',{{'BR','KernelBR','BalancedBR'}},'folds',numCV,...
    'storePredictions',true,'storeScores',true);
[meanResults,standardErrors,foldResults,details]=mlc_run(dataname,options);
% Each row corresponds to the original example, scored out of sample.
conf=details.scores{2,1};
pred=details.predictions{2,1};
res=cell2struct(num2cell(meanResults(2:end,2)),details.metrics(2:end),1);
