function [res,conf,pred]=conductExpriments(method,numTrial,numCV,dataname)
%CONDUCTEXPRIMENTS Legacy nested-cell outputs backed by mlc_run.
%   res{trial}{fold} contains the original 15 fields. Optional outputs
%   contain only the test rows in their original order.
validateattributes(numTrial,{'numeric'},{'scalar','integer','positive','finite','real'});
o=struct('methods',{{method}},'folds',numCV,'trials',1:double(numTrial),...
    'verbose',false,'storePredictions',nargout>2,'storeScores',nargout>1);
[~,~,v,info]=mlc_run(dataname,o);
K=max(info.fold(:,1)); res=cell(numTrial,1);
if nargout>1, conf=cell(numTrial,1); end
if nargout>2, pred=cell(numTrial,1); end
for r=1:numTrial
    res{r}=cell(K,1);
    if nargout>1, conf{r}=cell(K,1); end
    if nargout>2, pred{r}=cell(K,1); end
    for k=1:K
        ix=info.fold(:,r)==k; col=(r-1)*K+k;
        res{r}{k}=cell2struct(num2cell(v(2:end,col,1)),info.metrics(2:end),1);
        if nargout>1, conf{r}{k}=info.scores{1,r}(ix,:); end
        if nargout>2, pred{r}{k}=double(info.predictions{1,r}(ix,:)); end
    end
end
end
