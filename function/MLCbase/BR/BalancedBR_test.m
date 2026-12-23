function [conf,time,pred]=BalancedBR_test(~,~,Xt,model,method)
%BALANCEDBR_TEST Return unthresholded scores and fitted binary decisions.
timer=tic;
batch=method.param{1}.batchSize;
if ~model.linear
    [pred,conf]=KernelBR_predict(model,Xt,batch);
    pred=pred'; conf=conf';
else
    validateattributes(Xt,{'numeric','logical'},{'2d','real','ncols',model.width});
    if issparse(Xt), vals=nonzeros(Xt); else, vals=Xt(:); end
    if any(~isfinite(vals)), error('MLCT:Data','Nonfinite test feature.'); end
    validateattributes(batch,{'numeric'},{'integer','finite','positive','scalar','real'});
    step=min(model.step,double(batch));
    n=size(Xt,1); conf=zeros(n,size(model.weights,2)); pred=conf;
    for start=1:step:n
        q=start:min(n,start+step-1);
        A=br_unit_design(Xt(q,:));
        % For sparse inputs, accumulate all label scores for one row
        % at a time, as in the training-fold prediction pass.
        if issparse(A)
            scores=model.weights'*A';
        else
            scores=(A*model.weights)';
        end
        [h,s]=br_decisions(model,scores);
        conf(q,:)=s'; pred(q,:)=h';
    end
end
time=toc(timer);
end
