function [model,time]=BalancedBR_train(X,Y,method)
%BALANCEDBR_TRAIN Calibrated BR for binary and continuous features.
%   Use a normalized linear map for tall binary designs of bounded
%   width. Otherwise retain the KernelBR landmark map. Both paths
%   calibrate cutoffs using only the current training partition.
timer=tic; p=method.param{1};
validateattributes(p.beta,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(p.shrink,{'numeric'},{'scalar','real','>=',0,'<=',1});
validateattributes(p.rareCount,{'numeric'},{'scalar','real','finite','positive'});
validateattributes(p.maxLinear,{'numeric'},{'scalar','real','integer','finite','nonnegative'});
[n,d]=size(X); L=size(Y,2);
if n<=d || d>p.maxLinear || nnz(X)~=nnz(X==1)
    model=KernelBR_fit(X,Y',p.maxCenters,p.lambda,p);
    model.linear=false;
else
    validateattributes(X,{'numeric','logical'},{'2d','real','nonempty'});
    validateattributes(Y,{'numeric','logical'},{'real','nonempty','binary','2d','nrows',n});
    % Row normalization fixes the trace of the non-intercept Gram at
    % approximately n. Scale the penalty with its mean diagonal.
    lambda=min(6,max(1,.5*n/d));
    A=br_unit_design(X);
    G=br_unit_gram(A);
    B=full(A'*double(Y));
    tune=isfield(p,'penaltyScales') && ~isempty(p.penaltyScales);
    U=[];
    if tune
        if issparse(A) && n>=4*(d+1) && nnz(A)<.06*numel(A)
            [lambda,search,R,W,U]=br_gcv(G,B,n,nnz(Y),lambda,p.penaltyScales);
        else
            [lambda,search,R,W]=br_gcv(G,B,n,nnz(Y),lambda,p.penaltyScales);
        end
    else
        G(1:d+2:end)=G(1:d+2:end)+lambda;
        R=chol(G);
        W=R\(R'\B);
    end
    clear G B
    step=max(1,floor(2^20/max(L,d+1)));
    [sample,loo]=br_joint_sample(p,n,L);
    % The ridge coefficients use the complete fold. Only the selected
    % rows require leave-one-response-out predictions for joint fitting.
    subset=~isempty(sample) && numel(sample)<n;
    if subset, A=A(sample,:); end
    m=size(A,1);
    leverages=br_leverage(A,R,step,U);
    clear R U
    if issparse(A), A=A'; WT=W'; end
    counts=[];
    for start=1:step:m
        q=start:min(m,start+step-1);
        if subset, rows=sample(q); else, rows=q; end
        labels=full(double(Y(rows,:)))';
        h=leverages(q)';
        if issparse(A)
            score=WT*A(:,q);
        else
            score=(A(q,:)*W)';
        end
        z=bsxfun(@rdivide,score-bsxfun(@times,h,labels),max(eps,1-h));
        if subset
            loo(:,q)=z;
        elseif ~isempty(sample)
            take=sample>=start & sample<=q(end);
            loo(:,take)=z(:,sample(take)-start+1);
        else
            counts=br_cut_counts(counts,z,labels);
        end
    end
    model=struct('linear',true,'width',d,'weights',W,'lambda',lambda,...
        'step',step,'active',any(Y,1)',...
        'constantOne',all(Y,1)','nonempty',all(any(Y,2)));
    if tune, model.gcv=search; end
    if isempty(sample)
        [model.threshold,model.globalCut]=br_fit_cuts(counts,sum(Y,1),p);
    else
        model=br_joint_fit(model,loo,Y(sample,:)',p,sum(Y,1)');
    end
end
time=toc(timer);
end
