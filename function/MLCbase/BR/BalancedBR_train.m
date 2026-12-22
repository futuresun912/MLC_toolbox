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
    G=full(A'*A);
    G(1:d+2:end)=G(1:d+2:end)+lambda;
    R=chol(G);
    W=R\(R'\full(A'*double(Y)));
    step=max(1,floor(2^20/max(L,d+1)));
    counts=[];
    for start=1:step:n
        q=start:min(n,start+step-1);
        F=A(q,:); labels=full(double(Y(q,:)));
        h=sum((full(F)/R).^2,2);
        z=bsxfun(@rdivide,F*W-bsxfun(@times,h,labels),max(eps,1-h));
        counts=br_cut_counts(counts,z',labels');
    end
    [cut,globalCut]=br_fit_cuts(counts,sum(Y,1),p);
    model=struct('linear',true,'width',d,'weights',W,'lambda',lambda,...
        'step',step,'threshold',cut,'globalCut',globalCut,'active',any(Y,1)',...
        'constantOne',all(Y,1)','nonempty',all(any(Y,2)));
end
time=toc(timer);
end
