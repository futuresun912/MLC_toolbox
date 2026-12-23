function [model,diagnostics]=KernelBR_fit(X,Y,maxCenters,lambda,calibration)
%KERNELBR_FIT Fit a reusable nonlinear binary relevance model.
%   model=KernelBR_fit(X,Y) takes N-by-D predictors and binary L-by-N labels.
%   maxCenters (768) caps landmarks. lambda (.18) is the ridge penalty.
%   [model,d] also returns landmark indices, the smoother diagonal and
%   training-only calibration diagnostics. The optional fifth argument
%   contains BalancedBR calibration parameters. No training responses are
%   required at prediction time. See also KernelBR_predict, KernelBR.
validateattributes(X,{'numeric','logical'},{'real','2d','nonempty'});
if issparse(X)
    validateattributes(nonzeros(X),{'numeric','logical'},{'finite'});
else
    validateattributes(X,{'numeric','logical'},{'finite'});
end
validateattributes(Y,{'numeric','logical'},{'real','2d','nonempty','binary','ncols',size(X,1)});
if nargin<5, calibration=[]; end
if nargin<3, maxCenters=768; end
if nargin<4, lambda=.18; end
validateattributes(maxCenters,{'numeric'},{'real','scalar','integer','positive','finite'});
validateattributes(lambda,{'numeric'},{'real','scalar','finite','positive'});
lambda=double(lambda);
X=double(X); Y=double(Y);
n=size(X,1); r=min(n,double(maxCenters));
if r<n
    % Restore the calling stream even if the fit is interrupted.
    state=rng; cleanup=onCleanup(@()rng(state)); %#ok<NASGU>
    rng(1,'twister'); rows=randperm(n,r);
else
    rows=1:n;
end
% Check the training representation without additional dense copies.
binary=nnz(X)==nnz(X==1);
model=struct('width',size(X,2),'binary',binary);
if ~binary
    mu=full(mean(X,1)); scale=full(std(X,0,1));
    % Summing equal decimals can leave a positive roundoff-scale std.
    % A feature constant in training must have no effect on new rows.
    keep=scale>0 & full(min(X,[],1)~=max(X,[],1));
    model.columns=find(keep);
    % Keep a 1-by-0 row when the only feature was dropped.
    model.mu=mu(1,keep);
    model.scale=scale(1,keep)*sqrt(nnz(keep));
end
% Limit dense feature, score and kernel blocks. Sparsely represented
% inputs may have more columns than would fit a dense query block.
step=max(1,floor(2^20/max(r,size(Y,1))));
if ~binary, step=min(step,max(1,floor(2^22/max(1,numel(model.columns))))); end
% Keep the working set small when applying the landmark map in blocks.
% Preserve whole-Gram reuse when every training row is a landmark.
if n>r, step=min(step,max(1,floor(2^17/r))); end
model.step=step;
[G,model]=kernelbr_block(model,X(rows,:),n==r);
% All training rows are landmarks on small datasets. Reuse this exact Gram.
reuse=(n==r && n<=step);
% When landmarks account for a substantial part of the training set,
% reuse their raw kernel columns before adding the numerical shift.
% Bound this extra copy of the landmark Gram at 8 MiB.
share=n>r && n<=4*r && r<=1024;
if reuse || share, trainingGram=G; end
if share
    landmark=zeros(1,n);
    landmark(rows)=1:r;
end
% A small diagonal shift keeps duplicate landmarks numerically safe.
G(1:r+1:end)=G(1:r+1:end)+1e-8;
G=(G+G')/2;
% With K the r-by-n kernel block matrix, the coefficients solve
% (K*K' + lambda*G) * weights = K*Y'. For tall designs precondition
% both sides with the symmetric map P below. It scales the constant
% direction by 1/r and keeps the other directions unchanged. This
% suppresses the kernel offset without changing the ridge estimator,
% avoiding one triangular solve for each training block.
% GCV requires an identity penalty in the feature coordinates.
tune=isfield(calibration,'penaltyScales') && ~isempty(calibration.penaltyScales);
fast=(~tune && n>=2*r && r>=16 && lambda>=.1);
while true
    if fast
        A=lambda*project(project(G)');
        A=(A+A')/2;
    else
        R=chol(G,'lower');
        if tune, A=zeros(r); else, A=lambda*eye(r); end
    end
    B=zeros(r,size(Y,1));
    % Cache at most 64 MiB of transformed features for calibration.
    cache=cell(1,min(ceil(n/step),floor(2^23/(r*step))));
    for first=1:step:n
        q=first:min(first+step-1,n);
        if reuse
            F=trainingGram; clear trainingGram
        elseif share
            cols=landmark(q);
            fresh=cols==0;
            F=zeros(r,numel(q));
            if any(~fresh), F(:,~fresh)=trainingGram(:,cols(~fresh)); end
            if any(fresh)
                F(:,fresh)=kernelbr_block(model,X(q(fresh),:));
            end
        else
            F=kernelbr_block(model,X(q,:));
        end
        if fast, F=project(F); else, F=R\F; end
        A=A+F*F'; B=B+F*Y(:,q)';
        block=(first-1)/step+1;
        if block<=numel(cache), cache{block}=F; end
    end
    if tune
        % Search in lower-triangular coordinates so the selected solve
        % also supplies the coefficients and factor for calibration.
        [lambda,model.gcv,U,W]=br_gcv(A,B,n,nnz(Y),lambda,calibration.penaltyScales,true);
        break
    end
    if ~fast, U=chol(A,'lower'); break; end
    [U,flag]=chol(A,'lower');
    if flag==0 && rcond(U)>1e-8, break; end
    % Recompute in whitened coordinates on poorly conditioned designs.
    fast=false;
end
if ~tune, W=U'\(U\B); end
clear A B G trainingGram
if fast, testWeights=project(W); else, testWeights=R'\W; end
% Leave-one-response-out scores for this fixed training feature map.
% With h_i the smoother diagonal, prediction without i is
% (fitted_i - h_i y_i)/(1-h_i). No test label or test statistic is used.
[sample,loo]=br_joint_sample(calibration,n,size(Y,1));
% Diagnostics need the complete smoother diagonal. For a bounded
% joint sample, otherwise score only rows used by the calibration.
subset=nargout<2 && ~isempty(sample) && numel(sample)<n;
counts=[];
grid=.05:.025:.55;
tp=zeros(size(grid)); predicted=tp;
if nargout>1, leverages=zeros(n,1); end
for first=1:step:n
    q=first:min(first+step-1,n);
    block=(first-1)/step+1;
    % Switch coordinates even if this first uncached block is skipped.
    % For raw kernel columns K, U\(R\K) = (R*U)\K.
    if ~fast && block==numel(cache)+1
        U=R*U;
        W=testWeights;
    end
    if subset
        take=sample>=first & sample<=q(end);
        q=sample(take);
        if isempty(q), continue; end
    end
    if block<=numel(cache)
        F=cache{block}; cache{block}=[];
        if subset, F=F(:,q-first+1); end
    elseif fast
        F=project(kernelbr_block(model,X(q,:)));
    else
        F=kernelbr_block(model,X(q,:));
    end
    h=sum((U\F).^2,1);
    if nargout>1, leverages(q)=h(:); end
    labels=full(Y(:,q));
    z=bsxfun(@rdivide,W'*F-bsxfun(@times,h,labels),max(eps,1-h));
    if ~isempty(calibration)
        if subset
            loo(:,take)=z;
        elseif ~isempty(sample)
            take=sample>=first & sample<=q(end);
            loo(:,take)=z(:,sample(take)-first+1);
        else
            counts=br_cut_counts(counts,z,labels);
        end
        if nargout<2, continue; end
    end
    % histc groups all candidates in one pass. The final bin is +Inf.
    bins=[grid Inf];
    positive=logical(labels);
    if any(positive(:))
        pos=histc(z(positive),bins); %#ok<HISTC>
    else
        pos=zeros(size(bins));
    end
    total=histc(z(:),bins); %#ok<HISTC>
    tp=tp+reshape(pos(1:end-1),1,[]);
    predicted=predicted+reshape(total(1:end-1),1,[]);
end
tp=fliplr(cumsum(fliplr(tp))); predicted=fliplr(cumsum(fliplr(predicted)));
micro=2*tp./max(1,nnz(Y)+predicted);
best=find(micro==max(micro),1,'last');
cut=grid(best);
model.weights=testWeights;
model.lambda=lambda;
if ~isempty(calibration) && isempty(sample)
    [cut,model.globalCut]=br_fit_cuts(counts,sum(Y,2),calibration);
end
model.threshold=cut;
model.active=any(Y,2);
model.constantOne=all(Y,2);
model.nonempty=all(any(Y,1));
if ~isempty(sample)
    model=br_joint_fit(model,loo,Y(:,sample),calibration,sum(Y,2));
    cut=model.threshold;
end
if nargout>1
    diagnostics=struct('centers',rows,'threshold',cut,'leverage',leverages,...
        'thresholds',grid,'looMicro',micro,'nonempty',model.nonempty);
end
end

function Z=project(F)
% Apply P = I - (1 - 1/r)*ones(r,r)/r without forming that matrix.
r=size(F,1);
Z=bsxfun(@minus,F,((1-1/r)/r)*sum(F,1));
end
