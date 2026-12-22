function pred=Thresholding(conf,method,Y)
%THRESHOLDING Turn N-by-L scores into binary decisions.
%   method.type is case-insensitive. Ties in a ranked cut favor the
%   smaller original row (PCut) or column (RCut) index.
%   SCut (default) uses score > method.param, scalar or L-vector (0.5).
%   RCut keeps the highest k labels per row. Set method.param to k.
%   PCut keeps method.param(j) examples per label, an L-vector of counts.
%   Without a rank/count parameter, pass Ntrain-by-L training labels Y.
%   RCut uses ceil(mean cardinality). PCut uses ceil(N * prevalence)
%   independently per label, so its result depends on the query batch.
%   Never pass test labels to choose these counts.
%
%   References: Tang, Rajan and Narayanan (WWW 2009) and Fan and Lin
%   (2007), A study on threshold selection for multi-label classification.
if nargin<2 || isempty(method), method=struct(); end
if ~isstruct(method) || ~isscalar(method)
    error('MLC:Threshold','Expected a scalar threshold settings struct.');
end
validateattributes(conf,{'numeric','logical'},{'2d','real','finite'});
if ~isfield(method,'type'), method.type='SCut'; end
mode=validatestring(method.type,{'SCut','RCut','PCut'});
[n,L]=size(conf);
hasParam=isfield(method,'param') && ~isempty(method.param);
if strcmp(mode,'SCut')
    cut=.5;
    if hasParam
        validateattributes(method.param,{'numeric'},{'real','finite','vector'});
        cut=double(method.param(:))';
    end
    if isscalar(cut)
        pred=double(conf>cut);
    elseif numel(cut)==L
        pred=double(bsxfun(@gt,conf,cut));
    else
        error('MLC:Threshold','SCut expects a scalar or one cutoff per label.');
    end
    return
end
if hasParam
    validateattributes(method.param,{'numeric'},{'vector','real','finite','nonnegative','integer'});
    count=full(double(method.param(:)))';
else
    if nargin<3
        error('MLC:Threshold','Supply explicit counts or training labels for a ranked cut.');
    end
    validateattributes(Y,{'numeric','logical'},{'2d','nonempty','real','ncols',L});
    pos=Y==1;
    if nnz(pos)~=nnz(Y) && (nnz(Y)~=numel(Y) || nnz(Y==-1)+nnz(pos)~=numel(Y))
        error('MLC:Threshold','Expected 0/1 or -1/+1 training labels.');
    end
    if strcmp(mode,'RCut')
        count=ceil(nnz(pos)/size(Y,1));
    else
        count=ceil(full(sum(pos,1))*n/size(Y,1));
    end
end
pred=zeros(n,L);
if strcmp(mode,'RCut')
    if ~isscalar(count) || count>L
        error('MLC:Threshold','RCut expects an integer in [0,L].');
    end
    if count==0 || n==0, return; end
    if count==L, pred(:)=1; return; end
    step=max(1,floor(2^18/L));
    for first=1:step:n
        rows=first:min(first+step-1,n);
        [~,order]=sort(full(conf(rows,:)),2,'descend');
        pred(bsxfun(@plus,rows',(order(:,1:count)-1)*n))=1;
    end
else
    if numel(count)~=L || any(count>n)
        error('MLC:Threshold','PCut expects one integer in [0,N] per label.');
    end
    if n==0, return; end
    pred(:,count==n)=1;
    for j=find(count>0 & count<n)
        [~,order]=sort(full(conf(:,j)),'descend');
        pred(order(1:count(j)),j)=1;
    end
end
end
