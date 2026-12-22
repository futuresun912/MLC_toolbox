function [loss,p,j]=mlc_sparse_ranks(S,Y)
%MLC_SPARSE_RANKS Rank positive entries without expanding implicit zeros.
%   One ranking per column. The union of nonzero scores and positive labels
%   contains every event except negatives with score 0. Count those in
%   bulk. AUC gives tied negatives half credit, strict ranking gives none.
[L,m]=size(S);
ix=find((S~=0) | Y);
ix=ix(:);
s=full(S(ix)); s=double(s(:));
if any(~isfinite(s)), error('MLC:Score','Every score must be finite.'); end
if ~nnz(Y)
    loss=zeros(m,1); p=zeros(0,1); j=p; return
end
hit=full(Y(ix)); hit=hit(:);
col=1+floor((ix-1)/L);
num=accumarray(col,1,[m 1]);
offset=cumsum(num)-num;
% Count omitted, zero-scored negatives preceding each event in label order.
row=ix-L*(col-1);
before=row-((1:numel(ix))'-offset(col));
[~,order]=sortrows([col -s row],[1 2 3]);
s=s(order); hit=hit(order);
% Sorting within each column leaves the column index vector unchanged.
skipped=L-num(col);
boundary=col(2:end)~=col(1:end-1) | s(2:end)~=s(1:end-1);
first=find([true;boundary]);
last=find([boundary;true]);
g=cumsum([true;boundary]);
negative=[0;cumsum(~hit)];
base=cumsum(num-full(sum(Y,1))');
base=[0;base(1:end-1)];
above=negative(first)-base(col(first))+skipped(first).*(s(first)<0);
ties=negative(last+1)-negative(first)+skipped(first).*(s(first)==0);
j=col(hit); groups=g(hit);
if nargout==1
    loss=accumarray(j,above(groups)+.5*ties(groups),[m 1]);
else
    loss=accumarray(j,above(groups)+ties(groups),[m 1]);
    % Ties keep increasing label index. Positive scores precede all
    % omitted zeros, negative scores follow them, zeros keep their order.
    p=find(hit)-offset(j)+skipped(hit).*(s(hit)<0)+before(order(hit)).*(s(hit)==0);
end
end
