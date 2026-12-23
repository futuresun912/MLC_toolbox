function cut=br_support_cuts(cut,counts,n,support,fullSupport,limit,hits,votes,guard)
%BR_SUPPORT_CUTS Adjust common-label cutoffs using the existing histograms.
%   The calibration sample supplies all counts except the rarity check.
%   Evaluate the rules against the same off-grid baseline, before decoding.
if nargin<9, guard=false; end
r=find(fullSupport(:)>limit & support>0 & support<n);
if isempty(r), return; end
micro=2*sum(hits)/max(1,sum(votes)+sum(support));
card=sum(support)/n;
grid=counts.grid(end:-1:1);
tp=cumsum(counts.tp(r,end:-1:1),2);
pp=cumsum(counts.predicted(r,end:-1:1),2);
s=support(r); h=hits(r); v=votes(r);
local=2*h./(s+v);
% Seek the highest grid cutoff covering a fraction of sampled support.
% A lower cutoff must recover true positives, maintain per-label F1
% and meet a marginal precision floor that relaxes for dense outputs.
target=min(.75,2*sqrt(card/numel(support)))*s;
[found,j]=max(bsxfun(@ge,pp,target),[],2);
j(~found)=numel(grid);
idx=sub2ind(size(pp),(1:numel(r))',j);
floorF1=max(local,.5*micro/sqrt(max(1,card)));
lower=v<target & tp(idx)>h & 2*(tp(idx)-h)>=floorF1.*(pp(idx)-v);
if guard && any(lower)
    % If the proposed move admits too many false positives, back off to
    % the closest feasible cutoff toward the original decision. Keep the
    % original if no move recovers a hit at the required precision.
    k=find(lower);
    dt=tp(k,:)-h(k);
    dp=pp(k,:)-v(k);
    feasible=dt>0 & 2*dt>=max(local(k),.5*micro).*dp;
    feasible=feasible & (1:numel(grid))<=j(k);
    [found,col]=max(feasible(:,end:-1:1),[],2);
    lower(k)=found;
    j(k)=numel(grid)+1-col;
end
cut(r(lower))=reshape(grid(j(lower)),[],1);
% For excess votes, raise the cutoff in proportion to the imbalance.
% Reject moves that reduce pooled F1 in isolation or cost over .05 in
% label F1. Rounding to the existing grid makes all counts exact.
shift=.2*max(0,v-s)./(v+s);
j=1+round((grid(1)-cut(r)-shift)/(grid(1)-grid(2)));
j=min(numel(grid),max(1,j));
idx=sub2ind(size(pp),(1:numel(r))',j);
raise=v>s & pp(idx)<v & 2*(h-tp(idx))<=micro*(v-pp(idx)) & ...
    2*tp(idx)>=(local-.05).*(s+pp(idx));
cut(r(raise))=reshape(grid(j(raise)),[],1);
end
