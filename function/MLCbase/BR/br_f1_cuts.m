function [cut,hits,votes]=br_f1_cuts(cut,counts,Z,Y,support,fullSupport,limit,blend,prior)
%BR_F1_CUTS Refine common-label decisions without changing ranking scores.
%   For a baseline F1 of f, a change improves F1 iff
%   2 * change in true positives > f * change in predicted positives.
%   Use pooled and per-label f on the same calibration examples. The
%   check below precedes the nonempty safeguard and set decoding.
r=find(fullSupport(:)>limit & support>0 & support<size(Y,2));
H=bsxfun(@ge,Z,cut);
hits=sum(H & Y,2); votes=sum(H,2);
if isempty(r) || blend==0, return; end
micro=2*sum(hits)/max(1,sum(votes)+sum(support));
local=2*hits(r)./(support(r)+votes(r));
cost=(micro+local)/2;
% Search the existing grid in descending order. Equal gains favor the
% higher cutoff. Only consider moves with a positive pooled gain.
dt=bsxfun(@minus,cumsum(counts.tp(r,end:-1:1),2),hits(r));
dp=bsxfun(@minus,cumsum(counts.predicted(r,end:-1:1),2),votes(r));
gain=2*dt-bsxfun(@times,cost,dp);
gain(2*dt<=micro*dp)=-Inf;
[best,j]=max(gain,[],2);
use=best>0;
if ~any(use), return; end
r=r(use);
target=reshape(counts.grid(end+1-j(use)),[],1);
weight=blend*support(r)./(support(r)+prior);
candidate=cut(r)+weight.*(target-cut(r));
% Shrinkage can cross a different set of examples than the grid optimum.
% Recheck the exact off-grid decisions before accepting each move.
P=bsxfun(@ge,Z(r,:),candidate);
dt=sum(P & Y(r,:),2)-hits(r);
dp=sum(P,2)-votes(r);
keep=2*dt>=micro*dp & 2*dt>=cost(use).*dp;
r=r(keep);
cut(r)=candidate(keep);
% Carry exact counts forward to the tail and support rules.
hits(r)=hits(r)+dt(keep);
votes(r)=votes(r)+dp(keep);
end
