function [cut,hits,votes]=br_tail_cuts(cut,counts,Z,Y,support,fullSupport,limit,hits,votes,shareMargin,auto)
%BR_TAIL_CUTS Adjust rare-label cutoffs only with calibration evidence.
%   Full training support defines rarity. The score sample provides all
%   other counts. The baseline uses the actual off-grid cutoffs. For each
%   label require 2*addedTP >= baselineMicroF1*addedPredictions. Summing
%   preserves calibration Micro-F1 before the nonempty and set rules.
%   With shareMargin, permit moves within the existing decision margin.
%   With auto, weak pooled calibration disables sharing and can remove
%   votes for rare labels with only false positives in calibration.
if nargin<11, auto=false; end
if nargin<10, shareMargin=false; end
if nargin<9
    H=bsxfun(@ge,Z,cut);
    hits=sum(H & Y,2); votes=sum(H,2);
end
r=find(support>0 & fullSupport(:)<=limit);
if isempty(r), return; end
grid=counts.grid;
tp=fliplr(cumsum(fliplr(counts.tp(r,:)),2));
pp=fliplr(cumsum(fliplr(counts.predicted(r,:)),2));
% Share evidence across rare labels. Ties favor the higher threshold.
quality=sum(tp,1)./(sum(support(r))+sum(pp,1));
best=find(quality==max(quality),1,'last');
floorCut=grid(best);
baseline=2*sum(hits)/max(1,sum(votes)+sum(support));
weak=auto && (quality(best)==0 || 2*quality(best)<baseline/6);
if ~weak && ~any(cut(r)>floorCut), return; end
addedTP=bsxfun(@minus,tp,hits(r));
addedPP=bsxfun(@minus,pp,votes(r));
% Limit the predicted positives to the label's sampled support.
evidence=addedTP>0;
if shareMargin && ~weak, evidence=evidence | (addedPP==0); end
ok=evidence & 2*addedTP>=baseline*addedPP & ...
   bsxfun(@le,pp,support(r)) & bsxfun(@lt,grid,cut(r));
ok(:,grid<floorCut)=false;
[valid,j]=max(ok,[],2);
valid=logical(valid);
if any(valid)
    idx=sub2ind(size(tp),find(valid),j(valid));
    u=r(valid);
    cut(u)=reshape(grid(j(valid)),[],1);
    hits(u)=tp(idx);
    votes(u)=pp(idx);
end
if weak
    % Use the first higher cutoff with zero votes only when all current
    % votes are false positives. This preserves every calibration hit.
    [valid,j]=max(pp==0 & bsxfun(@gt,grid,cut(r)),[],2);
    valid=valid & hits(r)==0 & votes(r)>0;
    cut(r(valid))=reshape(grid(j(valid)),[],1);
    votes(r(valid))=0;
end
end
