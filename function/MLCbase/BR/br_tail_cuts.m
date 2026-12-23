function [cut,hits,votes]=br_tail_cuts(cut,counts,Z,Y,support,fullSupport,limit,hits,votes,shareMargin)
%BR_TAIL_CUTS Lower rare-label cutoffs only with calibration evidence.
%   Full training support defines rarity. The score sample provides all
%   other counts. The baseline uses the actual off-grid cutoffs. For each
%   label require 2*addedTP >= baselineMicroF1*addedPredictions. Summing
%   preserves calibration Micro-F1 before the nonempty and set rules.
%   With shareMargin, permit moves within the existing decision margin.
%   No training decision may change unless added true positives qualify.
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
floorCut=grid(find(quality==max(quality),1,'last'));
if ~any(cut(r)>floorCut), return; end
baseline=2*sum(hits)/max(1,sum(votes)+sum(support));
addedTP=bsxfun(@minus,tp,hits(r));
addedPP=bsxfun(@minus,pp,votes(r));
% Limit the predicted positives to the label's sampled support.
evidence=addedTP>0;
if shareMargin, evidence=evidence | (addedPP==0); end
ok=evidence & 2*addedTP>=baseline*addedPP & ...
   bsxfun(@le,pp,support(r)) & bsxfun(@lt,grid,cut(r));
ok(:,grid<floorCut)=false;
[valid,j]=max(ok,[],2);
valid=logical(valid);
if any(valid)
    idx=sub2ind(size(tp),find(valid),j(valid));
    r=r(valid);
    cut(r)=reshape(grid(j(valid)),[],1);
    hits(r)=tp(idx);
    votes(r)=pp(idx);
end
end
