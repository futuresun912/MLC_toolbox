function o=br_joint_options(adaptive)
%BR_JOINT_OPTIONS Optional label context and decision search for BalancedBR.
%   Set m.param{1}.joint=br_joint_options() on a BalancedBR pipeline.
%   Use br_joint_options(true) to enable AdaptiveGCV's three adjustments:
%   estimate the correction strength, protect lower-support decisions and
%   recalibrate cutoffs for labels with up to 20 positives. Disable either
%   stage with maxContext=0 or maxSets=0. Weights apply to exact match,
%   Hamming score, Macro-F1 and Micro-F1, in that order.
%   f1Blend limits the shift toward an F1 cutoff for non-tail labels.
%   balanceSupport enables SetGCV's final common-label adjustment.
%   guard constrains common-label expansion, shares rare-label margins
%   and checks the size of a proposed label set after decision search.
%   auto checks the evidence for sharing rare cutoffs and chooses how
%   far to extend common-label predictions on three training partitions.
o=struct('maxContext',128,'ridge',10,'maxSets',64,...
    'betas',[.85 .75 .95],'bonuses',[0 .25 .5 1],...
    'weights',[1 1 2 4],'adaptive',false,'tailSupport',0,'supportPower',1,...
    'f1Blend',0,'balanceSupport',false,'guard',false,'auto',false);
if nargin>0
    validateattributes(adaptive,{'logical','numeric'},{'scalar','binary'});
    if adaptive
        o.adaptive=true;
        o.tailSupport=20;
        o.supportPower=2;
    end
end
end
