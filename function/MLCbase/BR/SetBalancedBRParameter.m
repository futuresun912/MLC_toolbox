function p=SetBalancedBRParameter(~)
%SETBALANCEDBRPARAMETER Training-only F-beta calibration for binary relevance.
%   beta below one emphasizes precision. shrink is the maximum weight of
%   a label's own cutoff. rareCount halves that weight at this support.
%   maxLinear limits the width of the normalized binary feature design.
p=SetKernelBRParameter([]);
p.beta=.85;
p.shrink=.5;
p.rareCount=20;
p.maxLinear=2048;
% Optional positive multipliers on the map's base ridge penalty.
% For example, [1 .25 .5 2 4 8] enables training-only generalized CV.
p.penaltyScales=[];
end
