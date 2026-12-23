function o=br_joint_options()
%BR_JOINT_OPTIONS Optional label context and decision search for BalancedBR.
%   Set m.param{1}.joint=br_joint_options() on a BalancedBR pipeline.
%   The runner exposes this configuration as 'JointBR'. Disable either
%   stage with maxContext=0 or maxSets=0. Weights apply to exact match,
%   Hamming score, Macro-F1 and Micro-F1, in that order.
o=struct('maxContext',128,'ridge',10,'maxSets',64,...
    'betas',[.85 .75 .95],'bonuses',[0 .25 .5 1],...
    'weights',[1 1 2 4]);
end
