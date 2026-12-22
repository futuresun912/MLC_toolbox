function value=Average_precision(Outputs,test_target)
%AVERAGE_PRECISION Average precision.
%   Inputs are L-by-N. See mlc_rank_rows for ties and degenerate cases.
r=mlc_rank_rows(Outputs',test_target');
value=r.pre;
end
