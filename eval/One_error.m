function value=One_error(Outputs,test_target)
%ONE_ERROR One minus top-1 precision.
%   Inputs are L-by-N. See mlc_rank_rows for ties and degenerate cases.
r=mlc_rank_rows(Outputs',test_target');
value=r.one;
end
