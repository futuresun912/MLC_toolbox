function value=coverage(Outputs,test_target)
%COVERAGE Zero-based coverage.
%   Inputs are L-by-N. See mlc_rank_rows for ties and degenerate cases.
r=mlc_rank_rows(Outputs',test_target');
value=r.cov;
end
