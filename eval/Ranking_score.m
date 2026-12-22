function value=Ranking_score(Outputs,test_target)
%RANKING_SCORE Fraction of strictly ordered positive-negative pairs.
%   Inputs are L-by-N. See mlc_rank_rows for ties and degenerate cases.
r=mlc_rank_rows(Outputs',test_target');
value=r.rank;
end
