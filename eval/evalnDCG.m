function nDCG=evalnDCG(scoreMat,lblMat,k)
%EVALNDCG Mean normalized DCG at each depth 1:k, clipped to label count.
r=mlc_rank_rows(scoreMat,lblMat,k);
nDCG=r.ndcg;
end
