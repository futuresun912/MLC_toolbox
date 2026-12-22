function p=evalPrecision(scoreMat,lblMat,k)
%EVALPRECISION Mean precision at each depth 1:k, clipped to label count.
r=mlc_rank_rows(scoreMat,lblMat,k);
p=r.precision;
end
