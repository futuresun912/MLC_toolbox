function counts=br_cut_counts(counts,z,truth)
%BR_CUT_COUNTS Stream L-by-N leave-one-response-out blocks into label bins.
%   Do not allocate an N-by-L-by-threshold tensor. Keep only scores
%   reaching the smallest candidate cutoff, especially for rare labels.
L=size(z,1);
if isempty(counts)
    grid=.05:.01:.65;
    a=zeros(L,numel(grid));
    counts=struct('grid',grid,'tp',a,'predicted',a);
end
ix=find(z>=counts.grid(1));
if isempty(ix), return; end
[~,bin]=histc(z(ix),[counts.grid Inf]); %#ok<HISTC>
key=mod(ix(:)-1,L)+1+L*(bin(:)-1);
sz=size(counts.tp);
counts.predicted=counts.predicted+reshape(accumarray(key,1,[prod(sz) 1]),sz);
positive=key(logical(truth(ix)));
if ~isempty(positive)
    counts.tp=counts.tp+reshape(accumarray(positive(:),1,[prod(sz) 1]),sz);
end
end
