function y=mlc_eval_labels(a)
%MLC_EVAL_LABELS Accept binary or signed labels without densifying zeros.
validateattributes(a,{'numeric','logical'},{'2d','nonempty','real'});
if islogical(a)
    y=a;
    return
end
y=a==1;
if nnz(a)~=nnz(y) && (nnz(a)~=numel(a) || nnz(a==-1)+nnz(y)~=numel(a))
    error('MLC:EvalLabel','Expected either 0/1 or -1/+1 labels.');
end
end
