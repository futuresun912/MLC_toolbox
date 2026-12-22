function chain=ecc_chain(method)
%ECC_CHAIN Forward optional chain parameters identically at train and test.
if numel(method.name)>1 && ~strcmpi(method.name{2},'rCC')
    error('MLC:ECCChain','ECC requires rCC as its next method.');
end
chain=method;
chain.name={'rCC'};
if numel(method.param)>1
    chain.param=method.param(2);
else
    chain.param={''};
end
end
