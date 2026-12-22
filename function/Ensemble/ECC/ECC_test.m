function [conf,time] = ECC_test(X,Y,Xt,model,method)
%ECC_TEST Average chain scores in the original Ntest-by-L label space.
%   A member casts a zero vote for each label absent from its training rows.
m=numel(model)/3;
chain=ecc_chain(method);
conf=zeros(size(Xt,1),size(Y,2));
time=cell(m+1,1); time{end}=0;
for i=1:m
    timer=tic;
    rows=model{i+m}; cols=model{i+2*m};
    Z=Y(rows,:); active=any(Z,1);
    if strcmpi(chain.base.name,'ridge')
        A=[]; % coefficients suffice for prediction
    else
        A=X(rows,cols);
    end
    member=chain;
    if isfield(chain.param{1},'th') && isfield(chain.param{1}.th,'param') ...
            && numel(chain.param{1}.th.param)==size(Y,2)
        member.param{1}.th.param=chain.param{1}.th.param(active);
    end
    Z=Z(:,active); T=Xt(:,cols);
    time{end}=time{end}+toc(timer);
    [scores,time{i}]=rCC_test(A,Z,T,model{i},member);
    if any(active), conf(:,active)=conf(:,active)+scores; end
end
conf=conf/m;
end
