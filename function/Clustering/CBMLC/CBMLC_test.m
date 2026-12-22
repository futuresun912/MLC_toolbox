function [conf,time]=CBMLC_test(X,Y,Xt,model,method)
%CBMLC_TEST Route query rows by nearest training centroid in bounded blocks.
timer=tic;
assign=model{end-1}; C=model{end}; k=size(C,1);
time=repmat({0},k+1,1);
n=size(Xt,1); conf=zeros(n,size(Y,2)); nearest=zeros(n,1);
norms=full(sum(C.^2,2))';
step=max(1,floor(2^20/k));
for first=1:step:n
    rows=first:min(first+step-1,n);
    [~,nearest(rows)]=min(bsxfun(@minus,norms,2*(double(Xt(rows,:))*C')),[],2);
end
time{end}=toc(timer);
next=Popmethod(method);
for j=1:k
    q=nearest==j;
    if ~any(q), continue; end
    rows=assign==j; Z=Y(rows,:); active=any(Z,1);
    if ~any(active), continue; end
    local=next;
    if isfield(next.param{1},'th') && isfield(next.param{1}.th,'param') && ...
            numel(next.param{1}.th.param)==size(Y,2)
        local.param{1}.th.param=next.param{1}.th.param(active);
    end
    [scores,time{j}]=feval([local.name{1} '_test'],X(rows,:),Z(:,active),Xt(q,:),model{j},local);
    conf(q,active)=scores;
end
end
