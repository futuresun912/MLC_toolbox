function [conf,time] = BR_test(X,Y,Xt,model,method)
%BR_TEST Score every label in original order. Scores are Nt-by-L.
L=numel(model);
time=repmat({0},L+1,1);
if L==0, conf=zeros(size(Xt,1),0); return; end
if strcmpi(method.base.name,'ridge')
    timer=tic;
    conf=ridge_test([],[],Xt,[model{:}],method);
    time{end}=toc(timer);
    return
elseif strcmpi(method.base.name,'knn')
    % Every label uses the same k neighbors.
    timer=tic;
    conf=knn_test(X,Y,Xt,[],method);
    time{end}=toc(timer);
    return
end
conf=zeros(size(Xt,1),L);
for j=1:L
    timer=tic;
    conf(:,j)=feval([method.base.name '_test'],X,Y(:,j),Xt,model{j},method);
    time{j}=toc(timer);
end
end
