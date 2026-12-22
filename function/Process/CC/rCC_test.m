function [conf,time] = rCC_test(X,Y,Xt,model,method)
%RCC_TEST Use the previous score, or its thresholded decision if requested.
%   Scores are returned in the original label order, not the chain order.
timer=tic;
order=model{end}; L=numel(order);
time=repmat({0},L+1,1);
if L==0, conf=zeros(size(Xt,1),0); return; end
hard=isfield(method,'param') && ~isempty(method.param) && isfield(method.param{1},'th');
ridge=strcmpi(method.base.name,'ridge');
if ridge
    % Keep support for previously saved, variable-length model cells.
    root=order(1);
    model{root}=[model{root};0];
    W=[model{1:L}];
    conf=ridge_test([],[],Xt,W(1:end-1,:),method);
    parent=W(end,:);
else
    conf=zeros(size(Xt,1),L);
end
for k=1:L
    j=order(k);
    if ridge
        if k>1, conf(:,j)=conf(:,j)+previous*parent(j); end
    else
        A=X; T=Xt;
        if k>1
            A=[X Y(:,order(k-1))]; T=[Xt previous];
        end
        conf(:,j)=feval([method.base.name '_test'],A,Y(:,j),T,model{j},method);
    end
    if k<L
        previous=conf(:,j);
        if hard
            th=method.param{1}.th;
            if isfield(th,'param') && numel(th.param)==L
                th.param=th.param(j);
            end
            if isempty(Y)
                previous=Thresholding(previous,th);
            else
                previous=Thresholding(previous,th,Y(:,j));
            end
        end
    end
end
time{end}=toc(timer);
end
