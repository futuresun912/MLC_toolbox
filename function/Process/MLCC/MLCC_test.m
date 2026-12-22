function [conf,time]=MLCC_test(X,Y,Xt,model,method)
%MLCC_TEST Score label groups with the preceding group's predicted values.
order=model{end-1}; assign=model{end}; k=numel(order);
conf=zeros(size(Xt,1),numel(assign));
time=cell(k+1,1); time{end}=0;
next=Popmethod(method);
for j=1:k
    A=X; T=Xt;
    if j>1
        A=[X Y(:,previous)];
        T=[Xt values];
    end
    labels=assign==order(j);
    Z=Y(:,labels);
    [values,time{j}]=feval([next.name{1} '_test'],A,Z,T,model{j},next);
    conf(:,labels)=values;
    if j<k && isfield(method.param{1},'th')
        th=method.param{1}.th;
        if isfield(th,'param') && numel(th.param)==numel(labels)
            th.param=th.param(labels);
        end
        values=Thresholding(values,th,Z);
    end
    previous=labels;
end
end
