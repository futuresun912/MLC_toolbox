function [conf,time,pred]=OPLS_test(X,Y,Xt,model,method)
%OPLS_TEST Apply the original training mean to both feature matrices.
timer=tic;
U=model{2}; offset=full(mean(X,1))*U;
Z=bsxfun(@minus,double(X)*U,offset);
T=bsxfun(@minus,double(Xt)*U,offset);
time=cell(2,1); time{2}=toc(timer);
if nargout<3
    [conf,time{1}]=MLC_test(Z,Y,T,model{1},Popmethod(method));
else
    [conf,time{1},pred]=MLC_test(Z,Y,T,model{1},Popmethod(method));
end
end
