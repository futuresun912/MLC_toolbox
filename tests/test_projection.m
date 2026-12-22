function test_projection()
%TEST_PROJECTION Check subspaces and supervised normalization independently.
root=fileparts(fileparts(mfilename('fullpath')));
old=path; state=rng;
restore=onCleanup(@()reset_session(old,state)); %#ok<NASGU>
addpath(fullfile(root,'function','util'));
rng(459,'twister');
for shape={[45 9],[12 27]}
    n=shape{1}(1); d=shape{1}(2); k=3;
    X=randn(n,d); X(:,2)=X(:,3); Y=double(rand(n,6)<.4);
    C=bsxfun(@minus,X,mean(X,1)); F=C'*bsxfun(@minus,Y,mean(Y,1));
    G=C'*C+.8*eye(d);
    [V,D]=eig(F*F',G); [~,ix]=sort(diag(D),'descend');
    V=orth(V(:,ix(1:k)));
    [~,~,P]=svd(C,'econ'); P=P(:,1:k);
    for sparseCase=[false true]
        if sparseCase, X=sparse(X); Y=sparse(Y); end
        [Z,U]=mlct_projection(X,Y,struct('dim',k,'gamma',.8),true);
        assert(norm(U'*G*U-eye(k),'fro')<1e-9);
        assert(norm(U-V*(V'*U),'fro')<1e-9 && norm(Z-C*U,'fro')<1e-9);
        [Z,U]=mlct_projection(X,Y,struct('dim','numL*0.5'),false);
        assert(isequal(size(U),[d k]),'PCA dimension %d instead of %d.',size(U,2),k);
        err=norm(U-P*(P'*U),'fro'); residual=norm(Z-C*U,'fro');
        assert(err<1e-9 && residual<1e-9, ...
            'PCA %d x %d, sparse %d, subspace %.3g, projection %.3g',n,d,sparseCase,err,residual);
        assert(norm(U'*U-eye(k),'fro')<1e-9);
        [Z,U]=mlct_projection(X,Y,struct('dim',k,'gamma',0),true);
        assert(norm(Z'*Z-eye(k),'fro')<1e-8 && norm(Z-C*U,'fro')<1e-9);
    end
end
% A parsed expression must select exactly the same space as its value.
expr={'numL / 2','numL - 3','numL*.5','numN/4','numF/9','numL+1','numL'};
counts=[3 3 3 3 3 7 6];
for j=1:numel(expr)
    [~,U]=mlct_projection(X,Y,struct('dim',expr{j}),false);
    assert(size(U,2)==counts(j));
end
for flag=[false true]
    [z,u]=mlct_projection(ones(9,4),ones(9,3),struct('dim',9),flag);
    assert(~nnz(z) && ~nnz(u));
    [z,u]=mlct_projection(speye(15,40000),eye(15),struct('dim',3),flag);
    assert(isequal(size(z),[15 3]) && isequal(size(u),[40000 3]));
end
failed=false;
try
    mlct_projection(X,Y,struct('dim','numF; error(''unsafe'')'),false);
catch err
    failed=strcmp(err.identifier,'MLCT:Dimension');
end
assert(failed);
fprintf('PASS PCA and OPLS primal, dual, rank-deficient and sparse projections.\n');
end

function reset_session(old,state)
path(old); rng(state);
end
