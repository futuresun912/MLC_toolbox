function [decisions,scores]=br_decisions(model,scores)
%BR_DECISIONS Respect constant labels and the training nonempty constraint.
scores(~model.active,:)=0; scores(model.constantOne,:)=1;
decisions=bsxfun(@ge,scores,model.threshold);
if model.nonempty
    labels=find(model.active);
    empty=find(~any(decisions,1));
    if ~isempty(empty)
        % Never choose a label that was absent throughout training.
        [~,j]=max(scores(labels,empty),[],1);
        decisions(sub2ind(size(decisions),reshape(labels(j),1,[]),reshape(empty,1,[])))=true;
    end
end
end
