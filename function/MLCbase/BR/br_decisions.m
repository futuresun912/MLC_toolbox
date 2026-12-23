function [decisions,scores]=br_decisions(model,scores)
%BR_DECISIONS Respect constant labels and the training nonempty constraint.
if isfield(model,'context')
    c=model.context;
    scores=scores+bsxfun(@plus,c.weights*br_joint_features(scores,c.columns),c.bias);
end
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
if isfield(model,'relaxedThreshold')
    % Keep nonempty fallbacks and the original margins for set decoding.
    decisions=decisions | bsxfun(@ge,scores,model.relaxedThreshold);
end
if isfield(model,'sets')
    decisions=br_set_decode(scores,model.threshold,decisions,model.sets,model.decision.bonus);
end
end
