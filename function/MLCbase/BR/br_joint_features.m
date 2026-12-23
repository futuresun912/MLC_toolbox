function F=br_joint_features(Z,columns)
%BR_JOINT_FEATURES Keep a linear term and one hinge per context label.
S=Z(columns,:);
F=[S;max(0,S-.2)];
end
