function O = Init_Opinion(nAgents, nDimensions)
% Draw independent initial opinions uniformly from [-1,1].
O = 2*rand(nAgents,nDimensions)-1;
end
