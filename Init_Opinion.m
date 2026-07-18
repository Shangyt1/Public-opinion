%S is the matrix of opinion
%n_agent is the number of agent & K is the dimension of the opinion
function O = Init_Opinion( n_agent , K )

O = rand(n_agent ,  K)*2-1 ;
end

