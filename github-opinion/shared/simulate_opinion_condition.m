function result = simulate_opinion_condition(A, initial, schedule, p, recordTrace)
% Simulate one condition and return final opinions, comments, and optional time series.
global epsilon tau u media_infect
epsilon=p.epsilon; tau=p.tau; u=p.mu; media_infect=p.mediaWeight;
neighbors=sum(A==1,1);
O=initial; C=2*ones(size(O)); m=p.mediaStance;
T=size(schedule,1)+1;
if recordTrace
    trace=nan(T,6);
    trace(1,:)=[var(O),mean(abs(O)),NaN,NaN,m,NaN];
else
    trace=[];
end
stopStep=T;
for t=1:T-1
    before=O;
    active=double(schedule(t,:));
    if p.useOneFactorRule
        [O,ids,posted,~,mediaScore]=update_one_factor_step(A,O,m,active,neighbors, ...
            p.epsilon,p.tau,p.mu,p.mediaWeight);
    else
        [O,ids,posted,~,mediaScore]=update_single(A,O,m,active,neighbors);
    end
    C(ids)=posted;
    visible=C~=2;
    if any(visible)
        m=(1-p.attention)*p.mediaStance+p.attention*mean(C(visible));
    else
        m=p.mediaStance;
    end
    if recordTrace
        trace(t+1,:)=[var(O),mean(abs(O)),var(C(visible)),mean(abs(C(visible))),m,mean(mediaScore)];
    end
    if max(abs(O-before))<p.tolerance
        stopStep=t+1;
        break;
    end
end
if recordTrace && stopStep<T
    trace(stopStep+1:end,:)=repmat(trace(stopStep,:),T-stopStep,1);
end
visible=C~=2;
result=struct('groupP',var(O),'groupD',mean(abs(O)), ...
    'commentP',var(C(visible)),'commentD',mean(abs(C(visible))), ...
    'paperGroupP',round(var(round(O,4)),4),'paperCommentP',round(var(C(visible)),4), ...
    'mediaClimate',m,'meanOpinion',mean(O),'commentCount',nnz(visible), ...
    'opinions',O,'comments',C,'stopStep',stopStep,'trace',trace);
end
