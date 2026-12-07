function [O,comment_agent,O_gotocomment,climate_s,climate_m] = update_single(A,O,m,agent_id,Neibor_Num_all)
% Update selected opinions and return comments posted under the two opinion climates.
    global epsilon
    global tau
    global media_infect
    O_group = O(agent_id,1);
    O_grouped = repmat(O,1,numel(agent_id));
    d =(A(:,agent_id) == 1);
    O_grouped(~d ) = 0;
    Sums = sum(O_grouped);
    Neibor_Num = Neibor_Num_all(1,agent_id);
    Neibor_Num =  sum(O_grouped~=0);
    Means = Sums./Neibor_Num;
    climate_s = ones(1,length(agent_id)) - abs(Means-O_group')/epsilon;
    climate_m = ones(1,length(agent_id)) - abs(m-O_group)'/tau;
    climate = climate_m+climate_s;
    O_grouped(~d ) = 10;
    O_grouped_distance = O_grouped - O_group';
    support = (abs(O_grouped_distance)<=epsilon);
    O_support = O_grouped;
    O_support(~support) = 0;
    support_avg = sum(O_support)./sum(support);
    against_pos = (O_grouped_distance>=tau & abs(O_grouped_distance)<=2);
    O_against = O_grouped;
    O_against(~against_pos) = 0;
    against_pos_avg = sum(O_against)./sum(against_pos);
    against_neg = (O_grouped_distance<=-tau & abs(O_grouped_distance)>=-2);
    O_against = O_grouped;
    O_against(~against_neg) = 0;
    against_neg_avg = sum(O_against)./sum(against_neg);
    O_group_changeByMedia = media_infect * SJBO(m*ones(length(agent_id),1),O_group);
    O_group_changeByNeibor_support  = sum(support)'.*SJBO(support_avg',O_group);
    O_group_changeByNeibor_hate_pos = sum(against_pos)'.*SJBO(against_pos_avg',O_group);
    O_group_changeByNeibor_hate_neg = sum(against_neg)'.*SJBO(against_neg_avg',O_group);
    O_group_changeByNeibor_support(isnan(O_group_changeByNeibor_support)) = 0;
    O_group_changeByNeibor_hate_pos(isnan(O_group_changeByNeibor_hate_pos)) = 0;
    O_group_changeByNeibor_hate_neg(isnan(O_group_changeByNeibor_hate_neg)) = 0;
    Neibor_hasaffect = sum(against_pos)+sum(support)+sum(against_neg);
    O_group_changeByNeibor = (1-media_infect) * ( O_group_changeByNeibor_support + O_group_changeByNeibor_hate_pos + O_group_changeByNeibor_hate_neg) ./ Neibor_hasaffect';
    O_group_changeByNeibor(isnan(O_group_changeByNeibor)) = 0;
    O_group_new = O_group + O_group_changeByMedia + O_group_changeByNeibor;
    O_group_new(O_group_new>1)=1;
    O_group_new(O_group_new<-1)=-1;
    O(agent_id,1)=O_group_new;
    flag = zeros(1,length(agent_id));
    flag(climate>=0) = 1;
    comment_agent = agent_id(flag==1);
    O_gotocomment = O_group((flag==1),1);
    if sum(isnan(O))~= 0
        O
    end
end
function O = SJBO(O_other,O_self)
    global u
    global epsilon
    global tau
    delta = O_other-O_self;
    ABSdelta = abs(delta);
    flag = zeros(1,length(O_self));
    temp = (ABSdelta < epsilon);
    flag(temp) = 1;
    temp = (ABSdelta > tau);
    flag(temp) = -1*(1-abs(O_self(temp)));
    O = u * delta.*flag';
end
