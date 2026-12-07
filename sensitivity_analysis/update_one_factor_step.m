function [O_new, comment_agent, O_gotocomment, climate_s, climate_m] = update_one_factor_step(A, O, m_curr, agent_id, Neibor_Num, epsilon, tau, mu, Im)
% Apply the opinion update and expression rule used in the original one-factor experiment.
    O_new = []; comment_agent = []; O_gotocomment = []; climate_s = []; climate_m = [];
    if nargin < 6 || isempty(epsilon); epsilon = 0.4; end
    if nargin < 7 || isempty(tau);     tau = 1.6; end
    if nargin < 8 || isempty(mu);      u = 0.5; else; u = mu; end
    if nargin < 9 || isempty(Im);      media_weight = 0.5; else; media_weight = Im; end
    agent_id = reshape(agent_id, 1, []);
    N = length(agent_id);
    if N == 0; O_new = O; return; end
    O_group_row = reshape(O(agent_id), 1, N);
    Means_row = zeros(1, N);
    for idx = 1:N
        id = agent_id(idx);
        neibors = find(A(id,:) == 1);
        if ~isempty(neibors)
            Means_row(idx) = mean(O(neibors));
        else
            Means_row(idx) = O_group_row(idx);
        end
    end
    epsilon = scalarize(epsilon);
    tau     = scalarize(tau);
    m_curr  = scalarize(m_curr);
    climate_s = ones(1, N) - abs(Means_row - O_group_row) / epsilon;
    climate_m = ones(1, N) - abs(m_curr - O_group_row) / tau;
    O_new = O;
    comment_agent = [];
    O_gotocomment = [];
    for idx = 1:N
        id = agent_id(idx);
        curr_O = O_group_row(idx);
        curr_Mean = Means_row(idx);
        if abs(curr_O - curr_Mean) < epsilon
            O_new(id) = u * curr_Mean + (1 - u) * m_curr;
        elseif abs(curr_O - m_curr) > tau
            O_new(id) = curr_O + 0.1 * sign(curr_O - m_curr);
        else
            O_new(id) = curr_O;
        end
        E_willingness = (1 - media_weight) * climate_s(idx) + media_weight * climate_m(idx);
        if E_willingness > 0
            comment_agent = [comment_agent, id];
            O_gotocomment = [O_gotocomment, O_new(id)];
        end
    end
    O_new(O_new > 1) = 1;
    O_new(O_new < -1) = -1;
    climate_s = reshape(climate_s, 1, []);
    climate_m = reshape(climate_m, 1, []);
end
function s = scalarize(x)
    if isscalar(x); s = x; else; s = x(1); end
end
