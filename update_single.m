%% unified_simulation.m
% 统一仿真入口：支持全连接/BA无标度/Facebook实证网络三种拓扑
% 使用方式：
%   1) 直接运行：默认使用全连接网络
%   2) 传参切换：unified_simulation('full')    % 全连接
%                 unified_simulation('BA')       % BA无标度网络
%                 unified_simulation('facebook') % Facebook实证网络

function unified_simulation(network_type)
    %% ========== 0. 参数设置 ==========
    if nargin < 1
        network_type = 'full';  % 默认全连接，方便测试
    end

    global tau epsilon u media_infect;
    tau = 1.6;                              % 排斥阈值（论文公式6/9）
    epsilon = 0.4;                          % 信任阈值（论文公式5/9）
    u = 0.5;                                % 聚合系数（论文公式9/10）
    media_infect = 0.5;                     % 媒体影响比重（论文公式7）
    
    T = 10000;                              % 最大步长
    People_Num = 1446;                      % 个体数量
    active_each_time = 72;                  % 每步更新个体数
    MAX_TURN = 1;                           % 实验轮次
    
    M_init = 0:0.1:1;                      % 媒体初始观点
    Comment_mix_infect = 0:0.01:1;          % 评论区关注度 s

    %% ========== 1. 网络生成（三种拓扑可选）==========
    switch lower(network_type)
        case 'full'
            % ----- 全连接网络（论文第3节理论分析用）-----
            fprintf('>>> 使用全连接网络\n');
            A = ones(People_Num) - eye(People_Num);
            Neibor_Num = (People_Num - 1) * ones(1, People_Num);
            
        case 'ba'
            % ----- BA无标度网络（论文4.3-4.5节对比用）-----
            fprintf('>>> 使用BA无标度网络\n');
            m0 = 3; m = 2;
            A = zeros(People_Num);
            for i = 1:m0
                for j = i+1:m0
                    A(i,j) = 1; A(j,i) = 1;
                end
            end
            for new_node = m0+1:People_Num
                node_degrees = sum(A(1:new_node-1, 1:new_node-1), 2);
                total_degree = sum(node_degrees);
                selected_nodes = [];
                while length(selected_nodes) < m
                    prob = node_degrees / total_degree;
                    candidate = randsample(1:new_node-1, 1, true, prob');
                    if ~ismember(candidate, selected_nodes)
                        selected_nodes = [selected_nodes, candidate];
                    end
                end
                for j = selected_nodes
                    A(new_node, j) = 1; A(j, new_node) = 1;
                end
            end
            Neibor_Num = sum(A == 1, 2)';
            
        case 'facebook'
            % ----- Facebook实证网络（论文4节核心结果用）-----
            fprintf('>>> 使用Facebook实证网络\n');
            if ~exist('truefacebooknet.mat', 'file')
                error('请将 Facebook 网络数据文件 "truefacebooknet.mat" 放置于当前目录下。\n' ...
                    + '数据来源：https://snap.stanford.edu/data/ego-Facebook.html');
            end
            load('truefacebooknet.mat');
            if size(A, 1) ~= People_Num
                error('Facebook网络节点数应为 %d，实际为 %d', People_Num, size(A, 1));
            end
            Neibor_Num = sum(A == 1, 2)';
            
        otherwise
            error('network_type 必须是 ''full'', ''BA'' 或 ''facebook''');
    end

    %% ========== 2. 数据预分配 ==========
    len_m = length(M_init);
    len_ci = length(Comment_mix_infect);
    
    m_overall       = zeros(T, MAX_TURN, len_m, len_ci);
    O_peace         = zeros(People_Num, MAX_TURN, len_m, len_ci);
    O_Comment_all   = zeros(People_Num, MAX_TURN, len_m, len_ci);
    
    Mean    = zeros(MAX_TURN, len_m, len_ci);
    Mean_c  = zeros(MAX_TURN, len_m, len_ci);
    Var     = zeros(MAX_TURN, len_m, len_ci);
    Var_c   = zeros(MAX_TURN, len_m, len_ci);
    Num     = zeros(MAX_TURN, len_m, len_ci);
    Num_c   = zeros(MAX_TURN, len_m, len_ci);
    Menber  = zeros(MAX_TURN, len_m, len_ci);
    Menber_c= zeros(MAX_TURN, len_m, len_ci);
    T_stable= ones(MAX_TURN, len_m, len_ci) * T;

    %% ========== 3. 仿真主循环（含进度打印）==========
    ttt = 0;
    TTT = MAX_TURN * len_m * len_ci;
    
    % ----- 进度条初始化 -----
    progress_bar_width = 50;        % 进度条字符宽度
    progress_interval = max(1, floor(TTT / 200));  % 每约200次更新一次显示（避免刷屏）
    t_start = tic;                  % 计时开始
    
    fprintf('\n');
    fprintf('╔══════════════════════════════════════════════════════╗\n');
    fprintf('║         观点极化仿真进度监视器                       ║\n');
    fprintf('╠══════════════════════════════════════════════════════╣\n');
    fprintf('║  网络类型: %-36s║\n', network_type);
    fprintf('║  媒体观点数: %d  |  评论区关注度数: %d            ║\n', len_m, len_ci);
    fprintf('║  总实验数: %-44d║\n', TTT);
    fprintf('╚══════════════════════════════════════════════════════╝\n\n');
    
    for turn = 1:MAX_TURN
        % 初始化异步更新队列
        updatemap = zeros(T, active_each_time);
        for i = 1:T
            updatemap(i,:) = randsample(1:People_Num, active_each_time);
        end
        
        O_turn = Init_Opinion(People_Num, 1);
        
        idx_m = 0;
        for m_init = M_init
            idx_m = idx_m + 1;
            idx_ci = 0;
            for comment_mix_infect = Comment_mix_infect
                idx_ci = idx_ci + 1;
                ttt = ttt + 1;
                
                % ========== 进度打印（关键修改点）==========
                if mod(ttt, progress_interval) == 0 || ttt == 1 || ttt == TTT
                    % 计算百分比
                    pct = ttt / TTT * 100;
                    
                    % 计算已用时间 & 估计剩余时间
                    elapsed = toc(t_start);
                    if ttt > 1
                        est_total = elapsed / (ttt / TTT);
                        remain = est_total - elapsed;
                    else
                        remain = Inf;
                    end
                    
                    % 格式化时间
                    elapsed_str = format_time(elapsed);
                    if isfinite(remain)
                        remain_str = format_time(remain);
                    else
                        remain_str = '--:--:--';
                    end
                    
                    % 生成文本进度条 [====>     ]
                    filled = floor(pct / 100 * progress_bar_width);
                    bar = [repmat('=', 1, filled), '>', repmat(' ', 1, progress_bar_width - filled - 1)];
                    if pct >= 99.9
                        bar = [repmat('=', 1, progress_bar_width)];
                    end
                    
                    % 当前参数信息
                    param_str = sprintf('m0=%.1f, s=%.2f', m_init, comment_mix_infect);
                    
                    % 清空行并打印（使用回车符覆盖同一行，但保留表头）
                    if ttt == 1
                        % 第一行先打印表头
                        fprintf('  %-6s | %-50s | %-6s | %-20s | %-10s | %-10s\n', ...
                            '进度', '进度条', '百分比', '当前参数', '已用时间', '预计剩余');
                        fprintf('  %-6s-+-%-50s-+-%-6s-+-%-20s-+-%-10s-+-%-10s\n', ...
                            '------', '--------------------------------------------------', '------', '--------------------', '----------', '----------');
                    end
                    
                    % 打印进度行（同一行更新使用回车，但为了可读性，每行新打印）
                    fprintf('  %5.1f%% | %s | %5.2f%% | %-20s | %-10s | %-10s\n', ...
                        pct, bar, pct, param_str, elapsed_str, remain_str);
                end
                % ========== 进度打印结束 ==========
                
                % 初始化状态
                O = O_turn;
                O_his = zeros(People_Num, T);
                O_his(:,1) = O;
                m = zeros(T, 1);
                m(1,1) = m_init;
                O_CommentSection = 2 * ones(People_Num, T);
                
                if epsilon > tau
                    continue;
                end
                
                % 时间步迭代
                for step = 1:(T-1)
                    [O, comment_agent, O_gotocomment, ~, ~] = ...
                        update_single(A, O, m(step,1), updatemap(step,:), Neibor_Num);
                    
                    O_CommentSection(:, step+1) = O_CommentSection(:, step);
                    O_CommentSection(comment_agent, step+1) = O_gotocomment;
                    
                    temp = O_CommentSection(:, step+1);
                    heat = People_Num - sum(temp == 2);
                    if heat > 0
                        temp(temp == 2) = 0;
                        comment_avg = sum(temp) / heat;
                    else
                        comment_avg = 0;
                    end
                    m(step+1, 1) = comment_mix_infect * comment_avg ...
                                 + (1 - comment_mix_infect) * m_init;
                    
                    O_his(:, step+1) = O;
                    if max(abs(O_his(:, step+1) - O_his(:, step))) < 1e-6
                        T_stable(turn, idx_m, idx_ci) = step + 1;
                        m(step+1:T, 1) = m(step+1, 1);
                        break;
                    end
                end
                
                % 数据记录
                m_overall(:, turn, idx_m, idx_ci) = m;
                O_peace(:, turn, idx_m, idx_ci) = O;
                O_Comment_all(:, turn, idx_m, idx_ci) = O_CommentSection(:, step+1);
                
                O_rounded = round(O, 4);
                Var(turn, idx_m, idx_ci)  = round(var(O_rounded), 4);
                Num(turn, idx_m, idx_ci)  = length(unique(O_rounded));
                Mean(turn, idx_m, idx_ci) = mean(O_rounded);
                Menber(turn, idx_m, idx_ci) = sum(abs(O_his(:, step+1))) / People_Num;
                
                comment_active = O_CommentSection(:, step+1) ~= 2;
                Num_c(turn, idx_m, idx_ci) = sum(comment_active);
                if Num_c(turn, idx_m, idx_ci) > 0
                    c_opinions = O_CommentSection(comment_active, step+1);
                    Mean_c(turn, idx_m, idx_ci)  = mean(c_opinions);
                    Var_c(turn, idx_m, idx_ci)   = round(var(c_opinions), 4);
                    Menber_c(turn, idx_m, idx_ci)= sum(abs(c_opinions)) / Num_c(turn, idx_m, idx_ci);
                end
            end
        end
    end
    
    % ----- 完成提示 -----
    elapsed_total = toc(t_start);
    fprintf('\n');
    fprintf('╔══════════════════════════════════════════════════════╗\n');
    fprintf('║  🎉 仿真完成！                                      ║\n');
    fprintf('║  网络类型: %-36s║\n', network_type);
    fprintf('║  总耗时: %-42s║\n', format_time(elapsed_total));
    fprintf('║  总实验数: %-40d║\n', TTT);
    fprintf('╚══════════════════════════════════════════════════════╝\n');

    %% ========== 4. 结果整理 ==========
    Z_Num       = reshape(Num, len_m, len_ci);
    Z_Num_c     = reshape(Num_c, len_m, len_ci);
    Z_Mean      = reshape(Mean, len_m, len_ci);
    Z_Mean_c    = reshape(Mean_c, len_m, len_ci);
    Z_Menber    = reshape(Menber, len_m, len_ci);
    Z_Menber_c  = reshape(Menber_c, len_m, len_ci);
    Z_Var       = reshape(Var, len_m, len_ci);
    Z_Var_c     = reshape(Var_c, len_m, len_ci);
    Z_Tstable   = reshape(T_stable, len_m, len_ci);
    Z_media_end = reshape(m_overall(end, 1, :, :), len_m, len_ci);
    
   %% ========== 5. 可视化（更贴近论文）==========

    % ----- 图A：热力图（对应论文章节4.1 / 图4）-----
    figure('Name', ['热力图-', network_type], 'Position', [100, 100, 600, 500]);
    imagesc(Comment_mix_infect, M_init, Z_Var);
    colorbar; 
    xlabel('评论区关注度 s');
    ylabel('媒体初始观点 m_0');
    title('群体极化程度（观点方差）');
    set(gca, 'YDir', 'normal');
    colormap(jet);
    
    % ----- 图B：三种典型媒体下的极化/极端曲线（对应图5/8/11）-----
    figure('Name', ['典型场景-', network_type], 'Position', [100, 100, 900, 300]);
    
    % 找到 m0=0, m0=0.4, m0=0.8 对应的行索引
    [~, idx_neutral] = min(abs(M_init - 0));      % 中立媒体  m=0
    [~, idx_moderate] = min(abs(M_init - 0.4));   % 温和媒体  m=0.4
    [~, idx_extreme] = min(abs(M_init - 0.8));    % 极端媒体  m=0.8
    
    subplot(1,3,1);
    plot(Comment_mix_infect, squeeze(Z_Var_c(idx_neutral, :)), 'b-', 'LineWidth', 1.5); hold on;
    plot(Comment_mix_infect, squeeze(Z_Menber_c(idx_neutral, :)), 'r--', 'LineWidth', 1.5);
    xlabel('评论区关注度 s'); ylabel('指标值');
    title(sprintf('中立媒体 m_0=%.1f', M_init(idx_neutral)));
    legend('极化程度(方差)', '极端程度(|观点|均值)', 'Location', 'best');
    grid on;
    
    subplot(1,3,2);
    plot(Comment_mix_infect, squeeze(Z_Var_c(idx_moderate, :)), 'b-', 'LineWidth', 1.5); hold on;
    plot(Comment_mix_infect, squeeze(Z_Menber_c(idx_moderate, :)), 'r--', 'LineWidth', 1.5);
    xlabel('评论区关注度 s'); ylabel('指标值');
    title(sprintf('温和媒体 m_0=%.1f', M_init(idx_moderate)));
    legend('极化程度(方差)', '极端程度(|观点|均值)', 'Location', 'best');
    grid on;
    
    subplot(1,3,3);
    plot(Comment_mix_infect, squeeze(Z_Var_c(idx_extreme, :)), 'b-', 'LineWidth', 1.5); hold on;
    plot(Comment_mix_infect, squeeze(Z_Menber_c(idx_extreme, :)), 'r--', 'LineWidth', 1.5);
    xlabel('评论区关注度 s'); ylabel('指标值');
    title(sprintf('极端媒体 m_0=%.1f', M_init(idx_extreme)));
    legend('极化程度(方差)', '极端程度(|观点|均值)', 'Location', 'best');
    grid on;
    
    sgtitle(['典型媒体场景对比（', network_type, '网络）']);
    
    % ----- 图C：极端媒体下转折点两侧的观点分布（对应图13/14）-----
    if any(abs(M_init - 0.8) < 0.01)
        figure('Name', ['观点分布对比-', network_type], 'Position', [100, 100, 800, 400]);
        % 取 s=0.46 和 s=0.47 两个转折点附近的值
        [~, s_before] = min(abs(Comment_mix_infect - 0.46));
        [~, s_after]  = min(abs(Comment_mix_infect - 0.47));
        
        subplot(1,2,1);
        histogram(O_peace(:, 1, idx_extreme, s_before), 'Normalization', 'pdf', 'FaceColor', [0.2, 0.6, 0.8]);
        xlabel('观点值'); ylabel('概率密度');
        title(sprintf('转折点前 (s=%.2f)', Comment_mix_infect(s_before)));
        xlim([-1, 1]);
        
        subplot(1,2,2);
        histogram(O_peace(:, 1, idx_extreme, s_after), 'Normalization', 'pdf', 'FaceColor', [0.8, 0.3, 0.3]);
        xlabel('观点值'); ylabel('概率密度');
        title(sprintf('转折点后 (s=%.2f)', Comment_mix_infect(s_after)));
        xlim([-1, 1]);
        
        sgtitle(sprintf('极端媒体(m_0=%.1f)转折点前后观点分布对比', M_init(idx_extreme)));
    end

    %% ========== 6. 保存结果 ==========
    save(['results_', network_type, '.mat'], ...
        'Z_Var', 'Z_Menber', 'Z_Var_c', 'Z_Menber_c', ...
        'Z_Mean', 'Z_Mean_c', 'Z_Num', 'Z_Num_c', ...
        'Z_Tstable', 'Z_media_end', ...
        'M_init', 'Comment_mix_infect', 'network_type');
    
    fprintf('>>> 结果已保存至 results_%s.mat\n', network_type);
    fprintf('>>> job done!\n');
end

%% ========== 辅助函数：格式化时间 ==========
function str = format_time(seconds)
    % 将秒数格式化为 HH:MM:SS 或 MM:SS
    hours = floor(seconds / 3600);
    minutes = floor(mod(seconds, 3600) / 60);
    secs = floor(mod(seconds, 60));
    
    if hours > 0
        str = sprintf('%d:%02d:%02d', hours, minutes, secs);
    else
        str = sprintf('%d:%02d', minutes, secs);
    end
end
