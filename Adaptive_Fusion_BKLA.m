% ===================== 自适应多策略融合离散KLA核心函数 =====================
% 输入参数：
%   CostFunction - 目标函数（特征选择的适应度函数）
%   nVar - 特征维度
%   VarMin/VarMax - 连续值边界（0/1）
%   nPop - 种群规模
%   MaxIt - 最大迭代次数
%   Nf - KLA算法参数（邻居数）
% 输出参数：
%   BestSol - 最优解（二进制）
%   BestCost - 最优适应度值
%   search_history - 迭代历史（用于绘制收敛曲线）
function [BestSol, BestCost, search_history] = Adaptive_Fusion_BKLA(CostFunction, nVar, VarMin, VarMax, nPop, MaxIt, Nf)
    % 初始化参数
    ebs = realmin;          % 防止除零的极小值
    BestSol.Cost = inf;     % 最优适应度（初始无穷大）
    BestSol.Position = zeros(1, nVar); % 最优解位置（二进制）
    TT = -inf;              % 最差适应度
    
    % 初始化迭代历史记录
    search_history = zeros(MaxIt, nVar);
    
    % 1. 初始化连续种群（KLA原始种群为连续值）
    pop_cont = initialization(nPop, nVar, VarMax, VarMin);
    
    % 2. 初始离散化（迭代前期默认用Atan策略，保证全局探索）
    pop_bin = zeros(size(pop_cont));
    for i = 1:nPop
        pop_bin(i, :) = binary_convert_multi(pop_cont(i, :), 'atan'); % 初始用Atan
        pop_bin(i, :) = check_empty(pop_bin(i, :)); % 防止全0特征
    end
    
    % 3. 计算初始适应度
    pop_cost = zeros(nPop, 1);
    for i = 1:nPop
        pop_cost(i) = CostFunction(pop_bin(i,:));
        % 更新全局最优解
        if pop_cost(i) <= BestSol.Cost
            BestSol.Position = pop_bin(i, :);
            BestSol.Cost = pop_cost(i);
        end
        % 更新最差适应度
        if pop_cost(i) > TT
            TT = pop_cost(i);
        end
    end
    
    % 初始化最优适应度历史
    BestCost = zeros(MaxIt, 1);
    BestCost(1:nPop) = BestSol.Cost;
    search_history(1:nPop, :) = repmat(BestSol.Position, nPop, 1);
    
    % 4. 自适应策略参数设置
    it = nPop;                                  % 当前迭代次数
    switch_threshold = 0.6 * MaxIt;             % 策略切换阈值（60%迭代为分界）
    explore_strategies = {'atan', 'tanh'};      % 探索阶段策略（全局搜索）
    exploit_strategies = {'sigmoid', 'linear'}; % 利用阶段策略（局部收敛）
    
    % 5. 核心迭代优化
    while it < MaxIt
        newpop_cont = pop_cont;  % 新种群连续值
        newpop_bin = pop_bin;    % 新种群二进制值
        newpop_cost = pop_cost;  % 新种群适应度
        
        for i = 1:nPop
            % 5.1 KLA核心更新（节点电压调整）
            % 随机选择3个不同的邻居个体
            A = randperm(nPop);
            A(A == i) = [];
            a = A(1);
            b = A(2);
            jj = A(3);
            
            % KLA电压更新公式（原始逻辑不变）
            q = ((pop_cost(i) - pop_cost(jj)) + ebs) / (abs(pop_cost(i) - pop_cost(jj)) + ebs);
            Q = (pop_cost(i) - pop_cost(a)) / (abs(pop_cost(i) - pop_cost(a)) + ebs);
            Q2 = (pop_cost(i) - pop_cost(b)) / (abs(pop_cost(i) - pop_cost(b)) + ebs);
            
            q1 = (pop_cost(jj) / pop_cost(i))^(2 * rand);
            Q1 = (pop_cost(a) / pop_cost(i))^(2 * rand);
            Q21 = (pop_cost(b) / pop_cost(i))^(2 * rand);
            
            S1 = q1 * q * rand(1, nVar) .* (pop_cont(jj, :) - pop_cont(i, :));
            S2 = Q * Q1 * rand(1, nVar) .* (pop_cont(a, :) - pop_cont(i, :));
            S3 = Q2 * Q21 * rand(1, nVar) .* (pop_cont(b, :) - pop_cont(i, :));
            S = (rand + rand) * S1 + (rand + rand) * S2 + (rand + rand) * S3;
            
            % 更新连续值并做边界检查
            new_cont_pos = pop_cont(i, :) + S;
            new_cont_pos = boundaryCheck(new_cont_pos, VarMin, VarMax);
            
            % 5.2 自适应策略切换（核心创新）
            if it < switch_threshold
                % 迭代前期（<60%）：随机选择探索策略（Atan/Tanh）
                strategy = explore_strategies{randi(length(explore_strategies))};
            else
                % 迭代后期（≥60%）：随机选择利用策略（Sigmoid/Linear）
                strategy = exploit_strategies{randi(length(exploit_strategies))};
            end
            
            % 5.3 根据选定策略离散化
            new_bin_pos = binary_convert_multi(new_cont_pos, strategy);
            new_bin_pos = check_empty(new_bin_pos); % 防止全0特征
            
            % 5.4 计算新解适应度并更新
            new_cost = CostFunction(new_bin_pos);
            it = it + 1;
            
            % 贪婪更新：新解更优则替换
            if new_cost <= pop_cost(i)
                newpop_cont(i, :) = new_cont_pos;
                newpop_bin(i, :) = new_bin_pos;
                newpop_cost(i) = new_cost;
                
                % 更新全局最优解
                if new_cost <= BestSol.Cost
                    BestSol.Position = new_bin_pos;
                    BestSol.Cost = new_cost;
                end
            end
            
            % 记录迭代历史
            if it <= MaxIt
                BestCost(it) = BestSol.Cost;
                search_history(it, :) = BestSol.Position;
            end
            
            % 打印迭代信息（可选）
            if mod(it, nPop) == 0
                disp(['Adaptive-Fusion BKLA Iteration ' num2str(it/nPop) ...
                    ' (FEs=' num2str(it) '): Best Cost = ' num2str(BestSol.Cost)]);
            end
            
            % 迭代终止
            if it >= MaxIt
                break;
            end
        end
        
        % 更新种群
        pop_cont = newpop_cont;
        pop_bin = newpop_bin;
        pop_cost = newpop_cost;
    end
    
    % 裁剪迭代历史（移除未用到的行）
    BestCost = BestCost(1:it);
    search_history = search_history(1:it, :);
end

% ===================== 配套辅助函数 =====================
% 1. 多策略二进制转换（支持Atan/Tanh/Sigmoid/Linear）
function x_bin = binary_convert_multi(x_cont, discrete_type)
    if iscolumn(x_cont)
        x_cont = x_cont'; % 转为行向量
    end
    x_bin = zeros(size(x_cont));
    
    switch lower(discrete_type)
        case 'atan'
            % Atan策略：平衡探索与利用
            T_deltaX = 0.64 * abs(atan(x_cont));
            for j = 1:length(x_cont)
                x_bin(j) = rand < T_deltaX(j);
            end
        case 'tanh'
            % Tanh策略：边界响应灵敏
            tanh_val = tanh(x_cont);
            prob = (tanh_val + 1) / 2; % 归一化到[0,1]
            for j = 1:length(x_cont)
                x_bin(j) = rand < prob(j);
            end
        case 'sigmoid'
            % Sigmoid策略：梯度平滑，局部收敛好
            sig = 1 ./ (1 + exp(-x_cont));
            for j = 1:length(x_cont)
                x_bin(j) = rand < sig(j);
            end
        case 'linear'
            % Linear策略：计算高效，适合大规模数据
            min_val = min(x_cont);
            max_val = max(x_cont);
            if max_val - min_val < eps
                norm_val = 0.5 * ones(size(x_cont));
            else
                norm_val = (x_cont - min_val) / (max_val - min_val);
            end
            for j = 1:length(x_cont)
                x_bin(j) = rand < norm_val(j);
            end
        otherwise
            warning('未知离散化类型，默认使用Atan');
            x_bin = binary_convert_multi(x_cont, 'atan');
    end
end

% 2. 检查空二进制向量（防止全0特征）
function x_bin = check_empty(x_bin)
    if sum(x_bin) == 0
        x_bin(randi(length(x_bin))) = 1; % 随机选1个特征为1
    end
end

% 3. 边界检查（保证连续值在[VarMin, VarMax]内）
function X = boundaryCheck(X, lb, ub)
    if isvector(X) && ~ismatrix(X)
        X = X(:)';
    end
    FU = X > ub;
    FL = X < lb;
    X = X .* (~(FU + FL)) + ub .* FU + lb .* FL;
end

% 4. 种群初始化（生成连续值种群）
function X = initialization(SearchAgents_no, dim, ub, lb)
    if size(ub, 2) == 1
        X = rand(SearchAgents_no, dim) * (ub - lb) + lb;
    else
        for i = 1:dim
            X(:, i) = rand(SearchAgents_no, 1) * (ub(i) - lb(i)) + lb(i);
        end
    end
end

