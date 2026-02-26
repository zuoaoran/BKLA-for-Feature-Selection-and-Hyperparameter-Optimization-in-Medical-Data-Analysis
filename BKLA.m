function [BestSol, BestCost, search_history] = BKLA(CostFunction, nVar, VarMin, VarMax, nPop, MaxIt, Nf)
    
    % 初始化参数
    ebs = realmin;
    BestSol.Cost = inf;
    BestSol.Position = zeros(1, nVar);  % 最优二进制解（0/1）
    TT = -inf;
    
    % 初始化搜索历史（存储每次评价的最优解）
    search_history = zeros(MaxIt, nVar);
    
    % 初始化连续值种群（0-1边界）
    pop_cont = initialization(nPop, nVar, VarMax, VarMin);  % 使用BAOO的初始化函数
    % 连续值→二进制转换（采用BAOO的转换方法）
    pop_bin = binary_convert(pop_cont);
    % 检查空解（避免全0向量，确保至少选1个特征）
    for i = 1:nPop
        pop_bin(i, :) = check_empty(pop_bin(i, :));
    end
    
    % 计算初始种群适应度
    pop_cost = zeros(nPop, 1);
    for i = 1:nPop
        pop_cost(i) = CostFunction(pop_bin(i,:));
        % 更新全局最优解
        if pop_cost(i) <= BestSol.Cost
            BestSol.Position = pop_bin(i, :);
            BestSol.Cost = pop_cost(i);
        end
        if pop_cost(i) > TT
            TT = pop_cost(i);
        end
    end
    
    % 初始化收敛曲线
    BestCost = zeros(MaxIt, 1);
    BestCost(1:nPop) = BestSol.Cost;
    search_history(1:nPop, :) = repmat(BestSol.Position, nPop, 1);
    
    % KLA主循环（按函数评价次数迭代）
    it = nPop;  % 已完成nPop次函数评价
    while it < MaxIt
        newpop_cont = pop_cont;
        newpop_bin = pop_bin;
        newpop_cost = pop_cost;
        
        for i = 1:nPop
            % 随机选择3个不同的个体（排除自身）
            A = randperm(nPop);
            A(A == i) = [];
            a = A(1);
            b = A(2);
            jj = A(3);
            
            % 计算KLA核心更新因子
            q = ((pop_cost(i) - pop_cost(jj)) + ebs) / (abs(pop_cost(i) - pop_cost(jj)) + ebs);
            Q = (pop_cost(i) - pop_cost(a)) / (abs(pop_cost(i) - pop_cost(a)) + ebs);
            Q2 = (pop_cost(i) - pop_cost(b)) / (abs(pop_cost(i) - pop_cost(b)) + ebs);
            
            q1 = (pop_cost(jj) / pop_cost(i))^(2 * rand);
            Q1 = (pop_cost(a) / pop_cost(i))^(2 * rand);
            Q21 = (pop_cost(b) / pop_cost(i))^(2 * rand);
            
            % 计算位置更新步长（连续值）
            S1 = q1 * q * rand(1, nVar) .* (pop_cont(jj, :) - pop_cont(i, :));
            S2 = Q * Q1 * rand(1, nVar) .* (pop_cont(a, :) - pop_cont(i, :));
            S3 = Q2 * Q21 * rand(1, nVar) .* (pop_cont(b, :) - pop_cont(i, :));
            S = (rand + rand) * S1 + (rand + rand) * S2 + (rand + rand) * S3;
            
            % 更新连续值位置并检查边界
            new_cont_pos = pop_cont(i, :) + S;
            new_cont_pos = boundaryCheck(new_cont_pos, VarMin, VarMax);  % 使用BTAOO的边界检查
            
            % 连续值→二进制转换（核心修改：采用BTAOO的转换方法）
            new_bin_pos = binary_convert(new_cont_pos);
            new_bin_pos = check_empty(new_bin_pos);  % 检查空解
            
            % 计算新适应度
            new_cost = CostFunction(new_bin_pos);
            it = it + 1;  % 函数评价次数+1
            
            % 贪婪更新：保留更优解
            if new_cost <= pop_cost(i)
                newpop_cont(i, :) = new_cont_pos;
                newpop_bin(i, :) = new_bin_pos;
                newpop_cost(i) = new_cost;
                
                % 更新全局最优
                if new_cost <= BestSol.Cost
                    BestSol.Position = new_bin_pos;
                    BestSol.Cost = new_cost;
                end
            end
            
            % 记录收敛曲线和搜索历史
            if it <= MaxIt
                BestCost(it) = BestSol.Cost;
                search_history(it, :) = BestSol.Position;
            end
            
            % 显示迭代信息
            if mod(it, nPop) == 0
                disp(['BKLA Iteration ' num2str(it/nPop) ' (FEs=' num2str(it) '): Best Cost = ' num2str(BestSol.Cost)]);
            end
            
            % 提前终止
            if it >= MaxIt
                break;
            end
        end
        
        % 更新种群
        pop_cont = newpop_cont;
        pop_bin = newpop_bin;
        pop_cost = newpop_cost;
    end
    
    % 截断未填满的数组
    BestCost = BestCost(1:it);
    search_history = search_history(1:it, :);
end
%% 辅助函数1：连续值转二进制（BAOO的转换方法）
function x_bin = binary_convert(x_cont)
    T_deltaX = 0.64 * abs(atan(x_cont));  % 核心：基于反正切的阈值计算
    x_bin = zeros(size(x_cont));
    for j = 1:length(x_cont)
        x_bin(j) = rand < T_deltaX(j);  % 按概率转换为0/1
    end
end
%% 辅助函数2：检查空解
function x_bin = check_empty(x_bin)
    if sum(x_bin) == 0
        x_bin(randi(length(x_bin))) = 1;  % 随机选一个特征置为1
    end
end
%% 辅助函数3：边界检查
function X = boundaryCheck(X, lb, ub)
    % 确保输入为行向量
    if isvector(X) && ~ismatrix(X)
        X = X(:)';  % 转为行向量
    end
    FU = X > ub;
    FL = X < lb;
    X = X .* (~(FU + FL)) + ub .* FU + lb .* FL;
end
%% 辅助函数4：种群初始化
function X = initialization(SearchAgents_no, dim, ub, lb)
    if size(ub, 2) == 1
        X = rand(SearchAgents_no, dim) * (ub - lb) + lb;
    else
        for i = 1:dim
            X(:, i) = rand(SearchAgents_no, 1) * (ub(i) - lb(i)) + lb(i);
        end
    end
end