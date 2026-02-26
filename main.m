clc; clear all; close all;
rng(0); % 固定随机种子，保证可复现性
%% ===================== 全局配置 =====================
exp_times = 2;          % 修复：增加实验重复次数（至少2次，建议10次）
knn_neighbors = 5;       % KNN近邻数
holdout_ratio = 0.2;     % 测试集比例
% 数据集：英文字段名+中文显示名
dataset_list = {'pneumonia', 'hepatitis', 'diabetes', 'heart_disease'};
dataset_display_names = {'肺炎', '肝炎', '糖尿病', '心脏病'};
alg_names = {'BPSO', 'BGOA', 'BKLA_atan', 'BKLA_sigmoid', 'BKLA_tanh', 'BKLA_linear'};
% 算法参数（原论文最优配置）
params_pso = struct('N',10, 'max_iter',100, 'c1',1, 'c2',1, 'w',3); % 增加PSO迭代次数
params_goa = struct('N',30, 'max_iter',200, 'lb',0, 'ub',1);
params_kla = struct('N',30, 'max_iter',200, 'Nf',1);
%% ===================== 多数据集实验（多离散化KLA对比） =====================
all_stats = struct(); % 存储所有数据集结果
convergence_curves = struct(); % 存储收敛曲线
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    dataset_display = dataset_display_names{d};
    fprintf('\n===================== 数据集：%s =====================\n', dataset_display);
    
    % 加载数据集
    switch dataset_display
        case '肺炎'
            load('肺炎.mat');
        case '肝炎'
            load('肝炎.mat');
        case '糖尿病'
            load('糖尿病.mat');
        case '心脏病'
            load('心脏病.mat');
    end
    
    % 数据预处理
    Tdata = rmmissing(Tdata);
    labels = Tdata(:, end);
    attributesData = Tdata(:, 1:end-1);
    [rows, cols] = size(attributesData);
    
    % 初始化结果存储（移除PS-DKLA，仅保留4种离散化KLA的结果字段）
    results = struct( ...
        'knn_acc', zeros(1,exp_times), ...
        'bpso_acc', zeros(1,exp_times), 'bpso_feat', zeros(1,exp_times), 'bpso_fit', zeros(1,exp_times), ...
        'bgoa_acc', zeros(1,exp_times), 'bgoa_feat', zeros(1,exp_times), 'bgoa_fit', zeros(1,exp_times), ...
        'bkla_atan_acc', zeros(1,exp_times), 'bkla_atan_feat', zeros(1,exp_times), 'bkla_atan_fit', zeros(1,exp_times), ...
        'bkla_sigmoid_acc', zeros(1,exp_times), 'bkla_sigmoid_feat', zeros(1,exp_times), 'bkla_sigmoid_fit', zeros(1,exp_times), ...
        'bkla_tanh_acc', zeros(1,exp_times), 'bkla_tanh_feat', zeros(1,exp_times), 'bkla_tanh_fit', zeros(1,exp_times), ...
        'bkla_linear_acc', zeros(1,exp_times), 'bkla_linear_feat', zeros(1,exp_times), 'bkla_linear_fit', zeros(1,exp_times), ...
        'bpso_curve', [], 'bgoa_curve', [], ...
        'bkla_atan_curve', [], 'bkla_sigmoid_curve', [], 'bkla_tanh_curve', [], 'bkla_linear_curve', [] ...
    );
    
    % 实验循环
    for m = 1:exp_times  
        fprintf('\n第%d/%d次实验\n', m, exp_times);
        % 划分数据集
        [trainIdx, ~, testIdx] = dividerand(rows, 0.8, 0, holdout_ratio);
        trainData = attributesData(trainIdx, :);
        testData = attributesData(testIdx, :);
        trainlabel = labels(trainIdx);
        testlabel = labels(testIdx);
        
        % 1. KNN基准
        Mdl_KNN = fitcknn(trainData, trainlabel, 'NumNeighbors', knn_neighbors, 'Standardize', true);
        predicted_KNN = predict(Mdl_KNN, testData);
        cp_KNN = classperf(testlabel, predicted_KNN);
        results.knn_acc(m) = cp_KNN.CorrectRate;
        
        % 2. BPSO
        HO = cvpartition(labels, 'HoldOut', holdout_ratio);
        [sFeat_BPSO, Sf_BPSO, Nf_BPSO, curve_BPSO, fitG_BPSO] = jPSO(attributesData, labels, ...
            params_pso.N, params_pso.max_iter, params_pso.c1, params_pso.c2, params_pso.w, HO);
        Acc_BPSO = jKNN(sFeat_BPSO, labels, HO);
        results.bpso_acc(m) = Acc_BPSO;
        results.bpso_feat(m) = Nf_BPSO;
        results.bpso_fit(m) = fitG_BPSO;
        if m == 1
            results.bpso_curve = curve_BPSO;
        end
        
        % 3. BGOA
        [Target_score_GOA, Target_pos_GOA, GOA_cg_curve] = binaryGOA(...
            params_goa.N, params_goa.max_iter, params_goa.lb, params_goa.ub, cols, ...
            trainData, testData, trainlabel, testlabel);
        [~, accuracy_BGOA, ~] = finalEval(Target_pos_GOA, trainData, testData, trainlabel, testlabel);
        feat_num_GOA = sum(Target_pos_GOA == 1);
        results.bgoa_acc(m) = accuracy_BGOA;
        results.bgoa_feat(m) = feat_num_GOA;
        results.bgoa_fit(m) = Target_score_GOA;
        if m == 1
            results.bgoa_curve = GOA_cg_curve;
        end
        
        % 4. BKLA - 4种不同离散化策略
        CostFunction_BKLA = @(x) objfun(x, trainData, testData, trainlabel, testlabel, cols);
        
        % 4.1 BKLA (atan离散化 - 原始版本)
        [BestSol_atan, BestCost_atan, BKLA_atan_curve] = BKLA_discrete(CostFunction_BKLA, cols, 0, 1, params_kla.N, params_kla.max_iter, params_kla.Nf, 'atan');
        Target_pos_atan = round(BestSol_atan.Position);
        Target_pos_atan = checkempty(Target_pos_atan, cols);
        [~, accuracy_atan, ~] = finalEval(Target_pos_atan, trainData, testData, trainlabel, testlabel);
        feat_num_atan = sum(Target_pos_atan == 1);
        results.bkla_atan_acc(m) = accuracy_atan;
        results.bkla_atan_feat(m) = feat_num_atan;
        results.bkla_atan_fit(m) = BestSol_atan.Cost;
        if m == 1
            results.bkla_atan_curve = BKLA_atan_curve;
        end
        
        % 4.2 BKLA (sigmoid离散化)
        [BestSol_sigmoid, BestCost_sigmoid, BKLA_sigmoid_curve] = BKLA_discrete(CostFunction_BKLA, cols, 0, 1, params_kla.N, params_kla.max_iter, params_kla.Nf, 'sigmoid');
        Target_pos_sigmoid = round(BestSol_sigmoid.Position);
        Target_pos_sigmoid = checkempty(Target_pos_sigmoid, cols);
        [~, accuracy_sigmoid, ~] = finalEval(Target_pos_sigmoid, trainData, testData, trainlabel, testlabel);
        feat_num_sigmoid = sum(Target_pos_sigmoid == 1);
        results.bkla_sigmoid_acc(m) = accuracy_sigmoid;
        results.bkla_sigmoid_feat(m) = feat_num_sigmoid;
        results.bkla_sigmoid_fit(m) = BestSol_sigmoid.Cost;
        if m == 1
            results.bkla_sigmoid_curve = BKLA_sigmoid_curve;
        end
        
        % 4.3 BKLA (tanh离散化)
        [BestSol_tanh, BestCost_tanh, BKLA_tanh_curve] = BKLA_discrete(CostFunction_BKLA, cols, 0, 1, params_kla.N, params_kla.max_iter, params_kla.Nf, 'tanh');
        Target_pos_tanh = round(BestSol_tanh.Position);
        Target_pos_tanh = checkempty(Target_pos_tanh, cols);
        [~, accuracy_tanh, ~] = finalEval(Target_pos_tanh, trainData, testData, trainlabel, testlabel);
        feat_num_tanh = sum(Target_pos_tanh == 1);
        results.bkla_tanh_acc(m) = accuracy_tanh;
        results.bkla_tanh_feat(m) = feat_num_tanh;
        results.bkla_tanh_fit(m) = BestSol_tanh.Cost;
        if m == 1
            results.bkla_tanh_curve = BKLA_tanh_curve;
        end
        
        % 4.4 BKLA (linear离散化 - 修复后)
        [BestSol_linear, BestCost_linear, BKLA_linear_curve] = BKLA_discrete(CostFunction_BKLA, cols, 0, 1, params_kla.N, params_kla.max_iter, params_kla.Nf, 'linear');
        Target_pos_linear = round(BestSol_linear.Position);
        Target_pos_linear = checkempty(Target_pos_linear, cols);
        [~, accuracy_linear, ~] = finalEval(Target_pos_linear, trainData, testData, trainlabel, testlabel);
        feat_num_linear = sum(Target_pos_linear == 1);
        results.bkla_linear_acc(m) = accuracy_linear;
        results.bkla_linear_feat(m) = feat_num_linear;
        results.bkla_linear_fit(m) = BestSol_linear.Cost;
        if m == 1
            results.bkla_linear_curve = BKLA_linear_curve;
        end
        
        % 移除PS-DKLA相关代码
    end
    
    % 统计当前数据集结果
    stats = cal_stats_v2(results, exp_times);
    all_stats.(dataset_field) = stats;
    convergence_curves.(dataset_field) = results;
    
    % 打印统计结果
    print_stats_v2(stats, dataset_display, exp_times);
    
    % 统计检验（含鲁棒性判断，修复核心）
    fprintf('\n===== 统计检验结果 =====\n');
    
    % 构建算法准确率矩阵（移除PS-DKLA）
    acc_matrix = [results.bpso_acc; results.bgoa_acc; results.bkla_atan_acc; results.bkla_sigmoid_acc; results.bkla_tanh_acc; results.bkla_linear_acc]';
    
    % 鲁棒性判断：只有当实验次数≥2且算法数≥2时才进行Friedman检验
    if size(acc_matrix, 1) >= 2 && size(acc_matrix, 2) >= 2
        try
            [p_friedman, ~] = friedman(acc_matrix, 1);
            fprintf('Friedman测试 p值: %.4f (p<0.05表示算法性能有显著差异)\n', p_friedman);
        catch ME
            fprintf('Friedman检验失败: %s\n', ME.message);
            p_friedman = NaN;
        end
    else
        fprintf('Friedman检验跳过：实验次数(%d)或算法数(%d)不足（需≥2）\n', size(acc_matrix, 1), size(acc_matrix, 2));
        p_friedman = NaN;
    end
    
    % Wilcoxon符号秩检验（移除PS-DKLA相关对比）
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_sigmoid_acc) >= 2
        try
            [p_atan_sigmoid, ~] = signrank(results.bkla_atan_acc, results.bkla_sigmoid_acc);
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_sigmoid）p值: %.4f\n', p_atan_sigmoid);
        catch ME
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_sigmoid）失败: %s\n', ME.message);
            p_atan_sigmoid = NaN;
        end
    else
        fprintf('Wilcoxon检验（BKLA_atan vs BKLA_sigmoid）跳过：样本数不足\n');
        p_atan_sigmoid = NaN;
    end
    
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_tanh_acc) >= 2
        try
            [p_atan_tanh, ~] = signrank(results.bkla_atan_acc, results.bkla_tanh_acc);
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_tanh）p值: %.4f\n', p_atan_tanh);
        catch ME
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_tanh）失败: %s\n', ME.message);
            p_atan_tanh = NaN;
        end
    else
        fprintf('Wilcoxon检验（BKLA_atan vs BKLA_tanh）跳过：样本数不足\n');
        p_atan_tanh = NaN;
    end
    
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_linear_acc) >= 2
        try
            [p_atan_linear, ~] = signrank(results.bkla_atan_acc, results.bkla_linear_acc);
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_linear）p值: %.4f\n', p_atan_linear);
        catch ME
            fprintf('Wilcoxon检验（BKLA_atan vs BKLA_linear）失败: %s\n', ME.message);
            p_atan_linear = NaN;
        end
    else
        fprintf('Wilcoxon检验（BKLA_atan vs BKLA_linear）跳过：样本数不足\n');
        p_atan_linear = NaN;
    end
end
%% ===================== 可视化（移除PS-DKLA，仅保留不同离散化KLA） =====================
figure('Position', [100, 100, 1600, 1000], 'DPI', 300);
set(groot, 'DefaultAxesFontName', 'Times New Roman');
set(groot, 'DefaultTextFontName', 'Times New Roman');
% 子图1：多数据集准确率对比（移除PS-DKLA）
subplot(2, 3, 1);
dataset_acc_means = [];
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    stats = all_stats.(dataset_field);
    dataset_acc_means = [dataset_acc_means, [stats.avg_knn_acc, stats.avg_bpso_acc, stats.avg_bgoa_acc, ...
        stats.avg_bkla_atan_acc, stats.avg_bkla_sigmoid_acc, stats.avg_bkla_tanh_acc, stats.avg_bkla_linear_acc]];
end
bar_width = 0.1;
x = 1:length(dataset_list);
h1 = bar(x, dataset_acc_means, bar_width);
% 设置颜色
h1(1).FaceColor = [0.8 0.8 0.8]; % KNN
h1(2).FaceColor = [0.2 0.6 0.8]; % BPSO
h1(3).FaceColor = [0.8 0.4 0.2]; % BGOA
h1(4).FaceColor = [0.2 0.8 0.4]; % BKLA_atan
h1(5).FaceColor = [0.4 0.8 0.6]; % BKLA_sigmoid
h1(6).FaceColor = [0.6 0.8 0.8]; % BKLA_tanh
h1(7).FaceColor = [0.8 0.8 0.6]; % BKLA_linear
xlabel('数据集', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('准确率 (%)', 'FontSize', 12, 'FontWeight', 'bold');
title('多数据集特征选择准确率对比', 'FontSize', 14, 'FontWeight', 'bold');
legend({'KNN基准', 'BPSO', 'BGOA', 'BKLA(atan)', 'BKLA(sigmoid)', 'BKLA(tanh)', 'BKLA(linear)'}, ...
    'Location', 'best', 'FontSize', 8);
set(gca, 'XTickLabel', dataset_display_names, 'FontSize', 10);
grid on; grid alpha 0.3;
% 子图2：收敛曲线（肺炎数据集+不同离散化KLA，移除PS-DKLA）
subplot(2, 3, 2);
curve_atan = convergence_curves.pneumonia.bkla_atan_curve;
curve_sigmoid = convergence_curves.pneumonia.bkla_sigmoid_curve;
curve_tanh = convergence_curves.pneumonia.bkla_tanh_curve;
curve_linear = convergence_curves.pneumonia.bkla_linear_curve;
max_iter = max([length(curve_atan), length(curve_sigmoid), length(curve_tanh), length(curve_linear)]);
% 补齐长度
curve_atan = padarray(curve_atan, [0, max_iter-length(curve_atan)], 'replicate', 'post');
curve_sigmoid = padarray(curve_sigmoid, [0, max_iter-length(curve_sigmoid)], 'replicate', 'post');
curve_tanh = padarray(curve_tanh, [0, max_iter-length(curve_tanh)], 'replicate', 'post');
curve_linear = padarray(curve_linear, [0, max_iter-length(curve_linear)], 'replicate', 'post');
% 绘制曲线
semilogy(1:max_iter, curve_atan, 'g-', 'LineWidth', 2, 'DisplayName', 'BKLA(atan)');
hold on;
semilogy(1:max_iter, curve_sigmoid, 'c--', 'LineWidth', 2, 'DisplayName', 'BKLA(sigmoid)');
semilogy(1:max_iter, curve_tanh, 'm-.', 'LineWidth', 2, 'DisplayName', 'BKLA(tanh)');
semilogy(1:max_iter, curve_linear, 'y:', 'LineWidth', 2, 'DisplayName', 'BKLA(linear)');
xlabel('迭代次数', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('适应度值（越小越好）', 'FontSize', 12, 'FontWeight', 'bold');
title('肺炎数据集收敛曲线对比', 'FontSize', 14, 'FontWeight', 'bold');
legend('Location', 'best', 'FontSize', 8);
grid on; grid alpha 0.3;
% 子图3：特征数对比（移除PS-DKLA）
subplot(2, 3, 3);
dataset_feat_means = [];
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    stats = all_stats.(dataset_field);
    dataset_feat_means = [dataset_feat_means, [stats.avg_bpso_feat, stats.avg_bgoa_feat, ...
        stats.avg_bkla_atan_feat, stats.avg_bkla_sigmoid_feat, stats.avg_bkla_tanh_feat, stats.avg_bkla_linear_feat]];
end
bar_width = 0.12;
h3 = bar(x, dataset_feat_means, bar_width);
h3(1).FaceColor = [0.2 0.6 0.8]; % BPSO
h3(2).FaceColor = [0.8 0.4 0.2]; % BGOA
h3(3).FaceColor = [0.2 0.8 0.4]; % BKLA_atan
h3(4).FaceColor = [0.4 0.8 0.6]; % BKLA_sigmoid
h3(5).FaceColor = [0.6 0.8 0.8]; % BKLA_tanh
h3(6).FaceColor = [0.8 0.8 0.6]; % BKLA_linear
xlabel('数据集', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('平均特征数', 'FontSize', 12, 'FontWeight', 'bold');
title('多数据集特征选择精简性对比', 'FontSize', 14, 'FontWeight', 'bold');
legend({'BPSO', 'BGOA', 'BKLA(atan)', 'BKLA(sigmoid)', 'BKLA(tanh)', 'BKLA(linear)'}, ...
    'Location', 'best', 'FontSize', 8);
set(gca, 'XTickLabel', dataset_display_names, 'FontSize', 10);
grid on; grid alpha 0.3;
% 子图4：不同离散化KLA准确率对比（热力图）
subplot(2, 3, 4);
kla_acc_matrix = [];
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    stats = all_stats.(dataset_field);
    kla_acc_matrix = [kla_acc_matrix; [stats.avg_bkla_atan_acc, stats.avg_bkla_sigmoid_acc, stats.avg_bkla_tanh_acc, stats.avg_bkla_linear_acc]];
end
imagesc(kla_acc_matrix);
colorbar;
xlabel('KLA离散化策略', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('数据集', 'FontSize', 12, 'FontWeight', 'bold');
title('不同离散化KLA准确率热力图(%)', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'XTickLabel', {'atan', 'sigmoid', 'tanh', 'linear'}, 'FontSize', 10);
set(gca, 'YTickLabel', dataset_display_names, 'FontSize', 10);
% 子图5：统计检验p值热力图（扩展版，兼容NaN，移除PS-DKLA）
subplot(2, 3, 5);
p_values = [];
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    results = convergence_curves.(dataset_field);
    
    % 初始化p值为NaN
    p_friedman = NaN;
    p_atan_sigmoid = NaN;
    p_atan_tanh = NaN;
    p_atan_linear = NaN;
    
    % 尝试计算Friedman检验
    acc_matrix = [results.bpso_acc; results.bgoa_acc; results.bkla_atan_acc; results.bkla_sigmoid_acc; results.bkla_tanh_acc; results.bkla_linear_acc]';
    if size(acc_matrix, 1) >= 2 && size(acc_matrix, 2) >= 2
        try
            [p_friedman, ~] = friedman(acc_matrix, 1);
        catch
            p_friedman = NaN;
        end
    end
    
    % 尝试计算Wilcoxon检验
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_sigmoid_acc) >= 2
        try
            [p_atan_sigmoid, ~] = signrank(results.bkla_atan_acc, results.bkla_sigmoid_acc);
        catch
            p_atan_sigmoid = NaN;
        end
    end
    
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_tanh_acc) >= 2
        try
            [p_atan_tanh, ~] = signrank(results.bkla_atan_acc, results.bkla_tanh_acc);
        catch
            p_atan_tanh = NaN;
        end
    end
    
    if length(results.bkla_atan_acc) >= 2 && length(results.bkla_linear_acc) >= 2
        try
            [p_atan_linear, ~] = signrank(results.bkla_atan_acc, results.bkla_linear_acc);
        catch
            p_atan_linear = NaN;
        end
    end
    
    p_values = [p_values; [p_friedman, p_atan_sigmoid, p_atan_tanh, p_atan_linear]];
end
% 绘制热力图（替换NaN为0.5，不影响可视化）
p_values_vis = p_values;
p_values_vis(isnan(p_values_vis)) = 0.5;
imagesc(p_values_vis);
colorbar;
xlabel('检验类型', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('数据集', 'FontSize', 12, 'FontWeight', 'bold');
title('统计检验p值热力图（NaN→0.5）', 'FontSize', 14, 'FontWeight', 'bold');
set(gca, 'XTickLabel', {'Friedman', 'atan vs sigmoid', 'atan vs tanh', 'atan vs linear'}, 'FontSize', 9);
set(gca, 'YTickLabel', dataset_display_names, 'FontSize', 10);
% 子图6：不同离散化KLA性能提升率（移除PS-DKLA）
subplot(2, 3, 6);
improvement_rate = [];
for d = 1:length(dataset_list)
    dataset_field = dataset_list{d};
    stats = all_stats.(dataset_field);
    % 计算相对于原始atan版本的提升率
    sigmoid_impr = (stats.avg_bkla_sigmoid_acc - stats.avg_bkla_atan_acc) / stats.avg_bkla_atan_acc * 100;
    tanh_impr = (stats.avg_bkla_tanh_acc - stats.avg_bkla_atan_acc) / stats.avg_bkla_atan_acc * 100;
    linear_impr = (stats.avg_bkla_linear_acc - stats.avg_bkla_atan_acc) / stats.avg_bkla_atan_acc * 100;
    improvement_rate = [improvement_rate; [sigmoid_impr, tanh_impr, linear_impr]];
end
bar_width = 0.2;
h6 = bar(x, improvement_rate', bar_width);
h6(1).FaceColor = [0.4 0.8 0.6]; % sigmoid
h6(2).FaceColor = [0.6 0.8 0.8]; % tanh
h6(3).FaceColor = [0.8 0.8 0.6]; % linear
xlabel('数据集', 'FontSize', 12, 'FontWeight', 'bold');
ylabel('性能提升率 (%)', 'FontSize', 12, 'FontWeight', 'bold');
title('相对BKLA(atan)的准确率提升率', 'FontSize', 14, 'FontWeight', 'bold');
legend({'BKLA(sigmoid)', 'BKLA(tanh)', 'BKLA(linear)'}, 'Location', 'best', 'FontSize', 8);
set(gca, 'XTickLabel', dataset_display_names, 'FontSize', 10);
grid on; grid alpha 0.3;
ylim([min(improvement_rate(:))-1, max(improvement_rate(:))+1]);
% 保存图片
print('TEVC_特征选择实验结果_多离散化KLA对比', '-dpdf', '-r300', '-loose');
%% ===================== 所有辅助函数 =====================
function stats = cal_stats_v2(results, exp_times)
    % 扩展版统计函数：移除PS-DKLA相关统计项
    stats.avg_knn_acc = mean(results.knn_acc)*100;
    stats.avg_bpso_acc = mean(results.bpso_acc)*100;
    stats.avg_bgoa_acc = mean(results.bgoa_acc)*100;
    stats.avg_bkla_atan_acc = mean(results.bkla_atan_acc)*100;
    stats.avg_bkla_sigmoid_acc = mean(results.bkla_sigmoid_acc)*100;
    stats.avg_bkla_tanh_acc = mean(results.bkla_tanh_acc)*100;
    stats.avg_bkla_linear_acc = mean(results.bkla_linear_acc)*100;
    
    stats.std_knn_acc = std(results.knn_acc)*100;
    stats.std_bpso_acc = std(results.bpso_acc)*100;
    stats.std_bgoa_acc = std(results.bgoa_acc)*100;
    stats.std_bkla_atan_acc = std(results.bkla_atan_acc)*100;
    stats.std_bkla_sigmoid_acc = std(results.bkla_sigmoid_acc)*100;
    stats.std_bkla_tanh_acc = std(results.bkla_tanh_acc)*100;
    stats.std_bkla_linear_acc = std(results.bkla_linear_acc)*100;
    
    stats.avg_bpso_feat = mean(results.bpso_feat);
    stats.avg_bgoa_feat = mean(results.bgoa_feat);
    stats.avg_bkla_atan_feat = mean(results.bkla_atan_feat);
    stats.avg_bkla_sigmoid_feat = mean(results.bkla_sigmoid_feat);
    stats.avg_bkla_tanh_feat = mean(results.bkla_tanh_feat);
    stats.avg_bkla_linear_feat = mean(results.bkla_linear_feat);
    
    stats.avg_bpso_fit = mean(results.bpso_fit);
    stats.avg_bgoa_fit = mean(results.bgoa_fit);
    stats.avg_bkla_atan_fit = mean(results.bkla_atan_fit);
    stats.avg_bkla_sigmoid_fit = mean(results.bkla_sigmoid_fit);
    stats.avg_bkla_tanh_fit = mean(results.bkla_tanh_fit);
    stats.avg_bkla_linear_fit = mean(results.bkla_linear_fit);
end

function print_stats_v2(stats, dataset_name, exp_times)
    % 扩展版打印函数：移除PS-DKLA相关打印项
    fprintf('\n===== %s数据集（%d次实验）统计结果 =====\n', dataset_name, exp_times);
    fprintf('准确率（均值±标准差）:\n');
    fprintf('  KNN基准:        %.2f%% ± %.2f%%\n', stats.avg_knn_acc, stats.std_knn_acc);
    fprintf('  BPSO:           %.2f%% ± %.2f%%\n', stats.avg_bpso_acc, stats.std_bpso_acc);
    fprintf('  BGOA:           %.2f%% ± %.2f%%\n', stats.avg_bgoa_acc, stats.std_bgoa_acc);
    fprintf('  BKLA(atan):     %.2f%% ± %.2f%%\n', stats.avg_bkla_atan_acc, stats.std_bkla_atan_acc);
    fprintf('  BKLA(sigmoid):  %.2f%% ± %.2f%%\n', stats.avg_bkla_sigmoid_acc, stats.std_bkla_sigmoid_acc);
    fprintf('  BKLA(tanh):     %.2f%% ± %.2f%%\n', stats.avg_bkla_tanh_acc, stats.std_bkla_tanh_acc);
    fprintf('  BKLA(linear):   %.2f%% ± %.2f%%\n', stats.avg_bkla_linear_acc, stats.std_bkla_linear_acc);
    fprintf('平均特征数:\n');
    fprintf('  BPSO: %.1f | BGOA: %.1f | BKLA(atan): %.1f | BKLA(sigmoid): %.1f | BKLA(tanh): %.1f | BKLA(linear): %.1f\n', ...
        stats.avg_bpso_feat, stats.avg_bgoa_feat, stats.avg_bkla_atan_feat, stats.avg_bkla_sigmoid_feat, ...
        stats.avg_bkla_tanh_feat, stats.avg_bkla_linear_feat);
    fprintf('平均适应度:\n');
    fprintf('  BPSO: %.4f | BGOA: %.4f | BKLA(atan): %.4f | BKLA(sigmoid): %.4f | BKLA(tanh): %.4f | BKLA(linear): %.4f\n', ...
        stats.avg_bpso_fit, stats.avg_bgoa_fit, stats.avg_bkla_atan_fit, stats.avg_bkla_sigmoid_fit, ...
        stats.avg_bkla_tanh_fit, stats.avg_bkla_linear_fit);
end

function objval = objfun(index, trainigdata, testingdata, trainiglabels, testinglabels, N)
    index = round(index);
    index = checkempty(index, N);
    
    sel_feat_idx = find(index == 1);
    new_train = trainigdata(:, sel_feat_idx);
    new_test = testingdata(:, sel_feat_idx);
    
    try
        Mdl = fitcknn(new_train, trainiglabels, 'NumNeighbors', 5, 'Standardize', true);
        Y = predict(Mdl, new_test);
        cp = classperf(testinglabels, Y);
        err = cp.ErrorRate;
    catch
        err = 1;
    end
    
    R = length(sel_feat_idx);
    alpha = 0.99; beta = 0.01;
    objval = alpha * err + beta * (R / N);
end

function index = checkempty(index, N)
    if sum(index) == 0
        index(randi(N)) = 1;
    end
end

function [BestSol, BestCost, search_history] = BKLA_discrete(CostFunction, nVar, VarMin, VarMax, nPop, MaxIt, Nf, discrete_type)
    % 支持多种离散化策略的BKLA算法
    % discrete_type: 'atan', 'sigmoid', 'tanh', 'linear'
    
    % 初始化参数
    ebs = realmin;
    BestSol.Cost = inf;
    BestSol.Position = zeros(1, nVar);  % 最优二进制解（0/1）
    TT = -inf;
    
    % 初始化搜索历史（存储每次评价的最优解）
    search_history = zeros(MaxIt, nVar);
    
    % 初始化连续值种群（0-1边界）
    pop_cont = initialization(nPop, nVar, VarMax, VarMin);
    
    % 逐行处理种群（修复核心：每个个体单独离散化）
    pop_bin = zeros(size(pop_cont));
    for i = 1:nPop
        pop_bin(i, :) = binary_convert_multi(pop_cont(i, :), discrete_type);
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
    
    % KLA主循环
    it = nPop;  % 已完成nPop次函数评价
    while it < MaxIt
        newpop_cont = pop_cont;
        newpop_bin = pop_bin;
        newpop_cost = pop_cost;
        
        for i = 1:nPop
            % 随机选择3个不同的个体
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
            
            % 计算位置更新步长
            S1 = q1 * q * rand(1, nVar) .* (pop_cont(jj, :) - pop_cont(i, :));
            S2 = Q * Q1 * rand(1, nVar) .* (pop_cont(a, :) - pop_cont(i, :));
            S3 = Q2 * Q21 * rand(1, nVar) .* (pop_cont(b, :) - pop_cont(i, :));
            S = (rand + rand) * S1 + (rand + rand) * S2 + (rand + rand) * S3;
            
            % 更新连续值位置并检查边界
            new_cont_pos = pop_cont(i, :) + S;
            new_cont_pos = boundaryCheck(new_cont_pos, VarMin, VarMax);
            
            % 连续值→二进制转换（单个体处理，修复维度问题）
            new_bin_pos = binary_convert_multi(new_cont_pos, discrete_type);
            new_bin_pos = check_empty(new_bin_pos);
            
            % 计算新适应度
            new_cost = CostFunction(new_bin_pos);
            it = it + 1;
            
            % 贪婪更新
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
            
            % 记录收敛曲线
            if it <= MaxIt
                BestCost(it) = BestSol.Cost;
                search_history(it, :) = BestSol.Position;
            end
            
            % 显示迭代信息
            if mod(it, nPop) == 0
                disp(['BKLA(' discrete_type ') Iteration ' num2str(it/nPop) ' (FEs=' num2str(it) '): Best Cost = ' num2str(BestSol.Cost)]);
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
    
    % 截断数组
    BestCost = BestCost(1:it);
    search_history = search_history(1:it, :);
end

function x_bin = binary_convert_multi(x_cont, discrete_type)
    % 多策略二进制转换函数（修复linear离散化+单个体处理）
    % 确保输入是行向量
    if iscolumn(x_cont)
        x_cont = x_cont';
    end
    
    x_bin = zeros(size(x_cont));
    switch lower(discrete_type)
        case 'atan'
            % 原始策略：基于反正切
            T_deltaX = 0.64 * abs(atan(x_cont));
            for j = 1:length(x_cont)
                x_bin(j) = rand < T_deltaX(j);
            end
            
        case 'sigmoid'
            % Sigmoid策略：常用的连续转二进制方法
            sig = 1 ./ (1 + exp(-x_cont));
            for j = 1:length(x_cont)
                x_bin(j) = rand < sig(j);
            end
            
        case 'tanh'
            % Tanh策略：双曲正切函数
            tanh_val = tanh(x_cont);
            prob = (tanh_val + 1) / 2;  % 映射到0-1区间
            for j = 1:length(x_cont)
                x_bin(j) = rand < prob(j);
            end
            
        case 'linear'
            % 修复后的线性映射策略：单个体逐维度归一化
            min_val = min(x_cont);
            max_val = max(x_cont);
            
            % 避免除零错误
            if max_val - min_val < eps
                norm_val = 0.5 * ones(size(x_cont));
            else
                norm_val = (x_cont - min_val) / (max_val - min_val);
            end
            
            % 逐维度转换
            for j = 1:length(x_cont)
                x_bin(j) = rand < norm_val(j);
            end
            
        otherwise
            % 默认使用atan策略
            warning('未知的离散化类型，使用默认的atan策略');
            x_bin = binary_convert_multi(x_cont, 'atan');
    end
end

function x_bin = check_empty(x_bin)
    if sum(x_bin) == 0
        x_bin(randi(length(x_bin))) = 1;
    end
end

function X = boundaryCheck(X, lb, ub)
    if isvector(X) && ~ismatrix(X)
        X = X(:)';
    end
    FU = X > ub;
    FL = X < lb;
    X = X .* (~(FU + FL)) + ub .* FU + lb .* FL;
end

function X = initialization(SearchAgents_no, dim, ub, lb)
    if size(ub, 2) == 1
        X = rand(SearchAgents_no, dim) * (ub - lb) + lb;
    else
        for i = 1:dim
            X(:, i) = rand(SearchAgents_no, 1) * (ub(i) - lb(i)) + lb(i);
        end
    end
end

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