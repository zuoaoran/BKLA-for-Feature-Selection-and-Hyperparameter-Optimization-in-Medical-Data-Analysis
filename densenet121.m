function acc = myDenseNet121(trainData, testData, trainLabel, testLabel, num_classes, input_h, input_w, epochs, batchsize, lr)
% MYDENSENET121 特征选择后训练DenseNet121并返回测试准确率（适配所有Matlab版本）
% 输入参数：
%   trainData   - 训练特征（标准化后，n×d，n为样本数，d为特征数）
%   testData    - 测试特征（标准化后，m×d）
%   trainLabel  - 训练标签（1开始的整数，n×1）
%   testLabel   - 测试标签（1开始的整数，m×1）
%   num_classes - 数据集类别数
%   input_h/input_w - 伪图像高/宽（特征重塑为2D）
%   epochs      - 训练轮数
%   batchsize   - 批次大小
%   lr          - 学习率
% 输出参数：
%   acc         - DenseNet121测试准确率（0~1）

    % 1. 特征重塑：将一维特征转为伪图像（适配DenseNet121的2D输入）
    [train_num, feat_dim] = size(trainData);
    [test_num, ~] = size(testData);
    % 补全特征维度到input_h*input_w（不足补0，超过截断）
    feat_total = input_h * input_w;
    trainData_pad = padarray(trainData, [0, feat_total-feat_dim], 0, 'post');
    testData_pad = padarray(testData, [0, feat_total-feat_dim], 0, 'post');
    trainData_pad = trainData_pad(:, 1:feat_total);
    testData_pad = testData_pad(:, 1:feat_total);
    % 重塑为H×W×1（单通道伪图像）
    trainData_2d = reshape(trainData_pad', [input_h, input_w, 1, train_num]);
    testData_2d = reshape(testData_pad', [input_h, input_w, 1, test_num]);
    % 转换为dlarray（深度学习数组）
    train_dl = dlarray(trainData_2d, 'SSCB'); % 空间×空间×通道×批次
    test_dl = dlarray(testData_2d, 'SSCB');

    % 低版本Matlab兼容：移除minibatchqueue的Shuffle参数，提前打乱数据
    rng('shuffle'); % 随机种子打乱，保证每次训练数据顺序不同
    shuffle_idx = randperm(train_num); % 生成随机打乱的索引
    train_dl = train_dl(:,:,:,shuffle_idx); % 打乱训练特征
    trainLabel = trainLabel(shuffle_idx);   % 同步打乱训练标签

    % 构建训练数据存储
    train_ds = arrayDatastore(train_dl, 'IterationDimension', 4);
    label_ds = arrayDatastore(trainLabel, 'IterationDimension', 1);
    combined_ds = combine(train_ds, label_ds);
    % 低版本兼容：仅保留有效参数，移除Shuffle
    mini_batch_ds = minibatchqueue(combined_ds, ...
        'MiniBatchSize', batchsize, ...
        'OutputAsDlarray', true);

    % 2. 构建DenseNet121模型（迁移学习+适配自定义类别）
    % 直接调用Matlab官方densenet121，无任何函数名冲突！
    net = densenet121('pretrained', true);
    feature_extractor = net.Layers(1:end-3);
    % 新增自定义分类层（适配数据集类别数）
    new_layers = [
        fullyConnectedLayer(num_classes, 'Name', 'fc_custom')
        softmaxLayer('Name', 'softmax_custom')
        classificationLayer('Name', 'classOutput')];
    % 组合模型
    dlnet = assembleNetwork([feature_extractor; new_layers]);
    % 设置训练选项
    options = trainingOptions('adam', ...
        'InitialLearnRate', lr, ...
        'MaxEpochs', epochs, ...
        'MiniBatchSize', batchsize, ...
        'Shuffle', 'every-epoch', ... % 训练选项的Shuffle低版本支持
        'Plots', 'none', ...    % 不显示训练曲线，加快速度
        'Verbose', false, ...   % 不打印训练过程
        'GradientThreshold', 1);

    % 3. 训练模型
    [trained_net, ~] = trainNetwork(mini_batch_ds, dlnet, options);

    % 4. 预测并计算准确率
    pred_scores = predict(trained_net, test_dl);
    [~, pred_label] = max(pred_scores, [], 3); % 取最大概率类别
    pred_label = squeeze(double(pred_label)); % 转换为普通数组
    acc = sum(pred_label == testLabel) / length(testLabel);

    % 清理内存（避免多次实验内存溢出）
    clear net feature_extractor new_layers dlnet trained_net pred_scores;
end