% Notation: This fitness function is for demonstration 特征选择任务的适应度函数
%算法每次生成一组特征选择向量，这个函数就计算这组特征的 “好坏程度”（cost）
%% 输入参数：
% feat：原始特征矩阵（样本数×总特征数）；
% label：样本标签（与feat行数一致，如疾病类别1-4）；
% X：特征选择向量（1×总特征数的0/1向量，1=选中该特征，0=剔除）；
% HO：划分标识（记录哪些样本是训练集、哪些是测试集）；
% 输出：cost：适应度值（越小表示特征子集越好）

function cost = jFitnessFunction(feat,label,X,HO)
if sum(X == 1) == 0  % 1. 特殊情况处理：若没有选中任何特征（X中全是0）
  cost = 1;% 最差
else
  cost = jwrapperKNN(feat(:, X == 1),label,HO);%正常 调用KNN分类
end
end


function error = jwrapperKNN(sFeat,label,HO)
%% 输入：sFeat（筛选后的精简特征矩阵）、label、HO；
% 输出：error（最终用于计算适应度的指标，越小越好）
%KNN参数
k = 5; 
% 2. 按HO划分训练集和测试集（从精简特征矩阵中拆分）
xtrain = sFeat(HO.training == 1,:);
ytrain = label(HO.training == 1); 
xvalid = sFeat(HO.test == 1,:); 
yvalid = label(HO.test == 1); 
% 3. 训练KNN模型+预测
Model     = fitcknn(xtrain,ytrain,'NumNeighbors',k); 
pred      = predict(Model,xvalid);
% 4. 计算分类性能指标
num_valid = length(yvalid); 
correct   = 0;
for i = 1:num_valid
  if isequal(yvalid(i),pred(i))
    correct = correct + 1;
  end
end
% 方法1：手动计算准确率（正确分类数/总测试数）
Acc   = correct / num_valid; 
%用classperf函数计算错误率
cp=classperf(yvalid,pred);
err=cp.ErrorRate;
% 5. 计算最终error（适应度核心：平衡错误率和准确率）
alpha=0.99;
beta=1-alpha; %0.3
error=alpha*err+beta*Acc;
end
%%error 不是单纯的错误率或准确率，而是两者的加权组合 
% —— 因为优化算法要最小化cost，所以用 “高权重错误率 + 低权重准确率”，确保error越小，特征子集的分类性能越好。
