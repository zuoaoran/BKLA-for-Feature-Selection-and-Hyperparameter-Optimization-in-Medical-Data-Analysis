import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import timm
from sklearn.metrics import roc_auc_score
import os
import warnings
# 移除无用的导入（deap/bayesian），新增贝叶斯优化核心库optuna
import optuna

# ===================== 全局配置与常量 =====================
warnings.filterwarnings('ignore')

# 启用CUDA同步调试（定位具体错误）
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

# 1. 设备配置
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"使用设备: {DEVICE}")

# 2. 数据配置
DATA_DIR = r'D:\python\pythonProject\test_neu5gc\BKLA\image'
BATCH_SIZE_BASE = 16  # 基础批次大小

# 3. 超参数搜索空间（统一所有算法的搜索空间）
SEARCH_SPACE = {
    'lr': [1e-3, 5e-4, 1e-4, 5e-5, 1e-5],
    'weight_decay': [1e-2, 1e-3, 1e-4, 0],
    'drop_path': [0.0, 0.1, 0.2, 0.3, 0.5],
    'batch_size': [16],
    'optimizer': ['adamw', 'sgd']
}

# 4. 算法参数
# BKLA参数（仅保留，已注释算法，不影响）
BKLA_POP_SIZE = 5
BKLA_MAX_FES = BKLA_POP_SIZE * 1  # 总函数评价次
BKLA_VAR_MIN = 0
BKLA_VAR_MAX = 1
BKLA_EBS = np.finfo(np.float64).tiny  # 防止除零的极小值

# 基线算法参数
BASELINE_MAX_FES =20  # 随机搜索最大评价次数
GA_POPSIZE = 4  # 遗传算法种群大小
GA_GENERATIONS =5  # 遗传算法迭代次数
BAYESIAN_N_TRIALS = 50  # 贝叶斯优化试验次数

# 5. 三分类核心配置
NUM_CLASSES = 3  # 三分类（benign/malignant/normal）
CLASS_NAMES = ['benign', 'malignant', 'normal']  # 可根据你的数据集调整


# ===================== 工具类 =====================
class HyperParamMapper:
    """超参数映射工具：连续值↔离散索引↔超参数配置"""

    def __init__(self, search_space=SEARCH_SPACE):
        self.search_space = search_space
        self.keys = list(search_space.keys())
        self.opt_counts = [len(search_space[k]) for k in self.keys]
        self.total_dims = len(self.keys)

    def continuous_to_discrete(self, cont_vector):
        """将[0,1]连续向量转换为离散索引"""
        discrete_indices = []
        for i, opt_count in enumerate(self.opt_counts):
            cont_val = cont_vector[i]
            idx = int(np.floor(cont_val * opt_count))
            idx = np.clip(idx, 0, opt_count - 1)  # 边界保护
            discrete_indices.append(idx)
        return discrete_indices

    def decode_indices(self, indices):
        """离散索引解码为超参数配置"""
        config = {}
        for i, k in enumerate(self.keys):
            # 增加索引越界保护
            if indices[i] < 0 or indices[i] >= len(self.search_space[k]):
                idx = np.clip(indices[i], 0, len(self.search_space[k]) - 1)
                print(f"警告：{k} 的索引 {indices[i]} 越界，已修正为 {idx}")
                config[k] = self.search_space[k][idx]
            else:
                config[k] = self.search_space[k][indices[i]]
        return config

    def random_discrete_config(self):
        """生成随机离散配置"""
        indices = [np.random.randint(0, cnt) for cnt in self.opt_counts]
        return self.decode_indices(indices)


# ===================== 数据加载（适配三分类） =====================
def get_transforms():
    """图片预处理（适配Swin Transformer）"""
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def load_dataset(data_dir=DATA_DIR, train_ratio=0.8):
    """加载三分类数据集并验证标签范围"""
    if not os.path.exists(data_dir):
        raise FileNotFoundError(f"数据路径不存在: {data_dir}")

    # 加载原始数据集
    full_dataset = datasets.ImageFolder(root=data_dir, transform=get_transforms())
    print(f"\n加载到 {len(full_dataset)} 张图片")
    print(f"原始类别映射: {full_dataset.class_to_idx}")

    # 验证类别数量
    original_classes = list(full_dataset.class_to_idx.keys())
    if len(original_classes) != NUM_CLASSES:
        raise ValueError(
            f"数据集类别数不匹配！期望 {NUM_CLASSES} 类，实际 {len(original_classes)} 类: {original_classes}"
        )

    # 验证标签范围（确保是0/1/2）
    all_labels = [label for _, label in full_dataset]
    label_min, label_max = min(all_labels), max(all_labels)
    if label_min != 0 or label_max != NUM_CLASSES - 1:
        raise ValueError(
            f"标签范围错误！期望 0-{NUM_CLASSES - 1}，实际 {label_min}-{label_max}"
        )
    print(f"标签范围验证通过: 0-{NUM_CLASSES - 1}")

    # 划分训练/验证集
    train_size = int(train_ratio * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    print(f"训练集: {len(train_dataset)} 张 | 验证集: {len(val_dataset)} 张")
    return train_dataset, val_dataset


def get_dataloader(dataset, batch_size, shuffle=True):
    """创建DataLoader"""
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,  # 避免Windows多线程问题
        pin_memory=True if torch.cuda.is_available() else False
    )


# ===================== 模型训练与评估（三分类专用） =====================
def train_evaluate(config, train_dataset, val_dataset, epochs=1):
    """
    三分类模型训练与评估
    :param config: 超参数配置字典
    :param train_dataset: 训练数据集
    :param val_dataset: 验证数据集
    :param epochs: 训练轮数
    :return: 多分类ROC-AUC分数
    """
    # 创建DataLoader
    train_loader = get_dataloader(train_dataset, config['batch_size'], shuffle=True)
    val_loader = get_dataloader(val_dataset, config['batch_size'], shuffle=False)

    # 初始化三分类模型
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=True,
        num_classes=NUM_CLASSES,  # 关键：三分类
        drop_path_rate=config['drop_path']
    ).to(DEVICE)

    # 优化器
    if config['optimizer'] == 'adamw':
        optimizer = optim.AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
    else:
        optimizer = optim.SGD(
            model.parameters(),
            lr=config['lr'],
            momentum=0.9,
            weight_decay=config['weight_decay']
        )

    # 三分类交叉熵损失
    criterion = nn.CrossEntropyLoss()

    # 训练
    model.train()
    for _ in range(epochs):
        for images, labels in train_loader:
            # 最终标签校验（确保是0/1/2）
            assert torch.all((labels >= 0) & (labels < NUM_CLASSES)), \
                f"标签值越界！期望 0-{NUM_CLASSES - 1}，实际: {labels.unique()}"

            images, labels = images.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)

            # 校验输出维度
            assert outputs.shape[1] == NUM_CLASSES, \
                f"模型输出维度错误！期望 {NUM_CLASSES}，实际 {outputs.shape[1]}"

            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # 验证（多分类AUC计算）
    model.eval()
    all_preds = []  # 存储每个样本的类别概率分布 (n_samples, 3)
    all_targets = []  # 存储真实标签 (n_samples,)
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)

            # 计算softmax概率（多分类）
            probs = torch.softmax(outputs, dim=1)
            all_preds.extend(probs.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    # 计算多分类ROC-AUC（One-vs-Rest策略）
    try:
        auc = roc_auc_score(
            all_targets,
            np.array(all_preds),
            multi_class='ovr',  # 多分类AUC核心参数
            average='macro'  # 宏平均，平衡各类别
        )
    except ValueError as e:
        # 处理边界情况（如批次中只有1-2个类别）
        print(f"AUC计算警告: {e}")
        auc = 1.0 / NUM_CLASSES  # 随机猜测的基准值

    return auc


# ===================== BKLA优化器（完全注释，不加载） =====================
# class BKLAOptimizer:
#     """BKLA超参数优化器"""
#
#     def __init__(self, search_space=SEARCH_SPACE):
#         self.mapper = HyperParamMapper(search_space)
#         self.pop_size = BKLA_POP_SIZE
#         self.max_fes = BKLA_MAX_FES
#         self.var_min = BKLA_VAR_MIN
#         self.var_max = BKLA_VAR_MAX
#         self.ebs = BKLA_EBS
#
#         # 初始化种群
#         self.pop_cont = self._initialization(self.pop_size, self.mapper.total_dims)
#         self.pop_indices = [self.mapper.continuous_to_discrete(cont) for cont in self.pop_cont]
#         self.pop_configs = [self.mapper.decode_indices(indices) for indices in self.pop_indices]
#
#         # 适应度与最优值
#         self.fitness = np.full(self.pop_size, np.inf)  # 1 - AUC（最小化目标）
#         self.best_config = {}
#         self.best_auc = 0.0
#         self.fe_count = 0
#
#     def _initialization(self, pop_size, dim):
#         """种群初始化"""
#         return np.random.rand(pop_size, dim) * (self.var_max - self.var_min) + self.var_min
#
#     def _boundary_check(self, x):
#         """边界检查"""
#         x = np.clip(x, self.var_min, self.var_max)
#         return x
#
#     def update_fitness(self, idx, auc_score):
#         """更新适应度并记录最优值"""
#         fitness_val = 1 - auc_score
#         self.fitness[idx] = fitness_val
#         if auc_score > self.best_auc:
#             self.best_auc = auc_score
#             self.best_config = self.pop_configs[idx]
#
#     def evolve(self):
#         """BKLA核心进化逻辑"""
#         new_pop_cont = self.pop_cont.copy()
#         new_pop_indices = self.pop_indices.copy()
#         new_pop_configs = self.pop_configs.copy()
#
#         for i in range(self.pop_size):
#             if self.fe_count >= self.max_fes:
#                 break
#
#             # 随机选择3个不同个体
#             candidates = [j for j in range(self.pop_size) if j != i]
#             a, b, jj = np.random.choice(candidates, 3, replace=False)
#
#             # 计算KLA更新因子
#             q = (self.fitness[i] - self.fitness[jj] + self.ebs) / (
#                     np.abs(self.fitness[i] - self.fitness[jj]) + self.ebs)
#             Q = (self.fitness[i] - self.fitness[a]) / (np.abs(self.fitness[i] - self.fitness[a]) + self.ebs)
#             Q2 = (self.fitness[i] - self.fitness[b]) / (np.abs(self.fitness[i] - self.fitness[b]) + self.ebs)
#
#             # 幂次项
#             q1 = (self.fitness[jj] / (self.fitness[i] + self.ebs)) ** (2 * np.random.rand())
#             Q1 = (self.fitness[a] / (self.fitness[i] + self.ebs)) ** (2 * np.random.rand())
#             Q21 = (self.fitness[b] / (self.fitness[i] + self.ebs)) ** (2 * np.random.rand())
#
#             # 位置更新
#             S1 = q1 * q * np.random.rand(self.mapper.total_dims) * (self.pop_cont[jj] - self.pop_cont[i])
#             S2 = Q * Q1 * np.random.rand(self.mapper.total_dims) * (self.pop_cont[a] - self.pop_cont[i])
#             S3 = Q2 * Q21 * np.random.rand(self.mapper.total_dims) * (self.pop_cont[b] - self.pop_cont[i])
#             S = (np.random.rand() + np.random.rand()) * S1 + \
#                 (np.random.rand() + np.random.rand()) * S2 + \
#                 (np.random.rand() + np.random.rand()) * S3
#
#             # 更新并检查边界
#             new_cont = self._boundary_check(self.pop_cont[i] + S)
#             new_pop_cont[i] = new_cont
#             new_pop_indices[i] = self.mapper.continuous_to_discrete(new_cont)
#             new_pop_configs[i] = self.mapper.decode_indices(new_pop_indices[i])
#
#         # 更新种群
#         self.pop_cont = new_pop_cont
#         self.pop_indices = new_pop_indices
#         self.pop_configs = new_pop_configs


# ===================== 超参数优化算法（仅保留贝叶斯，其余全注释） =====================
# def run_bkla(train_dataset, val_dataset):
#     """运行BKLA超参数搜索"""
#     print("\n=== 运行BKLA-HPO（三分类） ===")
#     bkla = BKLAOptimizer()
#     auc_history = []
#
#     # 初始化种群评估
#     for i in range(bkla.pop_size):
#         if bkla.fe_count >= bkla.max_fes:
#             break
#         config = bkla.pop_configs[i]
#         auc = train_evaluate(config, train_dataset, val_dataset)
#         bkla.update_fitness(i, auc)
#         bkla.fe_count += 1
#         auc_history.append(bkla.best_auc)
#         print(f"初始化 [{i + 1}/{bkla.pop_size}] | AUC: {auc:.4f} | 最优AUC: {bkla.best_auc:.4f}")
#
#     # 进化循环
#     while bkla.fe_count < bkla.max_fes:
#         bkla.evolve()
#         for i in range(bkla.pop_size):
#             if bkla.fe_count >= bkla.max_fes:
#                 break
#             config = bkla.pop_configs[i]
#             gen = bkla.fe_count // bkla.pop_size
#             auc = train_evaluate(config, train_dataset, val_dataset)
#             bkla.update_fitness(i, auc)
#             bkla.fe_count += 1
#             auc_history.append(bkla.best_auc)
#             print(f"进化代次 {gen} | 个体 [{i + 1}/{bkla.pop_size}] | AUC: {auc:.4f} | 最优AUC: {bkla.best_auc:.4f}")
#
#     return bkla.best_config, bkla.best_auc, auc_history


# def random_search(train_dataset, val_dataset):
#     """随机搜索基线（三分类）"""
#     print("\n=== 运行随机搜索（三分类） ===")
#     mapper = HyperParamMapper()
#     best_auc = 0.0
#     best_config = {}
#     auc_history = []
#
#     for fe in range(BASELINE_MAX_FES):
#         config = mapper.random_discrete_config()
#         auc = train_evaluate(config, train_dataset, val_dataset)
#         if auc > best_auc:
#             best_auc = auc
#             best_config = config
#         auc_history.append(best_auc)
#         print(f"随机搜索 [{fe + 1}/{BASELINE_MAX_FES}] | AUC: {auc:.4f} | 最优AUC: {best_auc:.4f}")
#
#     return best_config, best_auc, auc_history


# def ga_search(train_dataset, val_dataset):
#     """遗传算法基线（DEAP，三分类）"""
#     print("\n=== 运行遗传算法（三分类） ===")
#     mapper = HyperParamMapper()
#     dim = mapper.total_dims
#     opt_counts = mapper.opt_counts  # 每个超参数的可选值数量 [5,4,5,1,2]
#
#     # 清理重复定义
#     if 'FitnessMax' in dir(creator):
#         del creator.FitnessMax
#     if 'Individual' in dir(creator):
#         del creator.Individual
#
#     # 创建适应度函数（最大化AUC）
#     creator.create("FitnessMax", base.Fitness, weights=(1.0,))
#     creator.create("Individual", list, fitness=creator.FitnessMax)
#
#     # 工具箱 - 修复核心问题：为每个维度单独设置索引范围
#     toolbox = base.Toolbox()
#
#     # 定义每个维度的随机生成函数（关键修复）
#     def create_individual():
#         """为每个超参数维度生成符合范围的随机索引"""
#         individual = []
#         for cnt in opt_counts:
#             # 每个维度的索引范围是 [0, cnt-1]
#             individual.append(np.random.randint(0, cnt))
#         return creator.Individual(individual)
#
#     toolbox.register("individual", create_individual)
#     toolbox.register("population", tools.initRepeat, list, toolbox.individual)
#
#     # 评估函数
#     def evaluate(individual):
#         config = mapper.decode_indices(individual)
#         auc = train_evaluate(config, train_dataset, val_dataset)
#         return (auc,)
#
#     toolbox.register("evaluate", evaluate)
#     toolbox.register("mate", tools.cxTwoPoint)
#     # 修复变异函数：为每个维度设置对应的上下限
#     toolbox.register("mutate", tools.mutUniformInt,
#                      low=[0] * dim,  # 每个维度下限都是0
#                      up=[cnt - 1 for cnt in opt_counts],  # 每个维度上限是对应可选值数量-1
#                      indpb=0.2)
#     toolbox.register("select", tools.selTournament, tournsize=3)
#
#     # 初始化种群
#     pop = toolbox.population(n=GA_POPSIZE)
#     best_auc = 0.0
#     best_config = {}
#     auc_history = []
#
#     # 进化
#     for gen in range(GA_GENERATIONS):
#         # 评估
#         fitnesses = list(map(toolbox.evaluate, pop))
#         for ind, fit in zip(pop, fitnesses):
#             ind.fitness.values = fit
#             if fit[0] > best_auc:
#                 best_auc = fit[0]
#                 best_config = mapper.decode_indices(ind)
#
#         auc_history.append(best_auc)
#         # 进化操作
#         offspring = toolbox.select(pop, len(pop))
#         offspring = algorithms.varAnd(offspring, toolbox, cxpb=0.5, mutpb=0.1)
#         # 重新评估
#         invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
#         fitnesses = map(toolbox.evaluate, invalid_ind)
#         for ind, fit in zip(invalid_ind, fitnesses):
#             ind.fitness.values = fit
#         pop[:] = offspring
#
#         print(f"遗传算法代次 [{gen + 1}/{GA_GENERATIONS}] | 最优AUC: {best_auc:.4f}")
#
#     return best_config, best_auc, auc_history


def bayesian_optimization(train_dataset, val_dataset):
    """贝叶斯优化基线（Optuna，三分类）"""
    print("\n=== 运行贝叶斯优化（三分类） ===")

    def objective(trial):
        """Optuna目标函数（三分类）"""
        config = {
            'lr': trial.suggest_categorical('lr', SEARCH_SPACE['lr']),
            'weight_decay': trial.suggest_categorical('weight_decay', SEARCH_SPACE['weight_decay']),
            'drop_path': trial.suggest_categorical('drop_path', SEARCH_SPACE['drop_path']),
            'batch_size': trial.suggest_categorical('batch_size', SEARCH_SPACE['batch_size']),
            'optimizer': trial.suggest_categorical('optimizer', SEARCH_SPACE['optimizer'])
        }
        return train_evaluate(config, train_dataset, val_dataset)

    # 创建研究
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=BAYESIAN_N_TRIALS)

    # 提取历史最优AUC曲线
    auc_history = []
    best_auc = 0.0
    for trial in study.trials:
        if trial.value and trial.value > best_auc:
            best_auc = trial.value
        auc_history.append(best_auc)

    print(f"贝叶斯优化最优AUC: {study.best_value:.4f} | 最优配置: {study.best_params}")
    return study.best_params, study.best_value, auc_history


# ===================== 主函数（仅调用贝叶斯优化） =====================
def main():
    # 1. 加载三分类数据集
    print("=== 加载三分类数据集 ===")
    try:
        train_dataset, val_dataset = load_dataset()
    except (FileNotFoundError, ValueError) as e:
        print(f"数据加载失败: {e}")
        return

    # 2. 仅运行贝叶斯优化，其余算法全部注释
    results = {}
    bayes_config, bayes_auc, bayes_history = bayesian_optimization(train_dataset, val_dataset)
    results['bayesian'] = {'config': bayes_config, 'auc': bayes_auc, 'history': bayes_history}

    # 3. 保存贝叶斯优化结果（修改文件名更贴合实际）
    np.save('bayesian_3class_results.npy', results)
    print("\n=== 三分类贝叶斯优化结果已保存到 bayesian_3class_results.npy ===")

    # 4. 打印最终汇总结果
    print("\n=== 三分类贝叶斯优化最终结果 ===")
    for algo, res in results.items():
        print(f"{algo.upper()} 最优AUC = {res['auc']:.4f}")
        print(f"{algo.upper()} 最优超参数配置 = {res['config']}")


if __name__ == '__main__':
    # 安装optuna（如果未安装，取消下面注释运行一次即可）
    # os.system('pip install optuna -i https://pypi.tuna.tsinghua.edu.cn/simple')
    main()