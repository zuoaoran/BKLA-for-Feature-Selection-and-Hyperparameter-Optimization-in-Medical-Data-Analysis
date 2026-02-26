import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import numpy as np
import timm
from sklearn.metrics import roc_auc_score
import os
import warnings

warnings.filterwarnings('ignore')

# 检查CUDA
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))

# ==========================================
# 1. 配置与搜索空间 (Search Space)
# ==========================================
SEARCH_SPACE = {
    'lr': [1e-3, 5e-4, 1e-4, 5e-5, 1e-5],
    'weight_decay': [1e-2, 1e-3, 1e-4, 0],
    'drop_path': [0.0, 0.1, 0.2, 0.3, 0.5],
    'batch_size': [16],
    'optimizer': ['adamw', 'sgd']
}

# 新BKLA参数（对齐MATLAB版逻辑）
POPULATION_SIZE = 5
MAX_FES = POPULATION_SIZE * 10  # 总函数评价次数 = 种群大小 * 迭代代次
VAR_MIN = 0  # 连续值下界
VAR_MAX = 1  # 连续值上界
EBS = np.finfo(np.float64).tiny  # 防止除零的极小值


# ==========================================
# 2. 数据处理 (保持不变)
# ==========================================
def get_transforms():
    """
    定义图片预处理
    Swin Transformer 必须输入 224x224
    """
    return transforms.Compose([
        transforms.Resize((224, 224)),  # 强制缩放到 224x224
        transforms.ToTensor(),  # 转为 Tensor
        # ImageNet 的标准化参数 (Swin 是在 ImageNet 上预训练的，这步很重要)
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


# ==========================================
# 3. 超参数映射工具（新增：连续值→离散超参数）
# ==========================================
class HyperParamMapper:
    def __init__(self, search_space):
        self.search_space = search_space
        self.keys = list(search_space.keys())
        # 记录每个超参数的选项数量
        self.opt_counts = [len(search_space[k]) for k in self.keys]
        self.total_dims = len(self.keys)  # 超参数维度 = 搜索空间键的数量

    def continuous_to_discrete(self, cont_vector):
        """
        将连续值向量转换为离散超参数索引
        cont_vector: [0,1]区间的连续值向量，长度=超参数维度
        return: 离散索引列表，对应每个超参数的选择
        """
        discrete_indices = []
        for i, (key, opt_count) in enumerate(zip(self.keys, self.opt_counts)):
            # 将[0,1]连续值映射到[0, opt_count-1]的整数索引
            cont_val = cont_vector[i]
            idx = int(np.floor(cont_val * opt_count))
            idx = np.clip(idx, 0, opt_count - 1)  # 边界保护
            discrete_indices.append(idx)
        return discrete_indices

    def decode_indices(self, indices):
        """将离散索引解码为超参数配置"""
        config = {}
        for i, k in enumerate(self.keys):
            config[k] = self.search_space[k][indices[i]]
        return config


# ==========================================
# 3. 适配超参数搜索的BKLA算法（基于MATLAB版重构）
# ==========================================
class BKLAOptimizer:
    def __init__(self, search_space, pop_size, max_fes, var_min=0, var_max=1):
        self.mapper = HyperParamMapper(search_space)
        self.pop_size = pop_size
        self.max_fes = max_fes
        self.var_min = var_min
        self.var_max = var_max

        # 初始化连续值种群
        self.pop_cont = self.initialization(pop_size, self.mapper.total_dims, var_max, var_min)
        # 连续值→离散索引→超参数配置
        self.pop_indices = [self.mapper.continuous_to_discrete(cont) for cont in self.pop_cont]
        self.pop_configs = [self.mapper.decode_indices(indices) for indices in self.pop_indices]

        # 适应度（AUC，最大化目标，转换为最小化：1 - AUC）
        self.fitness = np.full(pop_size, np.inf)
        self.best_config = {}
        self.best_auc = 0.0
        self.best_fitness = np.inf

        # 函数评价次数计数
        self.fe_count = 0

    def initialization(self, search_agents_no, dim, ub, lb):
        """种群初始化（MATLAB版initialization）"""
        if np.isscalar(ub):
            X = np.random.rand(search_agents_no, dim) * (ub - lb) + lb
        else:
            X = np.zeros((search_agents_no, dim))
            for i in range(dim):
                X[:, i] = np.random.rand(search_agents_no) * (ub[i] - lb[i]) + lb[i]
        return X

    def boundary_check(self, X):
        """边界检查（MATLAB版boundaryCheck）"""
        if X.ndim == 1:
            X = X.reshape(1, -1)
        FU = X > self.var_max
        FL = X < self.var_min
        X = X * (~(FU + FL)) + self.var_max * FU + self.var_min * FL
        return X.flatten()

    def update_fitness(self, idx, auc_score):
        """更新适应度（最大化AUC → 最小化1-AUC）"""
        fitness_val = 1 - auc_score  # 转换为最小化目标
        self.fitness[idx] = fitness_val
        # 更新全局最优
        if auc_score > self.best_auc:
            self.best_auc = auc_score
            self.best_config = self.pop_configs[idx]
            self.best_fitness = fitness_val

    def evolve(self):
        """BKLA核心进化逻辑（对齐MATLAB版）"""
        new_pop_cont = self.pop_cont.copy()
        new_pop_indices = self.pop_indices.copy()
        new_pop_configs = self.pop_configs.copy()
        new_fitness = self.fitness.copy()

        for i in range(self.pop_size):
            if self.fe_count >= self.max_fes:
                break

            # 随机选择3个不同的个体（排除自身）
            A = np.random.permutation(self.pop_size)
            A = A[A != i]
            a, b, jj = A[0], A[1], A[2]

            # 计算KLA核心更新因子
            numerator_q = (self.fitness[i] - self.fitness[jj]) + EBS
            denominator_q = np.abs(self.fitness[i] - self.fitness[jj]) + EBS
            q = numerator_q / denominator_q

            numerator_Q = (self.fitness[i] - self.fitness[a])
            denominator_Q = np.abs(self.fitness[i] - self.fitness[a]) + EBS
            Q = numerator_Q / denominator_Q

            numerator_Q2 = (self.fitness[i] - self.fitness[b])
            denominator_Q2 = np.abs(self.fitness[i] - self.fitness[b]) + EBS
            Q2 = numerator_Q2 / denominator_Q2

            # 幂次项（2*rand）
            q1 = (self.fitness[jj] / (self.fitness[i] + EBS)) ** (2 * np.random.rand())
            Q1 = (self.fitness[a] / (self.fitness[i] + EBS)) ** (2 * np.random.rand())
            Q21 = (self.fitness[b] / (self.fitness[i] + EBS)) ** (2 * np.random.rand())

            # 计算位置更新步长（连续值）
            S1 = q1 * q * np.random.rand(self.mapper.total_dims) * (self.pop_cont[jj] - self.pop_cont[i])
            S2 = Q * Q1 * np.random.rand(self.mapper.total_dims) * (self.pop_cont[a] - self.pop_cont[i])
            S3 = Q2 * Q21 * np.random.rand(self.mapper.total_dims) * (self.pop_cont[b] - self.pop_cont[i])
            S = (np.random.rand() + np.random.rand()) * S1 + \
                (np.random.rand() + np.random.rand()) * S2 + \
                (np.random.rand() + np.random.rand()) * S3

            # 更新连续值位置并检查边界
            new_cont_pos = self.pop_cont[i] + S
            new_cont_pos = self.boundary_check(new_cont_pos)

            # 连续值→离散索引→超参数配置
            new_indices = self.mapper.continuous_to_discrete(new_cont_pos)
            new_config = self.mapper.decode_indices(new_indices)

            # 记录新种群
            new_pop_cont[i] = new_cont_pos
            new_pop_indices[i] = new_indices
            new_pop_configs[i] = new_config

        # 更新种群
        self.pop_cont = new_pop_cont
        self.pop_indices = new_pop_indices
        self.pop_configs = new_pop_configs
        self.fitness = new_fitness


# ==========================================
# 4. 训练与评估函数 (保持不变)
# ==========================================
def train_evaluate(config, train_loader, val_loader, device):
    # 创建模型
    model = timm.create_model(
        'swin_tiny_patch4_window7_224',
        pretrained=True,
        num_classes=2,  # 二分类：COVID vs Non-COVID
        drop_path_rate=config['drop_path']
    ).to(device)

    # 定义优化器
    if config['optimizer'] == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'])
    else:
        optimizer = optim.SGD(model.parameters(), lr=config['lr'], momentum=0.9, weight_decay=config['weight_decay'])

    criterion = nn.CrossEntropyLoss()

    # 搜索阶段只跑少量 Epoch (比如 3) 以节省时间
    # 最终论文实验时，用搜索到的最佳参数跑 50-100 Epoch
    EPOCHS = 1

    for epoch in range(EPOCHS):
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

    # 验证
    model.eval()
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            # Softmax 取类别 1 (COVID) 的概率
            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_preds.extend(probs.cpu().numpy())
            all_targets.extend(labels.cpu().numpy())

    try:
        auc = roc_auc_score(all_targets, all_preds)
    except ValueError:
        # 如果 batch 太小导致只有一类样本，AUC 会报错，给个默认低分
        auc = 0.5

    return auc


# ==========================================
# 5. 主程序 (适配新BKLA)
# ==========================================
if __name__ == '__main__':
    # 设定设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 数据路径
    DATA_DIR = r'D:\python\pythonProject\test_neu5gc\BKLA\image'

    if not os.path.exists(DATA_DIR):
        print(f"Error: 路径 {DATA_DIR} 不存在，请修改代码中的 DATA_DIR 变量！")
        exit()

    print("Loading images from folders...")

    # 1. 加载数据
    full_dataset = datasets.ImageFolder(root=DATA_DIR, transform=get_transforms())
    print(f"Found {len(full_dataset)} images. Classes: {full_dataset.class_to_idx}")

    # 划分训练集和验证集 (80% 训练, 20% 验证)
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])

    # 2. 初始化BKLA优化器
    bkla = BKLAOptimizer(SEARCH_SPACE, POPULATION_SIZE, MAX_FES, VAR_MIN, VAR_MAX)

    print(">>> Start BKLA-HPO Search for Swin Transformer...")
    print(f"Total Function Evaluations: {MAX_FES}, Population Size: {POPULATION_SIZE}")

    # 3. 初始化种群适应度
    for i in range(POPULATION_SIZE):
        config = bkla.pop_configs[i]
        print(f"\nInitial Population [{i + 1}/{POPULATION_SIZE}] Config: {config}")

        # 创建DataLoader
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)

        # 训练评估
        auc = train_evaluate(config, train_loader, val_loader, device)
        bkla.update_fitness(i, auc)
        bkla.fe_count += 1

        print(f"  -> AUC: {auc:.4f}, Best AUC so far: {bkla.best_auc:.4f}")

    # 4. BKLA进化循环
    while bkla.fe_count < MAX_FES:
        # 进化生成新种群
        bkla.evolve()

        # 评估新种群
        for i in range(POPULATION_SIZE):
            if bkla.fe_count >= MAX_FES:
                break

            config = bkla.pop_configs[i]
            gen_num = (bkla.fe_count) // POPULATION_SIZE + 1
            print(f"\nGeneration {gen_num} - Net [{i + 1}/{POPULATION_SIZE}] Config: {config}")

            # 创建DataLoader
            train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, num_workers=0)
            val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], shuffle=False, num_workers=0)

            # 训练评估
            auc = train_evaluate(config, train_loader, val_loader, device)
            bkla.update_fitness(i, auc)
            bkla.fe_count += 1

            print(f"  -> AUC: {auc:.4f}, Best AUC so far: {bkla.best_auc:.4f}")

        # 打印代次最优
        current_gen_best_auc = 1 - np.min(bkla.fitness)
        print(f"\n=== Generation {gen_num} Best AUC: {current_gen_best_auc:.4f} ===")

    # 5. 输出最终结果
    print("\n========================================")
    print(f"SEARCH FINISHED.")
    print(f"Best AUC: {bkla.best_auc:.4f}")
    print(f"Best Hyperparameters: {bkla.best_config}")
    print("========================================")