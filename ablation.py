import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import time

# 导入你主程序中的核心组件
# 假设你的主程序文件名为 main_3class.py
from main import (
    load_dataset, train_evaluate, BKLAOptimizer,
    HyperParamMapper, SEARCH_SPACE, BKLA_POP_SIZE, BKLA_MAX_FES
)


# ===================== 消融变体定义 =====================

class AblationBKLA(BKLAOptimizer):
    def __init__(self, mode="full", custom_space=None):
        # 允许替换搜索空间（用于变体2）
        space = custom_space if custom_space else SEARCH_SPACE
        super().__init__(search_space=space)
        self.mode = mode

    def evolve(self):
        """覆盖进化逻辑以实现消融"""
        if self.mode == "random_update":
            # 消融3：移除BKLA公式，改为纯随机位置更新
            for i in range(self.pop_size):
                self.pop_cont[i] = np.random.rand(self.mapper.total_dims)

        elif self.mode == "no_mapping":
            # 消融1：移除连续-离散平滑映射，强制在离散点上“跳跃”
            # 我们通过对更新后的连续值立即取整并重置回 pop_cont 来模拟
            super().evolve()  # 先按标准公式演化
            for i in range(self.pop_size):
                # 强制离散化：将连续坐标拉回到离散格子中心
                indices = self.mapper.continuous_to_discrete(self.pop_cont[i])
                # 反向推导回连续空间的“格子”位置
                self.pop_cont[i] = (np.array(indices) + 0.5) / np.array(self.mapper.opt_counts)
        else:
            # 完整版 BKLA
            super().evolve()

        # 同步更新索引和配置
        self.pop_indices = [self.mapper.continuous_to_discrete(cont) for cont in self.pop_cont]
        self.pop_configs = [self.mapper.decode_indices(indices) for indices in self.pop_indices]


# ===================== 实验执行引擎 =====================

def run_single_ablation(mode, label, train_ds, val_ds, custom_space=None):
    print(f"\n>>> 启动消融任务: {label}")
    # 使用你主程序定义的常量
    opt = AblationBKLA(mode=mode, custom_space=custom_space)
    history = []

    # 1. 初始评估
    for i in range(opt.pop_size):
        if opt.fe_count >= opt.max_fes: break
        auc = train_evaluate(opt.pop_configs[i], train_ds, val_ds)
        opt.update_fitness(i, auc)
        opt.fe_count += 1
        history.append(opt.best_auc)

    # 2. 进化评估
    while opt.fe_count < opt.max_fes:
        opt.evolve()
        for i in range(opt.pop_size):
            if opt.fe_count >= opt.max_fes: break
            auc = train_evaluate(opt.pop_configs[i], train_ds, val_ds)
            opt.update_fitness(i, auc)
            opt.fe_count += 1
            history.append(opt.best_auc)
            print(f"  {label} | FE {opt.fe_count}/{opt.max_fes} | Best AUC: {opt.best_auc:.4f}")

    return {'history': history, 'best_auc': opt.best_auc, 'config': opt.best_config}


# ===================== 主函数 =====================

if __name__ == '__main__':
    # 环境准备
    torch.cuda.empty_cache()
    train_ds, val_ds = load_dataset()

    # 定义通用搜索空间（用于变体2对比）
    GENERIC_SPACE = {
        'lr': [1e-2, 1e-5],
        'weight_decay': [1e-1, 0],
        'drop_path': [0.0, 0.8],
        'batch_size': [16],
        'optimizer': ['sgd', 'adamw']
    }

    # 实验矩阵
    experiments = [
        ("Proposed BKLA", "full", None),
        ("w/o Mapping", "no_mapping", None),
        ("w/o Medical Space", "full", GENERIC_SPACE),
        ("w/o BKLA Logic", "random_update", None)
    ]

    ablation_results = {}

    for label, mode, space in experiments:
        res = run_single_ablation(mode, label, train_ds, val_ds, custom_space=space)
        ablation_results[label] = res

    # 保存结果
    np.save('ablation_3class_results.npy', ablation_results)

    # --- 可视化 ---
    plt.figure(figsize=(10, 6))
    colors = ['#D62728', '#1F77B4', '#2CA02C', '#7F7F7F']
    markers = ['o', 's', '^', 'x']

    for i, (label, res) in enumerate(ablation_results.items()):
        plt.plot(res['history'], label=label, color=colors[i],
                 marker=markers[i], markevery=max(1, len(res['history']) // 5),
                 linewidth=2, markersize=8)

    plt.title("Ablation Study on BKLA Components (Three-Class)", fontsize=14)
    plt.xlabel("Function Evaluations (FEs)", fontsize=12)
    plt.ylabel("Best AUC Score", fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("ablation_comparison.png", dpi=300)
    plt.show()

    print("\n=== 消融实验总结 ===")
    for label, res in ablation_results.items():
        print(f"{label}: Final Best AUC = {res['best_auc']:.4f}")