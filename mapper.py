import numpy as np
from config import SEARCH_SPACE

class HyperParamMapper:
    def __init__(self, search_space=SEARCH_SPACE):
        self.search_space = search_space
        self.keys = list(search_space.keys())
        self.opt_counts = [len(search_space[k]) for k in self.keys]
        self.total_dims = len(self.keys)

    def continuous_to_discrete(self, cont_vector):
        """连续值→离散索引（均匀分桶量化）"""
        discrete_indices = []
        for i, (key, opt_count) in enumerate(zip(self.keys, self.opt_counts)):
            cont_val = cont_vector[i]
            idx = int(np.floor(cont_val * opt_count))
            idx = np.clip(idx, 0, opt_count - 1)
            discrete_indices.append(idx)
        return discrete_indices

    def decode_indices(self, indices):
        """离散索引→超参数配置"""
        config = {}
        for i, k in enumerate(self.keys):
            config[k] = self.search_space[k][indices[i]]
        return config

    def random_discrete_config(self):
        """生成随机离散配置（用于基线算法）"""
        indices = [np.random.randint(0, cnt) for cnt in self.opt_counts]
        return self.decode_indices(indices)