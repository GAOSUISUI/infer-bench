"""性能预测模型与配置推荐（计划书 3.2 第 3 步）。

模型：LightGBM 回归，输入 = 负载特征向量 + 引擎配置 one-hot，输出 = 目标指标预测值。
推荐：对候选配置逐一预测，按目标方向（最小化延迟 / 最大化吞吐）选最优。
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .dataset import featurize

# 目标指标的默认优化方向
MINIMIZE_METRICS = {"ttft_ms_p50", "ttft_ms_p90", "ttft_ms_mean",
                    "tpot_ms_p50", "tpot_ms_p90", "e2e_ms_p50"}
MAXIMIZE_METRICS = {"global_throughput_tok_s", "decode_throughput_tok_s_p50"}


def is_minimize(objective: str, override: bool | None = None) -> bool:
    if override is not None:
        return override
    if objective in MINIMIZE_METRICS:
        return True
    if objective in MAXIMIZE_METRICS:
        return False
    raise ValueError(f"未知目标指标 {objective}，请显式指定 minimize")


class ConfigPredictor:
    """给定负载特征与配置，预测目标指标；进而推荐最优配置。"""

    def __init__(self, configs: list[str], objective: str, minimize: bool):
        self.configs = list(configs)
        self.objective = objective
        self.minimize = minimize
        self.booster: lgb.Booster | None = None

    def _row(self, feature_vec: list[float], config: str) -> list[float]:
        onehot = [1.0 if c == config else 0.0 for c in self.configs]
        return feature_vec + onehot

    def fit(self, samples: list[dict]) -> "ConfigPredictor":
        X, y = [], []
        for s in samples:
            value = s["metrics"][self.objective]
            if value is None:
                continue
            X.append(self._row(featurize(s["features"]), s["config"]))
            y.append(float(value))
        if not X:
            raise ValueError(f"没有可用于训练 {self.objective} 的样本")
        dataset = lgb.Dataset(np.asarray(X, dtype=float), label=np.asarray(y, dtype=float))
        params = {
            "objective": "regression",
            "learning_rate": 0.05, "num_leaves": 15,
            "min_data_in_leaf": 2, "verbose": -1,
        }
        self.booster = lgb.train(params, dataset, num_boost_round=200)
        return self

    def predict(self, features: dict, config: str) -> float:
        assert self.booster is not None, "模型未训练"
        return float(self.booster.predict([self._row(featurize(features), config)])[0])

    def recommend(self, features: dict) -> str:
        preds = {c: self.predict(features, c) for c in self.configs}
        return (min if self.minimize else max)(preds, key=preds.get)
