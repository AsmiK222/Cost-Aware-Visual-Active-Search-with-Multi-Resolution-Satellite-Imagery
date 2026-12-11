"""Stage 1 stand-in for the BeliefModule (execution plan 5.6): "last observation wins".

p_map starts as the LR score; each paid look replaces that tile's value with the new score.
Uncertainty = binary entropy of p. No spatial spreading. P2 replaces this with the learned
fusion module; this simple version is also one of the fusion-ablation variants.
"""
import numpy as np


def binary_entropy(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))).astype(np.float32)


class NaiveBelief:
    def reset(self, grid_shape, lr_scores):
        self.grid_shape = tuple(int(x) for x in grid_shape)
        self.p = np.asarray(lr_scores, dtype=np.float32).copy()

    def update(self, tile_id, tier, score):
        self.p[int(tile_id)] = float(score)

    def maps(self):
        return self.p.copy(), binary_entropy(self.p)
