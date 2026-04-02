import torch

from torchmetrics import Metric
from typing import List, Optional


class BaseIoUMetric(Metric):
    """
    Computes intersection over union at given thresholds
    """
    def __init__(self, thresholds=[0.4, 0.5]):
        super().__init__(dist_sync_on_step=False, compute_on_step=False)

        thresholds = torch.FloatTensor(thresholds)

        self.add_state('thresholds', default=thresholds, dist_reduce_fx='mean')
        self.add_state('tp', default=torch.zeros_like(thresholds), dist_reduce_fx='sum')
        self.add_state('fp', default=torch.zeros_like(thresholds), dist_reduce_fx='sum')
        self.add_state('fn', default=torch.zeros_like(thresholds), dist_reduce_fx='sum')

    def update(self, pred, label):
        pred = pred.detach().sigmoid().reshape(-1)
        label = label.detach().bool().reshape(-1)

        pred = pred[:, None] >= self.thresholds[None]
        label = label[:, None]

        self.tp += (pred & label).sum(0)
        self.fp += (pred & ~label).sum(0)
        self.fn += (~pred & label).sum(0)

    def compute(self):
        thresholds = self.thresholds.squeeze(0)
        ious = self.tp / (self.tp + self.fp + self.fn + 1e-7)

        return {f'@{t.item():.2f}': i.item() for t, i in zip(thresholds, ious)}


class IoUMetric(BaseIoUMetric):
    def __init__(self, label_indices: List[List[int]], min_visibility: Optional[int] = None):
        """
        label_indices:
            transforms labels (c, h, w) to (len(labels), h, w)
            see config/experiment/* for examples

        min_visibility:
            passing "None" will ignore the visibility mask
            otherwise uses visibility values to ignore certain labels
            visibility mask is in order of "increasingly visible" {1, 2, 3, 4, 255 (default)}
            see https://github.com/nutonomy/nuscenes-devkit/blob/master/docs/schema_nuscenes.md#visibility
        """
        super().__init__()

        self.label_indices = label_indices
        self.min_visibility = min_visibility

    def update(self, pred, batch):
        if isinstance(pred, dict):
            pred = pred['bev']                                                              # b c h w

        label = batch['bev']                                                                # b n h w
        label = [label[:, idx].max(1, keepdim=True).values for idx in self.label_indices]
        label = torch.cat(label, 1)                                                         # b c h w

        if self.min_visibility is not None:
            mask = batch['visibility'] >= self.min_visibility
            mask = mask[:, None].expand_as(pred)                                            # b c h w

            pred = pred[mask]                                                               # m
            label = label[mask]                                                             # m

        return super().update(pred, label)

"""class UnobservedIoUMetric(Metric):
    def __init__(self, label_indices: List[List[int]], min_visibility: Optional[int] = None):
        super().__init__()
        self.label_indices = label_indices
        self.min_visibility = min_visibility

        # 初始化交集和并集的累积状态
        self.add_state("intersection", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("union", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, pred, batch):
        if isinstance(pred, dict):
            pred = pred['unob']  # 使用 unobserved 任务的预测结果

        label = batch['unob']  # 使用 unobserved 任务的标签

        # 创建一个掩码以忽略标签值为 128 的像素（无效区域）
        unob_output_sigmoid = pred.argmax(dim=1)
        valid_mask = (label[:, 2, :, :] != 128)

        unob_data_one_hot = torch.full((label.size(0), label.size(2), label.size(3)), 0, device=label.device).long()
        unob_data_one_hot[label[:, 0, :, :] == 255] = 1

        # 计算交集和并集
        intersection_unob = ((unob_output_sigmoid == 0) & (unob_data_one_hot == 0) & valid_mask).sum(dim=[1, 2])
        union_unob = (((unob_output_sigmoid == 0) | (unob_data_one_hot == 0)) & valid_mask).sum(dim=[1, 2])

        # 更新累积状态
        self.intersection += intersection_unob.sum().float()
        self.union += union_unob.sum().float()

    def compute(self):
        # 返回最终的 IoU
        return self.intersection / (self.union + 1e-4)"""

class UnobservedIoUMetric(Metric):
    def __init__(self, label_indices: Optional[List[int]] = None):
        super().__init__()
        self.label_indices = label_indices  # 备用，可忽略
        self.add_state("intersection", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("union",    default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, pred, batch):
        if isinstance(pred, dict):
            pred = pred['unob']

        label = batch['unob']
        label = label.any(dim=-1).long()
        pred_cls = pred.argmax(dim=1)

        # 只关心“不可观测”类 → 假设 argmax 输出 1 表示 unobserved
        # 如果你的类别编号不同，把 1 换成对应编号即可
        pred_unobs = (pred_cls == 1)
        gt_unobs   = (label == 1)

        # 可选：忽略无效区域（例如 255）
        valid = (label != 255)
        pred_unobs = pred_unobs & valid
        gt_unobs   = gt_unobs & valid

        # 交集 / 并集
        intersection = (pred_unobs & gt_unobs).sum()
        union        = (pred_unobs | gt_unobs).sum()

        self.intersection += intersection.float()
        self.union      += union.float()

    def compute(self):
        return self.intersection / (self.union + 1e-4)

