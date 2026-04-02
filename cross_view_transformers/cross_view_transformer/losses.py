import torch
import logging
import cv2
from fvcore.nn import sigmoid_focal_loss
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class SigmoidFocalLoss(torch.nn.Module):
    def __init__(
        self,
        alpha=-1.0,
        gamma=2.0,
        reduction='mean'
    ):
        super().__init__()

        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, label):
        return sigmoid_focal_loss(pred, label, self.alpha, self.gamma, self.reduction)


class BinarySegmentationLoss(SigmoidFocalLoss):
    def __init__(
        self,
        label_indices=None,
        min_visibility=None,
        alpha=-1.0,
        gamma=2.0
    ):
        super().__init__(alpha=alpha, gamma=gamma, reduction='none')

        self.label_indices = label_indices
        self.min_visibility = min_visibility

    def forward(self, pred, batch):
        if isinstance(pred, dict):
            pred = pred['bev']

        label = batch['bev']
        if self.label_indices is not None:
            label = [label[:, idx].max(1, keepdim=True).values for idx in self.label_indices]
            label = torch.cat(label, 1)

        loss = super().forward(pred, label)

        if self.min_visibility is not None:
            mask = batch['visibility'] >= self.min_visibility
            loss = loss[mask[:, None]]

        return loss.mean()




class CenterLoss(SigmoidFocalLoss):
    def __init__(
        self,
        min_visibility=None,
        alpha=-1.0,
        gamma=2.0
    ):
        super().__init__(alpha=alpha, gamma=gamma, reduction='none')

        self.min_visibility = min_visibility

    def forward(self, pred, batch):
        pred = pred['center']
        label = batch['center']
        loss = super().forward(pred, label)

        if self.min_visibility is not None:
            mask = batch['visibility'] >= self.min_visibility
            loss = loss[mask[:, None]]

        return loss.mean()

class BinaryCrossEntropyLoss(torch.nn.Module):
    def __init__(self, min_visibility=None):
        super().__init__()
        self.min_visibility = min_visibility

    def compute_boundary_mask_canny(self, binary_mask):
        boundary_masks = []
        for mask in binary_mask.cpu().numpy():
            # 转换为 uint8 格式以便 OpenCV 处理
            mask_uint8 = mask.astype('uint8')
            # 使用 Canny 算子检测边缘
            edges = cv2.Canny(mask_uint8, 50, 150)
            # 将边缘结果归一化为 0 和 1
            boundary_mask = torch.tensor(edges / 255.0, device=binary_mask.device, dtype=torch.float32)
            boundary_masks.append(boundary_mask)

        # 将所有样本堆叠成批量维度
        return torch.stack(boundary_masks, dim=0)

    def weighted_cross_entropy_loss(self, pred, target, boundary_mask=0, ignore_index=255):
        criterion = torch.nn.CrossEntropyLoss(ignore_index=ignore_index, reduction='none')
        loss = criterion(pred, target)
        loss = loss * (1 + boundary_mask * 0)  # 边界区域的损失加权
        return loss.mean()

    """def forward(self, pred, batch):
        pred = pred['unob']
        #print(pred.shape)
        # Permute the batch to match the expected shape
        batch['unob'] = batch['unob'].permute(0, 3, 1, 2)  # Shape: [batch_size, channels, H, W]
        label = batch['occ']  # Label has values for observable, unobservable, and invalid areas
        #target = torch.full((label.size(0), label.size(2), label.size(3)), 0, device=label.device).long()
        #target[label[:, 0, :, :] == 255] = 1
        #target[label[:, 2, :, :] == 128] = 255

        #binary_mask = (label[:, 0, :, :] == 255).float()  # 类1是道路，二值化掩码

        # 使用 Canny 算子计算边界掩码
        #boundary_mask = self.compute_boundary_mask_canny(binary_mask)

        # 计算带权重的损失
        loss = self.weighted_cross_entropy_loss(pred, target, boundary_mask)
        return loss"""

    def forward(self, pred, batch):
        pred = pred['unob']  # [B, C, H, W]
        label = batch['unob']  # 假设 [B, H, W] 0/1 或 0-255
        label = label.any(dim=-1).long()  # [B, H, W]  0/1
        #loss = F.cross_entropy(pred, label, ignore_index=255)
        # 统一尺寸 & 类型
        if label.dim() == 4 and label.shape[1] == 1:
            label = label.squeeze(1)  # [B, 1, H, W] -> [B, H, W]
        label = label.long()  # CrossEntropy 要 int64

        # 二分类 CrossEntropy
        loss = F.cross_entropy(pred, label, weight=None, ignore_index=255)
        return loss


class MultipleLoss(torch.nn.ModuleDict):
    """
    losses = MultipleLoss({'bce': torch.nn.BCEWithLogitsLoss(), 'bce_weight': 1.0})
    loss, unweighted_outputs = losses(pred, label)
    """
    def __init__(self, modules_or_weights):
        modules = dict()
        weights = dict()

        # Parse only the weights
        for key, v in modules_or_weights.items():
            if isinstance(v, float):
                weights[key.replace('_weight', '')] = v

        # Parse the loss functions
        for key, v in modules_or_weights.items():
            if not isinstance(v, float):
                modules[key] = v

                # Assign weight to 1.0 if not explicitly set.
                if key not in weights:
                    logger.warn(f'Weight for {key} was not specified.')
                    weights[key] = 1.0

        assert modules.keys() == weights.keys()

        super().__init__(modules)

        self._weights = weights

    def forward(self, pred, batch):
        outputs = {k: v(pred, batch) for k, v in self.items()}
        total = sum(self._weights[k] * o for k, o in outputs.items())

        return total, outputs

