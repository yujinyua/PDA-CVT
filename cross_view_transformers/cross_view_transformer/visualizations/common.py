import torch
import numpy as np
import cv2
import torch.nn.functional as F

from matplotlib.pyplot import get_cmap

# many colors from
# https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/utils/color_map.py
COLORS = {
    # static
    'lane': (110, 110, 110),
    'road_segment': (90, 90, 90),

    # dividers
    'road_divider': (255, 200, 0),
    'lane_divider': (130, 130, 130),

    # dynamic
    'car': (255, 158, 0),
    'truck': (255, 99, 71),
    'bus': (255, 127, 80),
    'trailer': (255, 140, 0),
    'construction': (233, 150, 70),
    'pedestrian': (0, 0, 230),
    'motorcycle': (255, 61, 99),
    'bicycle': (220, 20, 60),

    'nothing': (200, 200, 200)
}


def colorize(x, colormap=None):
    """
    x: (h w) np.uint8 0-255
    colormap
    """
    try:
        return (255 * get_cmap(colormap)(x)[..., :3]).astype(np.uint8)
    except:
        pass

    if x.dtype == np.float32:
        x = (255 * x).astype(np.uint8)

    if colormap is None:
        return x[..., None].repeat(3, 2)

    return cv2.applyColorMap(x, getattr(cv2, f'COLORMAP_{colormap.upper()}'))


def get_colors(semantics):
    return np.array([COLORS[s] for s in semantics], dtype=np.uint8)


def to_image(x):
    return (255 * x).byte().cpu().numpy().transpose(1, 2, 0)


def greyscale(x):
    return (255 * x.repeat(3, 2)).astype(np.uint8)


def resize(src, dst=None, shape=None, idx=0):
    if dst is not None:
        ratio = dst.shape[idx] / src.shape[idx]
    elif shape is not None:
        ratio = shape[idx] / src.shape[idx]

    width = int(ratio * src.shape[1])
    height = int(ratio * src.shape[0])

    return cv2.resize(src, (width, height), interpolation=cv2.INTER_CUBIC)


class BaseViz:
    SEMANTICS = []

    def __init__(self, label_indices=None, colormap='inferno'):
        self.label_indices = label_indices
        self.colors = get_colors(self.SEMANTICS)
        self.colormap = colormap

    def visualize_pred(self, bev, pred, threshold=None):
        # print(bev.shape)
        # print(pred.shape)
        if isinstance(bev, torch.Tensor):
            bev = bev.cpu().numpy().transpose(1, 2, 0)

        if isinstance(pred, torch.Tensor):
            pred = pred.cpu().numpy().transpose(1, 2, 0)

        if self.label_indices is not None:
            bev = [bev[..., idx].max(-1) for idx in self.label_indices]
            bev = np.stack(bev, -1)

        if threshold is not None:
            pred = (pred > threshold).astype(np.float32)

        # result = colorize((255 * pred.squeeze(2)).astype(np.uint8), self.colormap)
        #binary = (pred.squeeze(2) * 255).astype(np.uint8)

        # 用 OpenCV 再二值化一次，确保干净
        #_, binary = cv2.threshold(binary, 127, 255, cv2.THRESH_BINARY)

        # 灰度转三通道
        #result = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)
        result = colorize((255 * pred.squeeze(2)).astype(np.uint8), self.colormap)

        return result

    """def visualize_unob_with_road(self, pred_unob, pred_road, unob_label):
        device = pred_unob.device
        _, H, W = pred_unob.shape

        unob_softmax = torch.softmax(pred_unob, dim=0)
        unob_pred = unob_softmax.argmax(dim=0)  # (H, W)

        # 初始化黑色图（uint8）
        vis = torch.zeros((H, W), dtype=torch.uint8, device=device)

        # 道路概率 → 二值化 (阈值可调，比如 0.5)
        road_prob = torch.sigmoid(pred_road.squeeze(0))  # (H, W)
        road_binary = (road_prob > 0.5).to(torch.uint8) * 255  # 0 或 255

        # 在可观测区域内叠加道路二值图
        vis[unob_pred == 1] = road_binary[unob_pred == 1]

        # ---- 添加灰色（128）无效区域 ----
        invalid_mask = (unob_label[2] == 128).to(device)

        # 转 3 通道
        vis_rgb = vis.unsqueeze(0).repeat(3, 1, 1)  # (3, H, W)

        # 无效区域设为灰色
        vis_rgb[:, invalid_mask] = 128

        return vis_rgb.permute(1, 2, 0).cpu().numpy()"""

    def visualize_unob_with_road(self, pred_unob, pred_road, unob_label):
        #print(unob_label.shape)
        device = pred_unob.device
        _, H, W = pred_unob.shape

        # 可观测性预测
        unob_softmax = torch.softmax(pred_unob, dim=0)
        unob_pred = unob_softmax.argmax(dim=0)  # 0=不可观测, 1=可观测

        # 初始化黑色背景
        vis = torch.zeros((H, W), dtype=torch.uint8, device=device)
        vis[unob_pred == 1] = 255  # 可观测区域白色

        # 无效区域
        invalid_mask = (unob_label[..., 2] == 128).to(device)
        print(invalid_mask.shape)

        # 转成 3 通道
        vis_rgb = vis.unsqueeze(0).repeat(3, 1, 1)  # (3, H, W)


        # 当前灰色掩码和黑色掩码
        gray_mask = invalid_mask
        black_mask = (vis_rgb[0] == 0) & (vis_rgb[1] == 0) & (vis_rgb[2] == 0) & (~gray_mask)

        # 定义颜色 (列向量方便广播)
        color_black = torch.tensor([0, 0, 0], device=device, dtype=torch.uint8)[:, None]
        color_gray = torch.tensor([128, 128, 128], device=device, dtype=torch.uint8)[:, None]

        # 交换灰色和黑色
        vis_rgb[:, gray_mask] = color_black.expand(-1, gray_mask.sum())
        vis_rgb[:, black_mask] = color_gray.expand(-1, black_mask.sum())

        return vis_rgb.permute(1, 2, 0).cpu().numpy()

    def visualize_unob(self, pred):
        C, H, W = pred.shape
        softmax_output = torch.softmax(pred, dim=0)  # 使用 softmax 处理输出
        unob_pred = softmax_output.argmax(dim=0)  # 选取最高概率的类别作为最终预测

        # 创建一个 RGB 图像，初始全黑 (3, H, W)
        rgb_vis = torch.zeros((3, H, W), dtype=torch.uint8)

        # 将可观测区域映射为白色 (255, 255, 255)
        rgb_vis[0][unob_pred == 1] = 255
        rgb_vis[1][unob_pred == 1] = 255
        rgb_vis[2][unob_pred == 1] = 255
        rgb_vis = rgb_vis.permute(1, 2, 0).cpu().numpy()
        return rgb_vis

    def visualize_unobversed(self, unob):
        if isinstance(unob, torch.Tensor):
            unob = unob.cpu().numpy()

        result = unob.copy()

        # 可观测区域 (255, 0, 0) → 白色
        obs_mask = (unob[..., 0] == 255) & (unob[..., 1] == 0) & (unob[..., 2] == 0)
        result[obs_mask] = [255, 255, 255]

        # 无效区域 (0, 0, 128) → 黑色（原灰色换成黑色）
        invalid_mask = (unob[..., 0] == 0) & (unob[..., 1] == 0) & (unob[..., 2] == 128)
        result[invalid_mask] = [0, 0, 0]

        # 黑色 (0, 0, 0) → 灰色（原黑色换成灰色）
        black_mask = (unob[..., 0] == 0) & (unob[..., 1] == 0) & (unob[..., 2] == 0)
        result[black_mask] = [128, 128, 128]

        return result

    def vis_occ(self, occ, unob):
        if isinstance(occ, torch.Tensor):
            occ = occ.cpu().numpy()
        if isinstance(unob, torch.Tensor):
            unob = unob.cpu().numpy()
        occ_single = occ.any(axis=-1)  # (200,200,16) → (200,200)

        H, W = occ_single.shape
        occ_vis = np.zeros((H, W, 3), dtype=np.uint8)

        occ_black_mask = (occ_single == 0)  # occ黑色区域
        occ_non_black_mask = (occ_single > 0)  # occ非黑色区域

        # 赋值颜色
        occ_vis[occ_black_mask] = [128, 128, 128]  # 黑色→灰色
        occ_vis[occ_non_black_mask] = [255, 255, 255]  # 非黑色遮挡区域→红色（可自定义）

        # -------------------------- 第三步：叠加 unob 的无效区域 --------------------------
        # 提取 unob 的无效区域掩码（沿用你之前的无效区域判断规则：(0,0,128)）
        unob_invalid_mask = (unob[..., 0] == 0) & (unob[..., 1] == 0) & (unob[..., 2] == 128)

        # 叠加无效区域：将 unob 无效区域设为黑色，覆盖之前的颜色
        occ_vis[unob_invalid_mask] = [0, 0, 0]

        return occ_vis

    def visualize_bev(self, bev):
        if isinstance(bev, torch.Tensor):
            bev = bev.cpu().numpy().transpose(1, 2, 0)

        h, w, c = bev.shape

        assert c == len(self.SEMANTICS)

        # Prioritize higher class labels
        eps = (1e-5 * np.arange(c))[None, None]
        idx = (bev + eps).argmax(axis=-1)
        val = np.take_along_axis(bev, idx[..., None], -1)

        # Spots with no labels are light grey
        empty = np.uint8(COLORS['nothing'])[None, None]

        result = (val * self.colors[idx]) + ((1 - val) * empty)
        result = np.uint8(result)

        return result

    """def visualize_bev(self, bev):
        if isinstance(bev, torch.Tensor):
            bev = bev.cpu().numpy().transpose(1, 2, 0)  # (H, W, C)

        h, w, c = bev.shape
        assert c == len(self.SEMANTICS)

        # 取前四个通道 (lane, road_segment, road_divider, lane_divider)
        road_related = bev[..., :4]  # (H, W, 4)

        # 合成一个 mask，这里用 max 确保只要有一个类别为正就算道路
        road_mask = road_related.max(axis=-1)  # (H, W)

        # 归一化到 [0, 255]
        road_mask = (road_mask * 255).astype(np.uint8)

        # 二值化
        _, binary = cv2.threshold(road_mask, 127, 255, cv2.THRESH_BINARY)

        # 转三通道，方便可视化
        binary_3ch = cv2.cvtColor(binary, cv2.COLOR_GRAY2RGB)

        return binary_3ch"""

    def visualize_custom(self, batch, pred, b):
        return []

    @torch.no_grad()
    def visualize(self, batch, pred=None, b_max=8, **kwargs):
        bev = batch['bev']
        unobserved = batch['unob']
        occ = batch['occ']
        print(occ.shape)
        # print(unobserved.shape)
        batch_size = bev.shape[0]

        for b in range(min(batch_size, b_max)):
            if pred is not None:
                right = self.visualize_pred(bev[b], pred['bev'][b].sigmoid())
                #print(pred['unob'].shape)
                unob_vis = self.visualize_unob_with_road(pred['unob'][b], pred['bev'][b], unobserved[b])

                right = np.hstack((right, unob_vis))
            else:
                right = self.visualize_bev(bev[b])
            unob_vis = self.visualize_unobversed(unobserved[b])
            right = np.hstack((right, unob_vis))
            occ_vis = self.vis_occ(occ[b], unobserved[b])
            right = np.hstack((right, occ_vis))
            roadkeshi = self.visualize_bev(bev[b])
            right = np.hstack((right, roadkeshi))
            right = [right] + self.visualize_custom(batch, pred, b)
            right = [x for x in right if x is not None]
            right = np.hstack(right)

            image = None if not hasattr(batch.get('image'), 'shape') else batch['image']

            if image is not None:
                imgs = [to_image(image[b][i]) for i in range(image.shape[1])]

                if len(imgs) == 6:
                    a = np.hstack(imgs[:3])
                    b = np.hstack(imgs[3:])
                    left = resize(np.vstack((a, b)), right)
                else:
                    left = np.hstack([resize(x, right) for x in imgs])

                yield np.hstack((left, right))
            else:
                yield right

    def __call__(self, batch=None, pred=None, **kwargs):
        return list(self.visualize(batch=batch, pred=pred, **kwargs))