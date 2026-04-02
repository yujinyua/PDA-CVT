import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align
import os

from einops import rearrange, repeat
from torchvision.models.resnet import Bottleneck
from typing import List


ResNetBottleNeck = lambda c: Bottleneck(c, c // 4)


def cart2polar(polar_bev_shape, rec_bev_shape):
    # From cartesian coordinate to polar coordinate
    R, C = polar_bev_shape
    delta = 2 * math.pi / C
    base_point_x = torch.tile(torch.arange(0, rec_bev_shape) / (rec_bev_shape - 1), (rec_bev_shape, 1))
    base_point_x = (base_point_x - 0.5) * 2 ** 0.5
    base_point_y = base_point_x.T.flip(0)
    base_point_r = torch.sqrt(torch.square(base_point_x) + torch.square(base_point_y))
    base_point_r = (base_point_r * (R + 1) - 1) / R
    tan = base_point_y / base_point_x
    ind_neg = base_point_x < 0.
    ind_pn = torch.logical_and(~ind_neg, base_point_y < 0.)
    ind_pp = torch.logical_and(~ind_neg, ~ind_pn)
    base_point_c = torch.atan(tan) * ind_pp + \
                   (torch.atan(tan) + 2 * math.pi) * ind_pn + \
                   (torch.atan(tan) + math.pi) * ind_neg
    base_point_c = base_point_c / delta / C
    base_point = torch.stack([base_point_c, base_point_r], dim=-1) * 2 - 1
    return base_point

# def bev_partition_polar():
#     R = 50
#     C = 36
#     num_partitions = 6
#     idx_range_for_each_partition = [[12, 18],
#                                     [6, 12],
#                                     [0, 6],
#                                     [18, 24],
#                                     [24, 32],
#                                     [32, 36]]
#     bev_partition = torch.zeros((num_partitions, R, C))
#     # R dimension should be consistent, C dimension should be indexed
#     for idx_parti in range(num_partitions):
#         bev_partition[idx_parti, :, idx_range_for_each_partition[idx_parti][0]:idx_range_for_each_partition[idx_parti][1]] = 1
#
#     bev_partition = bev_partition[None]
#     bev_partition = bev_partition.type(torch.bool)
#
#     return bev_partition


def bev_merge(tokens, partition):
    '''
    tokens size: (b, n, Q, d)
    partition size: (b, n, H, W)
    the idea is to reconstruct the image/feature map from multi-view tokens
    return size: (b, d, H, W)
    '''
    b, n, Q, d = tokens.shape
    _, _, H, W = partition.shape
    partition_idx = partition.nonzero().to(tokens)
    partition_idx = partition_idx.long()
    partition_idx = (partition_idx[:, 0], partition_idx[:, 1], partition_idx[:, 2], partition_idx[:, 3])
    bev = torch.zeros(b, n, H, W, d).to(tokens)
    bev.index_put_(partition_idx, tokens.reshape((b*Q*n, d)))

    partition_float = partition.float()
    bev_merged = torch.sum(bev, dim=1, keepdim=False)
    overlay = torch.sum(partition_float, dim=1, keepdim=False)[...,None]
    bev_merged = bev_merged / overlay
    bev_merged = rearrange(bev_merged, 'b H W d -> b d H W')

    return bev_merged


def new_E_from_roll_pitch(E, roll, pitch):
    roll = torch.pi/180*roll
    pitch = torch.pi/180*pitch
    T_W_to_V = torch.stack((torch.cos(pitch), torch.sin(pitch)*torch.sin(roll),torch.sin(pitch)*torch.cos(roll), torch.zeros_like(roll).to(roll),
                            torch.zeros_like(roll).to(roll), torch.cos(roll), -torch.sin(roll), torch.zeros_like(roll).to(roll),
                            -torch.sin(pitch), torch.cos(pitch)*torch.sin(roll), torch.cos(pitch)*torch.cos(roll), torch.zeros_like(roll).to(roll),
                            torch.zeros_like(roll).to(roll), torch.zeros_like(roll).to(roll), torch.zeros_like(roll).to(roll), torch.ones_like(roll).to(roll),), dim=0)
    T_W_to_V = rearrange(T_W_to_V, '(h w) c -> h w c', h=4)
    T_W_to_V = torch.permute(T_W_to_V, (2, 0, 1))

    T_V_to_W = torch.linalg.inv(T_W_to_V)
    E_new = torch.einsum('b n H W, b W h -> b n H h', E, T_V_to_W)

    return E_new


def generate_grid(height: int, width: int):
    xs = torch.linspace(0, 1, width)
    ys = torch.linspace(0, 1, height)

    indices = torch.stack(torch.meshgrid((xs, ys), indexing='xy'), 0)       # 2 h w
    indices = F.pad(indices, (0, 0, 0, 0, 0, 1), value=1)                   # 3 h w
    indices = indices[None]                                                 # 1 3 h w

    return indices


def get_view_matrix(h=200, w=200, h_meters=100.0, w_meters=100.0, offset=0.0):
    """
    copied from ..data.common but want to keep models standalone
    """
    sh = h / h_meters
    sw = w / w_meters

    return [
        [ 0., -sw,          w/2.],
        [-sh,  0., h*offset+h/2.],
        [ 0.,  0.,            1.]
    ]


class Normalize(nn.Module):
    def __init__(self, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        super().__init__()

        self.register_buffer('mean', torch.tensor(mean)[None, :, None, None], persistent=False)
        self.register_buffer('std', torch.tensor(std)[None, :, None, None], persistent=False)

    def forward(self, x):
        return (x - self.mean) / self.std


class RandomCos(nn.Module):
    def __init__(self, *args, stride=1, padding=0, **kwargs):
        super().__init__()

        linear = nn.Conv2d(*args, **kwargs)

        self.register_buffer('weight', linear.weight)
        self.register_buffer('bias', linear.bias)
        self.kwargs = {
            'stride': stride,
            'padding': padding,
        }

    def forward(self, x):
        return torch.cos(F.conv2d(x, self.weight, self.bias, **self.kwargs))


class BEVEmbedding(nn.Module):
    def __init__(
        self,
        dim: int,
        sigma: int,
        bev_height: int,
        bev_width: int,
        h_meters: int,
        w_meters: int,
        offset: int,
        decoder_blocks: list,
    ):
        """
        Only real arguments are:

        dim: embedding size
        sigma: scale for initializing embedding

        The rest of the arguments are used for constructing the view matrix.

        In hindsight we should have just specified the view matrix in config
        and passed in the view matrix...
        """
        super().__init__()

        # each decoder block upsamples the bev embedding by a factor of 2
        # h = bev_height // (2 ** len(decoder_blocks))
        # w = bev_width // (2 ** len(decoder_blocks))
        h = 50
        w = 36

        # bev coordinates
        grid = generate_grid(h, w).squeeze(0)
        grid[0] = bev_width * grid[0]
        grid[1] = bev_height * grid[1]

        # map from bev coordinates to ego frame
        # V = get_view_matrix(bev_height, bev_width, h_meters, w_meters, offset)  # 3 3
        # V_inv = torch.FloatTensor(V).inverse()                                  # 3 3
        # grid = V_inv @ rearrange(grid, 'd h w -> d (h w)')                      # 3 (h w)
        # grid = rearrange(grid, 'd (h w) -> d h w', h=h, w=w)                    # 3 h w

        # egocentric frame
        self.register_buffer('grid', grid, persistent=False)                    # 3 h w
        self.learned_features = nn.Parameter(sigma * torch.randn(dim, h, w))# d h w
        print(self.learned_features.shape)

    def get_prior(self):
        return self.learned_features


class CrossAttention(nn.Module):
    def __init__(self, dim, heads, dim_head, qkv_bias, norm=nn.LayerNorm):
        super().__init__()

        self.scale = dim_head ** -0.5

        self.heads = heads
        self.dim_head = dim_head

        self.to_q = nn.Sequential(norm(dim), nn.Linear(dim, heads * dim_head, bias=qkv_bias))
        self.to_k = nn.Sequential(norm(dim), nn.Linear(dim, heads * dim_head, bias=qkv_bias))
        self.to_v = nn.Sequential(norm(dim), nn.Linear(dim, heads * dim_head, bias=qkv_bias))

        self.proj = nn.Linear(heads * dim_head, dim)
        self.prenorm = norm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.postnorm = norm(dim)

    def forward(self, q, k, v, skip=None):
        """
        q: (b n d H W) #  should be (b n d Q)
        k: (b n d h w)
        v: (b n d h w)
        """
        # b, _, _, H, W = q.shape
        b, _, _, _ = q.shape # b C R d

        # Move feature dim to last for multi-head proj
        # q = rearrange(q, 'b n d H W -> b n (H W) d')
        # q = rearrange(q, 'b n d Q -> b n Q d')
        k = rearrange(k, 'b n d h w -> b n (h w) d') # now b n K d
        # v = rearrange(v, 'b n d h w -> b (n h w) d')
        v = rearrange(v, 'b n d h w -> b n (h w) d') # now b n V d

        # Project with multiple heads
        q = self.to_q(q)                                # b (n H W) (heads dim_head)
        k = self.to_k(k)                                # b (n h w) (heads dim_head)
        v = self.to_v(v)                                # b (n h w) (heads dim_head)

        # Group the head dim with batch dim
        q = rearrange(q, 'b ... (m d) -> (b m) ... d', m=self.heads, d=self.dim_head)
        k = rearrange(k, 'b ... (m d) -> (b m) ... d', m=self.heads, d=self.dim_head)
        v = rearrange(v, 'b ... (m d) -> (b m) ... d', m=self.heads, d=self.dim_head)

        # Dot product attention along cameras # NO do not
        dot = self.scale * torch.einsum('b n Q d, b n K d -> b n Q K', q, k)
        # dot = rearrange(dot, 'b n Q K -> b Q (n K)')
        att = dot.softmax(dim=-1)

        # Combine values (image level features).
        # a = torch.einsum('b Q K, b K d -> b Q d', att, v)
        a = torch.einsum('b n Q K, b n K d -> b n Q d', att, v)
        a = rearrange(a, '(b m) ... d -> b ... (m d)', m=self.heads, d=self.dim_head)

        # Combine multiple heads
        z = self.proj(a) #  size (b n Q d)


        # after skip connection, the representation should be the same as in original CVT,
        # since it is just CNN-like map representations
        # z = bev_merge(z, partition=bev_partition.expand(b, -1, -1, -1))
        # Optional skip connection
        # size of skip is the same as X, (b d H W), which is passed though all the moduels
        if skip is not None:
            # print('skip shape', skip.shape)
            z = z + rearrange(skip, 'b d R C -> b C R d')
            # z = rearrange(z, 'b d H W -> b (H W) d') + rearrange(skip, 'b d H W -> b (H W) d')

        z = self.prenorm(z)
        z = z + self.mlp(z)
        z = self.postnorm(z)
        z = rearrange(z, 'b C R d -> b d R C')

        # shape must be (b d H W)
        return z


class CrossViewAttention(nn.Module):
    def __init__(
        self,
        feat_height: int,
        feat_width: int,
        feat_dim: int,
        dim: int,
        image_height: int,
        image_width: int,
        qkv_bias: bool,
        heads: int = 4,
        dim_head: int = 32,
        no_image_features: bool = False,
        skip: bool = True,
        partition_type: str = 'ideal'
    ):
        super().__init__()

        # 1 1 3 h w
        image_plane = generate_grid(feat_height, feat_width)[None]
        image_plane[:, :, 0] *= image_width
        image_plane[:, :, 1] *= image_height

        self.register_buffer('image_plane', image_plane, persistent=False)

        self.feature_linear = nn.Sequential(
            nn.BatchNorm2d(feat_dim),
            nn.ReLU(),
            nn.Conv2d(feat_dim, dim, 1, bias=False))

        if no_image_features:
            self.feature_proj = None
        else:
            self.feature_proj = nn.Sequential(
                nn.BatchNorm2d(feat_dim),
                nn.ReLU(),
                nn.Conv2d(feat_dim, dim, 1, bias=False))

        self.bev_embed = nn.Conv2d(2, dim, 1)
        self.img_embed = nn.Conv2d(4, dim, 1, bias=False)
        self.cam_embed = nn.Conv2d(4, dim, 1, bias=False)

        self.cross_attend = CrossAttention(dim, heads, dim_head, qkv_bias)
        self.skip = skip

        # boxes_loaded = torch.load('/home/cylunbu/cylu/cvt_improved/demo_pose_change/boxes_enlarge.pth')
        boxes_loaded = torch.load('/home/cylunbu/cross_view_transformers/demo_pose_change/boxes_from_mean_calib_virtual50m.pth')
        boxes = boxes_loaded
        self.register_buffer('boxes', boxes, persistent=False)


    def forward(
        self,
        x: torch.FloatTensor,
        bev: BEVEmbedding,
        feature: torch.FloatTensor,
        I_inv: torch.FloatTensor,
        E_inv: torch.FloatTensor,
    ):
        """
        x: (b, c, H, W)
        feature: (b, n, dim_in, h, w)
        I_inv: (b, n, 3, 3)
        E_inv: (b, n, 4, 4)

        Returns: (b, d, H, W)
        """
        b, n, _, feat_h, feat_w = feature.shape

        pixel = self.image_plane                                                # b n 3 h w
        _, _, _, h, w = pixel.shape

        c = E_inv[..., -1:]                                                     # b n 4 1
        c_flat = rearrange(c, 'b n ... -> (b n) ...')[..., None]                # (b n) 4 1 1
        c_embed = self.cam_embed(c_flat)                                        # (b n) d 1 1

        pixel_flat = rearrange(pixel, '... h w -> ... (h w)')                   # 1 1 3 (h w)
        cam = I_inv @ pixel_flat                                                # b n 3 (h w)
        cam = F.pad(cam, (0, 0, 0, 1, 0, 0, 0, 0), value=1)                     # b n 4 (h w)
        d = E_inv @ cam                                                         # b n 4 (h w)
        d_flat = rearrange(d, 'b n d (h w) -> (b n) d h w', h=h, w=w)           # (b n) 4 h w
        d_embed = self.img_embed(d_flat)                                        # (b n) d h w

        img_embed = d_embed - c_embed                                           # (b n) d h w
        img_embed = img_embed / (img_embed.norm(dim=1, keepdim=True) + 1e-7)    # (b n) d h w

        world = bev.grid[:2]                                                    # 2 H W
        w_embed = self.bev_embed(world[None])                                   # 1 d H W
        bev_embed = w_embed# - c_embed# + c_embed                                          # (b n) d H W # 1 d R C
        bev_embed = bev_embed / (bev_embed.norm(dim=1, keepdim=True) + 1e-7)    # (b n) d H W # 1 d R C
        bev_embed = bev_embed.repeat(b, 1, 1, 1)
        # query_pos = rearrange(bev_embed, 'b d R C -> b C R d')      # b n d H W
        # print('query_pos', query_pos.shape)

        feature_flat = rearrange(feature, 'b n ... -> (b n) ...')               # (b n) d h w

        if self.feature_proj is not None:
            key_flat = img_embed + self.feature_proj(feature_flat)              # (b n) d h w
        else:
            key_flat = img_embed                                                # (b n) d h w

        val_flat = self.feature_linear(feature_flat)                            # (b n) d h w

        # Expand + refine the BEV embedding
        # print('x shape', x.shape)
        query = bev_embed + x                                          # b d R C

        # backup for camera-wise partitions
        # split BEV into 6 partitions
        # query = rearrange(query, 'b n d H W -> b n H W d')
        # query = query[self.bev_partition.expand(b, -1, -1, -1)].view(b, n, torch.sum(self.bev_partition[0,0]), -1)
        # query = rearrange(query, 'b n Q d -> b n d Q')
        # key = rearrange(key_flat, '(b n) ... -> b n ...', b=b, n=n)             # b n d h w
        # val = rearrange(val_flat, '(b n) ... -> b n ...', b=b, n=n)             # b n d h w

        # the new polar version
        # b is batch size,
        # n is virtual polar grid views, can be 36+x (x is the redundant grids that are captured by more than one camera)
        # H is R in polar coordinates,
        # W is 1,
        # d is token size
        roi_output_width = int(torch.mean(self.boxes[:, 3] - self.boxes[:, 1]) * feat_w)
        # rescale box coordinates for roi pooling
        boxes = copy.deepcopy(self.boxes)
        # if self.feature_linear.training:
        #     enlarge_offset = (torch.rand(boxes.shape[0]).to(boxes) - 0.5)*0.02
        #     boxes[:, 1] = torch.maximum(boxes[:, 1] - enlarge_offset, torch.zeros_like(boxes[:, 1]).to(boxes))
        #     boxes[:, 3] = torch.minimum(boxes[:, 3] + enlarge_offset, torch.ones_like(boxes[:, 3]).to(boxes))
        boxes[:, 1] = boxes[:, 1] * feat_w
        boxes[:, 2] = boxes[:, 2] * feat_h
        boxes[:, 3] = boxes[:, 3] * feat_w
        boxes[:, 4] = boxes[:, 4] * feat_h

        query = rearrange(query, 'b d R C -> b C R d')

        # print('key_flat', key_flat.shape)

        key = rearrange(key_flat, '(b n) ... -> b n ...', b=b, n=n)             # b n d h w
        val = rearrange(val_flat, '(b n) ... -> b n ...', b=b, n=n)             # b n d h w
        key_rois_list = []
        val_rois_list = []
        for i in range(b):
            key_rois_list.append(roi_align(key[i], boxes, output_size=(feat_h, roi_output_width)))
            val_rois_list.append(roi_align(val[i], boxes, output_size=(feat_h, roi_output_width)))
        key = torch.stack(key_rois_list)
        val = torch.stack(val_rois_list)

        return self.cross_attend(query, key, val, skip=x if self.skip else None)


"""class FCHead(nn.Module):

    def __init__(self):
        super(FCHead, self).__init__()

        self.fc = nn.Linear(224, 224)
        self.fc_roll = nn.Linear(224, 1)
        self.fc_pitch = nn.Linear(224, 1)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        y = rearrange(x, '(b n) c h w -> b n c h w', n=6)
        B = y.shape[0]
        y = torch.cat((y[:, 1:2, ...], y[:, 4:5, ...]), dim=1)

        y = self.avgpool(y)

        x = y.reshape([B, -1])

        x = self.fc(x)
        x = nn.functional.relu(x)

        roll = self.fc_roll(x)
        pitch = self.fc_pitch(x)

        return roll, pitch"""
"""class LocalTrans(nn.Module):
    def __init__(self, dim=128, num_heads=4, window_size=7):
        super().__init__()
        self.window_size = window_size
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, x):
        B, C, H, W = x.shape
        x = rearrange(x, "B C H W -> B (H W) C")  # Flatten to (B, H*W, C)
        x = self.norm(x)

        # Self-Attention
        attn_out, _ = self.attn(x, x, x)

        # Feedforward
        x = x + attn_out
        x = x + self.ffn(x)

        # Reshape back to (B, C, H, W)
        x = rearrange(x, "B (H W) C -> B C H W", H=H, W=W)
        return x"""

class ResidualTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),  # ✅ GELU 更平滑，适合深层网络
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x_res = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = self.dropout1(x)
        x = x + x_res  # 也可以试 x + 0.5 * x_res 稳定梯度传播

        x_res = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = x + x_res
        return x

class polarResidualTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),  # ✅ GELU 更平滑，适合深层网络
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x_res = x
        x = self.norm1(x)
        x, _ = self.attn(x, x, x)
        x = self.dropout1(x)
        x = x + x_res  # 也可以试 x + 0.5 * x_res 稳定梯度传播

        x_res = x
        x = self.norm2(x)
        x = self.ffn(x)
        x = x + x_res
        return x

"""class LocalTransformer(nn.Module):
    def __init__(self, dim=128, num_heads=4, depth=2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

        # 标准 Transformer Encoder 堆叠多个 Transformer 层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 2,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

    def forward(self, x):
        B, D, R, C = x.shape
        x = rearrange(x, "B D R C -> (B R) C D")  # 合并 B 和 R，得到 (B*R, C, D)
        x = self.norm(x)

        # **标准 TransformerEncoder 处理 C (角度方向)**
        x = self.transformer(x)

        # 还原回 (B, D, R, C)
        x = rearrange(x, "(B R) C D -> B D R C", B=B, R=R)
        return x"""
class PolarLocalTransformer(nn.Module):
    def __init__(self, dim=128, num_heads=4, depth=4):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

        self.blocks = nn.Sequential(*[
            polarResidualTransformerBlock(dim, num_heads)
            for _ in range(depth)
        ])

    def forward(self, x):
        B, D, R, C = x.shape  # B: batch, D: dim, R: radius, C: angle
        x = rearrange(x, "B D R C -> (B R) C D")  # 沿角度方向处理
        x = self.norm(x)

        x = self.blocks(x)
        x = rearrange(x, "(B R) C D -> B D R C", B=B, R=R)
        return x




class LocalTrans(nn.Module):
    def __init__(self, dim=128, num_heads=4, num_layers=4):
        super().__init__()
        self.blocks = nn.Sequential(*[
            ResidualTransformerBlock(dim, num_heads)
            for _ in range(num_layers)
        ])

    def forward(self, x):
        B, C, H, W = x.shape
        x = rearrange(x, 'B C H W -> B (H W) C')
        x = self.blocks(x)
        x = rearrange(x, 'B (H W) C -> B C H W', H=H, W=W)
        return x

class Encoder(nn.Module):
    def __init__(
            self,
            backbone,
            cross_view: dict,
            bev_embedding: dict,
            dim: int = 128,
            middle: List[int] = [2, 2],
            scale: float = 1.0,
            use_pred_pose_in_val: bool = False
    ):
        super().__init__()

        self.norm = Normalize()
        self.backbone = backbone
        self.use_pred_pose_in_val = use_pred_pose_in_val

        if scale < 1.0:
            self.down = lambda x: F.interpolate(x, scale_factor=scale, recompute_scale_factor=False)
        else:
            self.down = lambda x: x

        assert len(self.backbone.output_shapes) == len(middle)

        cross_views = list()
        layers = list()

        for feat_shape, num_layers in zip(self.backbone.output_shapes, middle):
            _, feat_dim, feat_height, feat_width = self.down(torch.zeros(feat_shape)).shape

            cva = CrossViewAttention(feat_height, feat_width, feat_dim, dim, **cross_view)
            cross_views.append(cva)

            layer = nn.Sequential(*[ResNetBottleNeck(dim) for _ in range(num_layers)])
            layers.append(layer)

        self.bev_embedding = BEVEmbedding(dim, **bev_embedding)
        self.cross_views = nn.ModuleList(cross_views)
        self.layers = nn.ModuleList(layers)
        self.local_teansformer = PolarLocalTransformer(dim=128, num_heads=4, depth=4)
        self.local_trans = LocalTrans(dim=dim, num_heads=4, num_layers=2)
        # 可学习位置编码 for polar space
        self.learned_pos_enc_polar = nn.Parameter(torch.zeros(1, dim, 50, 36))  # shape: [1, D, R, C]
        nn.init.normal_(self.learned_pos_enc_polar, mean=0.0, std=0.02)

        self.learned_pos_enc_cart = nn.Parameter(torch.zeros(1, dim, 25, 25))  # shape: [1, D, H, W]
        nn.init.normal_(self.learned_pos_enc_cart, mean=0.0, std=0.02)

        #self.ego_pose_learner = FCHead()


    def forward(self, batch):
        b, n, _, _, _ = batch['image'].shape

        image = batch['image'].flatten(0, 1)            # b n c h w
        I_inv = batch['intrinsics'].inverse()           # b n 3 3
        E = batch['extrinsics']           # b n 4 4
        rolls = batch['roll']
        pitches = batch['pitch']

        features = [self.down(y) for y in self.backbone(self.norm(image))]

        #roll_pred, pitch_pred = self.ego_pose_learner(features[-1])

        self.use_pred_pose_in_val = False
        if self.use_pred_pose_in_val and not self.training:
            E_new = new_E_from_roll_pitch(E, roll_pred[:, 0], pitch_pred[:, 0])
        else:
            E_new = new_E_from_roll_pitch(E, rolls, pitches)
        E_new_inv = E_new.inverse()

        x = self.bev_embedding.get_prior()              # d R C
        x = repeat(x, '... -> b ...', b=b)              # b d R C

        # all the cross-view attention are in polar coordinates
        for cross_view, feature, layer in zip(self.cross_views, features, self.layers):
            feature = rearrange(feature, '(b n) ... -> b n ...', b=b, n=n)

            x = cross_view(x, self.bev_embedding, feature, I_inv, E_new_inv)
            x = layer(x)
            #print(x.shape)
            #B, D, R, C = x.shape
            #r_coords = torch.linspace(0, 1, steps=R, device=x.device).view(1, 1, R, 1).expand(B, D, R, C)
            #theta_coords = torch.linspace(0, 1, steps=C, device=x.device).view(1, 1, 1, C).expand(B, D, R, C)
            #pos_enc_r = torch.sin(r_coords * math.pi)
            #pos_enc_theta = torch.cos(theta_coords * math.pi)
            #x = x + pos_enc_r + pos_enc_theta
            x1 = x + self.learned_pos_enc_polar.expand_as(x)

            x1 = self.local_teansformer(x1)
            x = x1 + x

        # from polar to cart
        sampling_grid = cart2polar((50, 36), 25)

        sampling_grid = sampling_grid.unsqueeze(0).repeat(b, 1, 1, 1)
        x = F.grid_sample(x, sampling_grid.to(x.device), align_corners=True, padding_mode="border")
        #print(x.shape)
        # 添加极坐标位置编码：加法方式，不增加通道数 ✅
        #B, C, H, W = x.shape
        #r_coords = torch.linspace(0, 1, steps=H, device=x.device).view(1, 1, H, 1).expand(B, C, H, W)
        #theta_coords = torch.linspace(0, 1, steps=W, device=x.device).view(1, 1, 1, W).expand(B, C, H, W)

        # 将位置编码通过正余弦映射，增强表达能力
        #pos_enc_r = torch.sin(r_coords * math.pi)
        #pos_enc_theta = torch.cos(theta_coords * math.pi)

        # 加到原始特征图上（维度不变）
        #x = x + pos_enc_r + pos_enc_theta
        x = x + self.learned_pos_enc_cart.expand_as(x)

        x2 = self.local_trans(x)
        x = x2 + x
        #print(x.shape)

        return x