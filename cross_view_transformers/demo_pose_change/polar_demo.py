import torch
import torch.nn.functional as F
import math
import matplotlib.pyplot as plt
from einops import rearrange, repeat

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

def bev_partition_polar():
    R = 40
    C = 36
    num_partitions = 6
    idx_range_for_each_partition = [[12, 18],
                                    [6, 12],
                                    [0, 6],
                                    [18, 24],
                                    [24, 32],
                                    [32, 36]]
    bev_partition = torch.zeros((num_partitions, R, C))
    # R dimension should be consistent, C dimension should be indexed
    for idx_parti in range(num_partitions):
        bev_partition[idx_parti, :, idx_range_for_each_partition[idx_parti][0]:idx_range_for_each_partition[idx_parti][1]] = 1
    return bev_partition


def bev_merge(tokens, partition):
    '''
    tokens size: (b, n, Q, d)
    partition size: (b, n, H, W)
    the idea is to reconstruct the image/feature map from multi-view tokens
    return size: (b, d, H, W)
    '''
    b, n, Q, d = tokens.shape
    _, _, R, C = partition.shape
    partition_idx = partition.nonzero().to(tokens)
    partition_idx = partition_idx.long()
    partition_idx = (partition_idx[:, 0], partition_idx[:, 1], partition_idx[:, 2], partition_idx[:, 3])
    bev = torch.zeros(b, n, R, C, d).to(tokens)
    bev.index_put_(partition_idx, tokens.reshape((b*Q*n, d)))

    partition_float = partition.float()
    bev_merged = torch.sum(bev, dim=1, keepdim=False)
    overlay = torch.sum(partition_float, dim=1, keepdim=False)[...,None]
    bev_merged = bev_merged / overlay
    bev_merged = rearrange(bev_merged, 'b H W d -> b d H W')

    return bev_merged

# create a partition schedule
bev_parti = bev_partition_polar()
bev_parti_sum = torch.sum(bev_parti, axis=0)
# plt.figure()
# plt.imshow(bev_parti_sum)
# plt.show()

# input()
feat_polar_bev = torch.arange(0, 40, 1).float()
feat_polar_bev = feat_polar_bev.repeat(36, 1).T.unsqueeze(0).unsqueeze(0)
print(feat_polar_bev.shape)
plt.figure()
plt.imshow(feat_polar_bev[0, 0])
base_point = cart2polar((40, 36), 200).unsqueeze(0)
print(base_point.shape)
sampled = F.grid_sample(feat_polar_bev, base_point, padding_mode="border")
print(sampled.shape)
plt.figure()
plt.imshow(sampled[0, 0])
plt.show()

