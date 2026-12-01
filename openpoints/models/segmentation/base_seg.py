import math
import copy
from typing import List
import torch
import torch.nn as nn
import logging
import torch_scatter
import torch_cluster
import numpy as np
from ...utils import get_missing_parameters_message, get_unexpected_parameters_message
from ..build import MODELS, build_model_from_cfg
from ..layers import create_linearblock, create_convblock1d,create_convblock2d
        
import torch
import torch.nn as nn
import math
import torch_scatter
import torch_cluster

class PropagationModule(nn.Module):
    def __init__(self, channels, k=32, norm_args={'norm': 'bn1d'}, 
             act_args={'act': 'relu'}, conv_args={'order': 'conv-norm-act'}, init_mu=0.1):
        super().__init__()
        self.k = 8*k
        self.k1 = k
        self.radius_1 = 0.40
        self.radius_2 = 0.20
        logging.info(f"PropagationModule initialized with k={self.k}, k1={self.k1}, init_mu={init_mu},radius_1={self.radius_1},radius_2={self.radius_2}")
        init_value = math.log(init_mu / (1 - init_mu))
        self.mu_raw = nn.Parameter(torch.tensor(init_value))
        self.pos_encoder = nn.Sequential(
            create_convblock1d(3, channels // 2, norm_args=norm_args, act_args=act_args, **conv_args),
            create_convblock1d(channels // 2, channels, norm_args=norm_args, act_args=None, **conv_args)
        )
        self.pos_encoder_1 = nn.Sequential(
            create_convblock1d(3, channels // 2, norm_args=norm_args, act_args=act_args, **conv_args),
            create_convblock1d(channels // 2, channels, norm_args=norm_args, act_args=None, **conv_args)
        )
        self.mlp_proj1 = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels // 4)
        )
        self.mlp_proj2 = nn.Sequential(
            nn.Linear(channels, channels // 4),
            nn.ReLU(inplace=True),
            nn.Linear(channels // 4, channels // 4)
        )

    def _compute_guided_P(self, f_proj, p_raw, center_idx, neighbor_idx, N_total):
        d_k = f_proj.shape[-1]
        sim_feat = torch.sum(f_proj[center_idx] * f_proj[neighbor_idx], dim=-1) / math.sqrt(d_k)
        w_ij = sim_feat
        p_ij = torch_scatter.scatter_softmax(w_ij, center_idx, dim_size=N_total)
        p_ij_T = torch_scatter.scatter_softmax(w_ij, neighbor_idx, dim_size=N_total)
        return 0.5 * (p_ij + p_ij_T)

    def _matmul_p(self, x, weight, center_idx, neighbor_idx, N_total):
        weighted_feat = weight.view(-1, 1) * x[neighbor_idx]
        return torch_scatter.scatter_sum(weighted_feat, center_idx, dim=0, dim_size=N_total)
    def _sample_edges_per_center(self, c_idx, n_idx, k, N_total, device):
        if len(c_idx) == 0: return c_idx, n_idx
        
        rand_score = torch.rand(len(c_idx), device=device)
        sort_key   = c_idx.long() * (len(c_idx) + 1) + (rand_score * len(c_idx)).long()
        sorted_idx = torch.argsort(sort_key)
        
        c_sorted   = c_idx[sorted_idx]
        n_sorted   = n_idx[sorted_idx]

        global_rank  = torch.arange(len(c_sorted), device=device)
        group_offset = torch_scatter.scatter_min(global_rank, c_sorted, dim_size=N_total)[0]
        rank_in_group = global_rank - group_offset[c_sorted]

        selected = rank_in_group < k
        return c_sorted[selected], n_sorted[selected]
    def forward(self, f, pos):
        B, C, N = f.shape
        if pos.shape != (B, N, 3):
            raise ValueError(f"Expected positions {(B, N, 3)}, got {tuple(pos.shape)}")
        device   = f.device
        N_total  = B * N

        f_raw = f.transpose(1, 2).reshape(-1, C)
        p_raw = pos.reshape(-1, 3)
        batch = torch.arange(B, device=device).view(B, 1).expand(B, N).reshape(-1)

        p_embed = self.pos_encoder(p_raw.T.unsqueeze(0))
        p_embed = p_embed.squeeze(0).T.contiguous()

        p_embed_1 = self.pos_encoder_1(p_raw.T.unsqueeze(0))
        p_embed_1 = p_embed_1.squeeze(0).T.contiguous()

        y0 = f_raw
        mu = torch.sigmoid(self.mu_raw)
        with torch.no_grad():
            edge_index_k1 = torch_cluster.radius_graph(
                p_raw, r=self.radius_1, batch=batch,
                loop=True, max_num_neighbors=self.k
            )
            c_idx_1, n_idx_1 = self._sample_edges_per_center(
                edge_index_k1[1], edge_index_k1[0], self.k1, N_total, device
            )
            edge_index_k2 = torch_cluster.radius_graph(
                p_raw, r=self.radius_2, batch=batch,
                loop=True, max_num_neighbors=self.k1
            )
            c_idx_2, n_idx_2 = edge_index_k2[1], edge_index_k2[0]

        f_proj1      = self.mlp_proj1(y0.detach())
        p_ij_1       = self._compute_guided_P(
            f_proj1, p_raw, c_idx_1, n_idx_1, N_total
        )
        y1 = mu*self._matmul_p(y0 + p_embed, p_ij_1, c_idx_1, n_idx_1, N_total)
        f_proj2      = self.mlp_proj2(y1.detach())
        p_ij_2       = self._compute_guided_P(
            f_proj2, p_raw, c_idx_2, n_idx_2, N_total
        )
        y2 = mu*self._matmul_p(y1 + p_embed_1, p_ij_2, c_idx_2, n_idx_2, N_total)
        Z =(1 - mu)*(y0 + y1) + y2
        return Z.view(B, N, C).transpose(1, 2).contiguous()

    def get_mu(self):
        return (torch.sigmoid(self.mu_raw)).item()

@MODELS.register_module()
class BaseSeg(nn.Module):
    def __init__(self,
                 encoder_args=None,
                 decoder_args=None,
                 cls_args=None,
                 **kwargs):
        super().__init__()

        self.encoder = build_model_from_cfg(encoder_args)

        if decoder_args is not None:
            decoder_args_merged_with_encoder = copy.deepcopy(encoder_args)
            decoder_args_merged_with_encoder.update(decoder_args)
            decoder_args_merged_with_encoder.encoder_channel_list = \
                self.encoder.channel_list if hasattr(self.encoder, 'channel_list') else None
            self.decoder = build_model_from_cfg(decoder_args_merged_with_encoder)
        else:
            self.decoder = None

        if hasattr(self.decoder, 'out_channels'):
            in_channels = self.decoder.out_channels
        elif hasattr(self.encoder, 'out_channels'):
            in_channels = self.encoder.out_channels
        else:
            in_channels = cls_args.get('in_channels', None) if cls_args is not None else None

        if self.decoder is not None and hasattr(self.decoder, 'out_channels'):
            self.propagation = PropagationModule(
                channels=self.decoder.out_channels
            )
        else:
            self.propagation = None

        if cls_args is not None:
            cls_args.in_channels = in_channels
            self.head = build_model_from_cfg(cls_args)
        else:
            self.head = None
    
    def get_propagation_mu(self):
        if hasattr(self, 'propagation') and self.propagation is not None:
            return self.propagation.get_mu()
        return None

    def forward(self, data):
        p, f = self.encoder.forward_seg_feat(data)

        if self.decoder is not None:
            f = self.decoder(p, f).squeeze(-1)

        if self.propagation is not None:
            pos = p[0].contiguous()
            f = self.propagation(f, pos)

        if self.head is not None:
            f = self.head(f)
        return f

@MODELS.register_module()
class BasePartSeg(BaseSeg):
    def __init__(self, encoder_args=None, decoder_args=None, cls_args=None, **kwargs):
        super().__init__(encoder_args, decoder_args, cls_args, **kwargs)

    def forward(self, p0, f0=None, cls0=None):
        if hasattr(p0, 'keys'):
            p0, f0, cls0 = p0['pos'], p0['x'], p0['cls']
        else:
            if f0 is None:
                f0 = p0.transpose(1, 2).contiguous()
        p, f = self.encoder.forward_seg_feat(p0, f0)
        if self.decoder is not None:
            f = self.decoder(p, f, cls0).squeeze(-1)
        elif isinstance(f, list):
            f = f[-1]
        if self.head is not None:
            f = self.head(f)
        return f


@MODELS.register_module()
class VariableSeg(BaseSeg):
    def __init__(self,
                 encoder_args=None,
                 decoder_args=None,
                 cls_args=None,
                 **kwargs):
        super().__init__(encoder_args, decoder_args, cls_args)
        if kwargs:
            logging.warning(f"kwargs: {kwargs} are not used in {__class__.__name__}")

    def forward(self, data):
        p, f, b = self.encoder.forward_seg_feat(data)
        f = self.decoder(p, f, b).squeeze(-1)
        return self.head(f)


@MODELS.register_module()
class SegHead(nn.Module):
    def __init__(self,
                 num_classes, in_channels,
                 mlps=None,
                 norm_args={'norm': 'bn1d'},
                 act_args={'act': 'relu'},
                 dropout=0.5,
                 global_feat=None, 
                 **kwargs
                 ):
        super().__init__()
        if kwargs:
            logging.warning(f"kwargs: {kwargs} are not used in {__class__.__name__}")
        if global_feat is not None:
            self.global_feat = global_feat.split(',')
            multiplier = len(self.global_feat) + 1
        else:
            self.global_feat = None
            multiplier = 1
        in_channels *= multiplier
        
        if mlps is None:
            mlps = [in_channels, in_channels] + [num_classes]
        else:
            if not isinstance(mlps, List):
                mlps = [mlps]
            mlps = [in_channels] + mlps + [num_classes]
        heads = []
        for i in range(len(mlps) - 2):
            heads.append(create_convblock1d(mlps[i], mlps[i + 1],
                                            norm_args=norm_args,
                                            act_args=act_args))
            if dropout:
                heads.append(nn.Dropout(dropout))

        heads.append(create_convblock1d(mlps[-2], mlps[-1], act_args=None))
        self.head = nn.Sequential(*heads)

    def forward(self, end_points):
        if self.global_feat is not None: 
            global_feats = [] 
            for feat_type in self.global_feat:
                if 'max' in feat_type:
                    global_feats.append(torch.max(end_points, dim=-1, keepdim=True)[0])
                elif feat_type in ['avg', 'mean']:
                    global_feats.append(torch.mean(end_points, dim=-1, keepdim=True))
            global_feats = torch.cat(global_feats, dim=1).expand(-1, -1, end_points.shape[-1])
            end_points = torch.cat((end_points, global_feats), dim=1)
        logits = self.head(end_points)
        return logits


@MODELS.register_module()
class VariableSegHead(nn.Module):
    def __init__(self,
                 num_classes, in_channels,
                 norm_args={'norm': 'bn1d'},
                 act_args={'act': 'relu'},
                 dropout=0.5,
                 **kwargs
                 ):
        super().__init__()
        if kwargs:
            logging.warning(f"kwargs: {kwargs} are not used in {__class__.__name__}")
        mlps = [in_channels, in_channels] + [num_classes]

        heads = []
        print(mlps, norm_args, act_args)
        for i in range(len(mlps) - 2):
            heads.append(create_linearblock(mlps[i], mlps[i + 1],
                                            norm_args=norm_args,
                                            act_args=act_args))
            if dropout:
                heads.append(nn.Dropout(dropout))

        heads.append(create_linearblock(mlps[-2], mlps[-1], act_args=None))
        self.head = nn.Sequential(*heads)

    def forward(self, end_points):
        logits = self.head(end_points)
        return logits

@MODELS.register_module()
class MultiSegHead(nn.Module):
    def __init__(self,
                 num_classes, in_channels,
                 norm_args={'norm': 'bn1d'},
                 act_args={'act': 'relu'},
                 dropout=0,
                 shape_classes=16,
                 num_parts=[4, 2, 2, 4, 4, 3, 3, 2, 4, 2, 6, 2, 3, 3, 3, 3],
                 **kwargs
                 ):
        super().__init__()
        if kwargs:
            logging.warning(f"kwargs: {kwargs} are not used in {__class__.__name__}")
        mlps = [in_channels, in_channels] + [shape_classes]
        self.multi_shape_heads = []

        self.num_parts=num_parts
        print(mlps, norm_args, act_args)
        self.shape_classes = shape_classes
        self.multi_shape_heads = nn.ModuleList()
        for i in range(shape_classes):
            head=[]
            for j in range(len(mlps) - 2):

                head.append(create_convblock1d(mlps[j], mlps[j + 1],
                                                norm_args=norm_args,
                                                act_args=act_args))
                if dropout:
                    head.append(nn.Dropout(dropout))
                head.append(nn.Conv1d(mlps[-2], num_parts[i], kernel_size=1, bias=True))
            self.multi_shape_heads.append(nn.Sequential(*head))


    def forward(self, end_points):
        logits_all_shapes = []
        for i in range(self.shape_classes):
            logits_all_shapes.append(self.multi_shape_heads[i](end_points))
        return logits_all_shapes
