from pymatgen.core import Structure
import py3Dmol
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pymatgen.core import Lattice, Structure
from torch.utils.data import Dataset, DataLoader
from pymatgen.analysis.structure_matcher import StructureMatcher
from scipy.optimize import linear_sum_assignment

def get_dataset_atomic_numbers(df, cif_col="cif") -> list[int]:
    zs = set()
    for cif in df[cif_col]:
        s = Structure.from_str(cif, fmt="cif")
        zs.update(site.specie.number for site in s)
    return sorted(zs)

ELEMENT_VOCABS = {
    "carbon_24": [6],
    # Common 56 elements in Perov-5 (can override with get_dataset_atomic_numbers(perov_df))
    "perov_5": [
        3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 16, 19, 20, 21, 22, 23, 24, 25, 26, 27,
        28, 29, 30, 31, 32, 33, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 
        51, 52, 55, 56, 57, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83
    ],
    # All 89 elements in MP-20 (1..94 minus noble gases/unstable gaps)
    "mp_20": [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21,
        22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
        40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57,
        58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75,
        76, 77, 78, 79, 80, 81, 82, 83, 89, 90, 91, 92, 93, 94
    ]
}

def cif_to_periodic_graph(cif_str: str, radius: float = 5.0, max_num_nbr: int = 12):
    """
    Parses a CIF string using Pymatgen and extracts periodic crystal graph edges/distances.
    """
    struct = Structure.from_str(cif_str, fmt="cif")
    
    # All Carbon atoms in Carbon24 (Atomic number = 6)
    atomic_numbers = [site.specie.number for site in struct]
    coords = torch.tensor(struct.cart_coords, dtype=torch.float32)
    
    # Extract periodic neighbors using Pymatgen's minimum image convention
    all_neighbors = struct.get_all_neighbors(radius, include_index=True)
    
    src_list, dst_list, dist_list = [], [], []
    for i, nbrs in enumerate(all_neighbors):
        # Sort by distance and cap max neighbors
        nbrs = sorted(nbrs, key=lambda x: x.nn_distance)[:max_num_nbr]
        for nbr in nbrs:
            src_list.append(i)
            dst_list.append(nbr.index)
            dist_list.append(nbr.nn_distance)
            
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_dist = torch.tensor(dist_list, dtype=torch.float32).unsqueeze(-1)
    
    # Node features: One-hot / scalar atomic number (6 for Carbon)
    x_features = torch.ones((len(atomic_numbers), 1), dtype=torch.float32) * 6.0
    
    return x_features, coords, edge_index, edge_dist



class GaussianRBF(nn.Module):
    """
    Expands scalar interatomic distances [num_edges, 1] into a smooth
    basis of overlapping Gaussian functions [num_edges, num_gaussians].
    """
    def __init__(self, start: float = 0.0, stop: float = 5.0, num_gaussians: int = 32):
        super().__init__()
        self.stop = stop
        # Evenly spaced centers between start and stop
        centers = torch.linspace(start, stop, num_gaussians)
        step = centers[1] - centers[0]
        self.gamma = 1.0 / (step ** 2)

        # Register as non-trainable buffer so it moves automatically with .to(device)
        self.register_buffer("centers", centers.view(1, -1))

    def forward(self, edge_dist: torch.Tensor) -> torch.Tensor:
        # edge_dist shape: [num_edges, 1] -> diff shape: [num_edges, num_gaussians]
        diff = edge_dist - self.centers
        rbf = torch.exp(-self.gamma * (diff ** 2))

        # Smooth cosine cutoff envelope so features vanish cleanly at r_cut
        envelope = 0.5 * (torch.cos(edge_dist * torch.pi / self.stop) + 1.0)
        envelope = envelope * (edge_dist < self.stop).float()

        return rbf * envelope


class EGNNLayer(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, edge_dim: int = 32):
        super().__init__()
        self.edge_mlp = nn.Sequential(
            nn.Linear(2 * in_dim + edge_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        self.node_mlp = nn.Sequential(
            nn.Linear(in_dim + hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, h, pos, edge_index, edge_rbf):
        src, dst = edge_index[0], edge_index[1]
        edge_feat = torch.cat([h[src], h[dst], edge_rbf], dim=-1)
        m_ij = self.edge_mlp(edge_feat)

        m_i = torch.zeros(h.size(0), m_ij.size(-1), device=h.device)
        m_i.index_add_(0, src, m_ij)

        h_new = self.node_mlp(torch.cat([h, m_i], dim=-1))
        h_out = h + h_new if h.shape == h_new.shape else h_new
        return self.norm(h_out)
class MaterialBinaryVAEEncoder(nn.Module):
    def __init__(
        self,
        num_elements: int = None,
        allowed_elements: str | list[int] | None = None,
        hidden_dim: int = 128,
        latent_bits: int = 12,
        num_gaussians: int = 32,
        cutoff: float = 5.0
    ):
        super().__init__()

        # Derive compact embedding size (index 0 = padding, 1..K = active elements)
        if allowed_elements is not None:
            if isinstance(allowed_elements, str):
                z_list = sorted(ELEMENT_VOCABS[allowed_elements])
            else:
                z_list = sorted(set(allowed_elements))
            num_elements = len(z_list) + 1
            z_to_idx = torch.zeros(120, dtype=torch.long)
            for idx, z in enumerate(z_list, start=1):
                z_to_idx[z] = idx
            self.register_buffer("z_to_idx", z_to_idx)
        else:
            if num_elements is None:
                num_elements = 100
            self.z_to_idx = None  # Assumes caller (e.g., FullBinaryVAE) already mapped Z -> 0..K

        self.num_elements = num_elements
        self.atom_emb = nn.Embedding(num_elements, hidden_dim, padding_idx=0)

        self.rbf = GaussianRBF(start=0.0, stop=cutoff, num_gaussians=num_gaussians)
        self.egnn1 = EGNNLayer(hidden_dim, hidden_dim, edge_dim=num_gaussians)
        self.egnn2 = EGNNLayer(hidden_dim, hidden_dim, edge_dim=num_gaussians)
        self.egnn3 = EGNNLayer(hidden_dim, hidden_dim, edge_dim=num_gaussians)

        # Project global crystal invariants (6 lattice params + volume/atom + atom count)
        self.cell_mlp = nn.Sequential(
            nn.Linear(8, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, hidden_dim // 2)
        )

        self.fc_logits = nn.Sequential(
            nn.Linear(hidden_dim + hidden_dim // 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_bits)
        )

        # Whitens each bit channel across the batch (mean=0, std=1) -> prevents collapse
        self.bit_bn = nn.BatchNorm1d(latent_bits, affine=False)

    def forward(
        self,
        atom_types,
        pos,
        edge_index,
        edge_dist,
        batch_idx=None,
        target_lattice=None,
        num_atoms=None,
        temp: float = 1.0,
        hard: bool = True
    ):
        atom_types = atom_types.long()
        # If used standalone with allowed_elements, map raw Z -> compact index 0..K
        if self.z_to_idx is not None:
            atom_types = self.z_to_idx[atom_types]

        h = self.atom_emb(atom_types)
        edge_rbf = self.rbf(edge_dist)
        h = self.egnn1(h, pos, edge_index, edge_rbf)
        h = self.egnn2(h, pos, edge_index, edge_rbf)
        h = self.egnn3(h, pos, edge_index, edge_rbf)

        if batch_idx is None:
            graph_emb = torch.mean(h, dim=0, keepdim=True)
            counts = torch.tensor([[h.size(0)]], device=h.device, dtype=torch.float32)
        else:
            num_graphs = batch_idx.max().item() + 1
            graph_emb = torch.zeros((num_graphs, h.size(-1)), device=h.device)
            graph_emb.index_add_(0, batch_idx, h)
            counts = torch.bincount(batch_idx, minlength=num_graphs).unsqueeze(-1).float().clamp(min=1.0)
            graph_emb = graph_emb / counts

        # Build explicit global cell invariants if lattice is provided
        if target_lattice is not None:
            lat_scale = torch.tensor([20.0, 20.0, 20.0, 180.0, 180.0, 180.0], device=h.device)
            norm_lat = target_lattice / lat_scale
            vol_proxy = (target_lattice[:, 0] * target_lattice[:, 1] * target_lattice[:, 2]).unsqueeze(-1) / (counts * 20.0)
            cell_feats = torch.cat([norm_lat, vol_proxy, counts / 24.0], dim=-1)
        else:
            cell_feats = torch.zeros((graph_emb.size(0), 8), device=h.device)

        combined = torch.cat([graph_emb, self.cell_mlp(cell_feats)], dim=-1)
        raw_logits = self.fc_logits(combined)

        # Normalize bits across batch so each bit fires ~50% of the time with strong magnitude
        if self.training and raw_logits.size(0) > 1:
            norm_logits = self.bit_bn(raw_logits)
        else:
            norm_logits = (raw_logits - self.bit_bn.running_mean) / torch.sqrt(self.bit_bn.running_var + 1e-5)

        logits = 2.5 * norm_logits

        # Deterministic Straight-Through Estimator: crisp {0,1} forward, smooth gradients backward
        probs = torch.sigmoid(logits)
        hard_bits = (logits > 0.0).float()
        discrete_bitstring = hard_bits - probs.detach() + probs

        return discrete_bitstring, logits
    
class ResidualDecoderBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim)
        )

    def forward(self, x):
        return F.silu(x + self.block(x))


class MaterialDecoder(nn.Module):
    def __init__(self, latent_bits: int = 64, max_atoms: int = 24, num_elements: int = 2, hidden_dim: int = 256):
        super().__init__()
        self.max_atoms = max_atoms
        self.num_elements = num_elements
        self.predict_types = (num_elements > 2)

        self.in_proj = nn.Sequential(
            nn.Linear(latent_bits, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )
        
        self.res1 = ResidualDecoderBlock(hidden_dim)
        self.res2 = ResidualDecoderBlock(hidden_dim)
        self.res3 = ResidualDecoderBlock(hidden_dim)

        self.fc_lattice = nn.Linear(hidden_dim, 6)
        self.fc_coords = nn.Linear(hidden_dim, max_atoms * 3)
        self.fc_mask = nn.Linear(hidden_dim, max_atoms)
        
        if self.predict_types:
            self.fc_types = nn.Linear(hidden_dim, max_atoms * num_elements)
        else:
            self.fc_types = None

    def forward(self, z):
        h = self.res3(self.res2(self.res1(self.in_proj(z))))

        raw_lattice = self.fc_lattice(h)
        lengths = 2.0 + 10.0 * torch.sigmoid(raw_lattice[:, :3])
        angles = 30.0 + 120.0 * torch.sigmoid(raw_lattice[:, 3:])
        lattice_params = torch.cat([lengths, angles], dim=-1)

        frac_coords = torch.sigmoid(self.fc_coords(h).view(-1, self.max_atoms, 3))
        mask_logits = self.fc_mask(h)
        
        if self.predict_types:
            type_logits = self.fc_types(h).view(-1, self.max_atoms, self.num_elements)
        else:
            type_logits = None
        
        return lattice_params, frac_coords, mask_logits, type_logits

class FullBinaryVAE(nn.Module):
    def __init__(self, encoder, decoder, allowed_elements: str | list[int] = "carbon_24"):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder

        # Resolve preset name or custom list of atomic numbers
        if isinstance(allowed_elements, str):
            if allowed_elements not in ELEMENT_VOCABS:
                raise ValueError(f"Unknown preset '{allowed_elements}'. Choose from {list(ELEMENT_VOCABS.keys())}")
            z_list = sorted(ELEMENT_VOCABS[allowed_elements])
        else:
            z_list = sorted(set(allowed_elements))

        # Index 0 is reserved for padding; 1..K are the active atomic numbers
        idx_to_z = torch.tensor([0] + z_list, dtype=torch.long)
        z_to_idx = torch.zeros(120, dtype=torch.long)
        for idx, z in enumerate(z_list, start=1):
            z_to_idx[z] = idx

        # Registered as buffers -> saved in checkpoints & automatically follow .to(device)
        self.register_buffer("idx_to_z", idx_to_z)
        self.register_buffer("z_to_idx", z_to_idx)

        self.num_active_elements = len(z_list)
        self.is_single_element = (self.num_active_elements == 1)

    def encode_types(self, atomic_numbers: torch.Tensor) -> torch.Tensor:
        """Maps raw atomic numbers Z -> compact class indices [0..K]."""
        return self.z_to_idx[atomic_numbers.long()]

    def decode_types(self, class_indices: torch.Tensor) -> torch.Tensor:
        """Maps compact class indices [0..K] -> raw atomic numbers Z."""
        return self.idx_to_z[class_indices.long()]

    def forward(self, atom_types, pos, edge_index, edge_dist, batch_idx=None, target_lattice=None, temp: float = 1.0, hard: bool = True):
        # Convert raw Z -> compact class index before embedding
        compact_types = self.encode_types(atom_types)

        discrete_z, enc_logits = self.encoder(
            compact_types, pos, edge_index, edge_dist,
            batch_idx=batch_idx, target_lattice=target_lattice, temp=temp, hard=hard
        )
        pred_lattice, pred_coords, pred_mask_logits, pred_type_logits = self.decoder(discrete_z)
        return {
            "pred_lattice": pred_lattice,
            "pred_coords": pred_coords,
            "pred_mask_logits": pred_mask_logits,
            "pred_type_logits": pred_type_logits,   # None if single-element (Carbon-24)
            "encoder_logits": enc_logits,
            "discrete_z": discrete_z
        }

def lattice_params_to_matrix(lat: torch.Tensor) -> torch.Tensor:
    """
    Converts [a, b, c, alpha, beta, gamma] (in Å and degrees) into a 3x3 row-vector
    lattice matrix so fractional differences convert cleanly to Cartesian Ångströms.
    """
    a, b, c = lat[0], lat[1], lat[2]
    deg2rad = torch.pi / 180.0
    alpha, beta, gamma = lat[3] * deg2rad, lat[4] * deg2rad, lat[5] * deg2rad

    cos_a, cos_b, cos_g = torch.cos(alpha), torch.cos(beta), torch.cos(gamma)
    sin_g = torch.clamp(torch.sin(gamma), min=1e-6)

    va = torch.stack([a, torch.zeros_like(a), torch.zeros_like(a)])
    vb = torch.stack([b * cos_g, b * sin_g, torch.zeros_like(b)])
    cx = c * cos_b
    cy = c * (cos_a - cos_b * cos_g) / sin_g
    cz = torch.sqrt(torch.clamp(c**2 - cx**2 - cy**2, min=1e-8))
    vc = torch.stack([cx, cy, cz])

    return torch.stack([va, vb, vc], dim=0)  # [3, 3]


def periodic_hungarian_coord_loss(
    pred_coords: torch.Tensor,
    target_coords: torch.Tensor,
    target_lattice: torch.Tensor,
    num_target_atoms: torch.Tensor
) -> torch.Tensor:
    """
    Translation-invariant (origin-aligned), permutation-invariant (1-to-1 Hungarian),
    and metric-aware (Cartesian Å) periodic coordinate loss.
    """
    batch_size = pred_coords.size(0)
    total_loss = 0.0

    for b in range(batch_size):
        n = num_target_atoms[b].item()
        pred_b = pred_coords[b, :n, :]       # [N, 3]
        target_b = target_coords[b, :n, :]   # [N, 3]
        lat_mat = lattice_params_to_matrix(target_lattice[b])  # [3, 3]

        # Test aligning each predicted atom k to target atom 0 to remove periodic origin shift
        pred_anchored = pred_b.unsqueeze(0) - pred_b.unsqueeze(1)        # [N_anchors, N_pred, 3]
        target_anchored = target_b - target_b[0:1]                       # [N_target, 3]

        diff = pred_anchored.unsqueeze(2) - target_anchored.unsqueeze(0).unsqueeze(1)
        diff = diff - torch.round(diff)                                  # Periodic wrap [-0.5, 0.5]
        cart_diff = torch.matmul(diff, lat_mat)                          # Real Ångström vectors
        dists = torch.sqrt((cart_diff ** 2).sum(dim=-1) + 1e-8)          # [N_anchors, N_pred, N_target]

        # Pick best origin anchor via fast Chamfer score, then solve exact 1-to-1 assignment
        anchor_scores = dists.min(dim=2)[0].mean(dim=1) + dists.min(dim=1)[0].mean(dim=1)
        best_anchor = torch.argmin(anchor_scores)
        best_dist_matrix = dists[best_anchor]                            # [N, N]

        row_ind, col_ind = linear_sum_assignment(best_dist_matrix.detach().cpu().numpy())
        total_loss += best_dist_matrix[row_ind, col_ind].mean()

    return total_loss / batch_size

def periodic_hungarian_joint_loss(
    pred_coords: torch.Tensor,            # [B, max_atoms, 3]
    pred_type_logits: torch.Tensor | None,# [B, max_atoms, num_elements] or None
    target_coords: torch.Tensor,          # [B, max_atoms, 3]
    target_types: torch.Tensor | None,    # [B, max_atoms] (0 = pad, 1..K = elements) or None
    target_lattice: torch.Tensor,         # [B, 6] (a, b, c, alpha, beta, gamma)
    num_target_atoms: torch.Tensor,       # [B]
    type_cost_weight: float = 0.25,       # Kept smaller so geometry still drives alignment early on
    label_smoothing: float = 0.05
):
    batch_size = pred_coords.size(0)
    device = pred_coords.device

    total_coord_loss = torch.tensor(0.0, device=device)
    total_type_loss = torch.tensor(0.0, device=device)
    predict_types = pred_type_logits is not None and target_types is not None

    for b in range(batch_size):
        n = num_target_atoms[b].item()
        if n == 0:
            continue

        p_c = pred_coords[b, :n]                          # [n, 3]
        t_c = target_coords[b, :n]                        # [n, 3]
        lat_mat = lattice_params_to_matrix(target_lattice[b])  # [3, 3]

        # 1. Restore translation invariance (origin anchoring) + exact Cartesian metric
        pred_anchored = p_c.unsqueeze(0) - p_c.unsqueeze(1)    # [n_anchors, n_pred, 3]
        target_anchored = t_c - t_c[0:1]                       # [n_target, 3]

        diff = pred_anchored.unsqueeze(2) - target_anchored.unsqueeze(0).unsqueeze(1)
        diff = diff - torch.round(diff)                        # Periodic wrap [-0.5, 0.5]
        cart_diff = torch.matmul(diff, lat_mat)                # True Ångström vectors
        dists = torch.sqrt((cart_diff ** 2).sum(dim=-1) + 1e-8) # [n_anchors, n_pred, n_target]

        # Pick best origin anchor via fast Chamfer score
        anchor_scores = dists.min(dim=2)[0].mean(dim=1) + dists.min(dim=1)[0].mean(dim=1)
        best_anchor = torch.argmin(anchor_scores)
        best_dist_matrix = dists[best_anchor]                  # [n, n]

        # 2. Build Hungarian cost matrix (detached from autograd)
        if predict_types:
            p_t = pred_type_logits[b, :n]
            t_t = target_types[b, :n]
            log_probs = F.log_softmax(p_t, dim=-1)
            ce_matrix = -log_probs[:, t_t]
            cost_matrix = (best_dist_matrix + type_cost_weight * ce_matrix).detach().cpu().numpy()
        else:
            cost_matrix = best_dist_matrix.detach().cpu().numpy()

        # 3. Solve optimal 1-to-1 slot assignment
        pred_ind, target_ind = linear_sum_assignment(cost_matrix)
        pred_ind_t = torch.tensor(pred_ind, dtype=torch.long, device=device)
        target_ind_t = torch.tensor(target_ind, dtype=torch.long, device=device)

        # 4. Accumulate differentiable coordinate & type losses
        total_coord_loss = total_coord_loss + best_dist_matrix[pred_ind_t, target_ind_t].mean()

        if predict_types:
            matched_type_loss = F.cross_entropy(
                p_t[pred_ind_t],
                t_t[target_ind_t],
                ignore_index=0,
                label_smoothing=label_smoothing
            )
            total_type_loss = total_type_loss + matched_type_loss

    return total_coord_loss / batch_size, total_type_loss / batch_size

# def periodic_hungarian_joint_loss(
#     pred_coords: torch.Tensor,            # [B, max_atoms, 3]
#     pred_type_logits: torch.Tensor | None,# [B, max_atoms, num_elements] or None for single-element (e.g. Carbon-24)
#     target_coords: torch.Tensor,          # [B, max_atoms, 3]
#     target_types: torch.Tensor | None,    # [B, max_atoms] (long, compact indices 1..K, 0 = padding) or None
#     target_lattice: torch.Tensor,         # [B, 6] (a, b, c, alpha, beta, gamma)
#     num_target_atoms: torch.Tensor,       # [B] number of real atoms per crystal
#     type_cost_weight: float = 0.5,        # Weight of element mismatch inside the Hungarian cost matrix
#     label_smoothing: float = 0.05         # Smoothing for cross-entropy to help rare elements
# ):
#     """
#     Computes permutation-invariant coordinate and (optionally) element-type reconstruction losses
#     using periodic Hungarian matching.

#     - Single-element mode (pred_type_logits is None): matches purely on periodic Cartesian distance
#       and returns (loss_coord, 0.0), preserving exact Carbon-24 behavior.
#     - Multi-element mode: matches using a joint cost (distance + type_cost_weight * CE) so that
#       predicted atom slots stay aligned with the right chemical species, then accumulates
#       differentiable coordinate and cross-entropy losses on the matched pairs.
#     """
#     batch_size = pred_coords.size(0)
#     device = pred_coords.device

#     # Initialize as tensors on the right device so zero-loss cases stay autograd-safe
#     total_coord_loss = torch.tensor(0.0, device=device)
#     total_type_loss = torch.tensor(0.0, device=device)
#     predict_types = pred_type_logits is not None and target_types is not None

#     for b in range(batch_size):
#         n = num_target_atoms[b].item()
#         if n == 0:
#             continue

#         # Slice active (non-padded) atom slots [n, ...]
#         p_c = pred_coords[b, :n]         # [n, 3]
#         t_c = target_coords[b, :n]       # [n, 3]

#         # 1. Pairwise periodic fractional distance matrix [n, n]
#         # Wrap differences into [-0.5, 0.5] to respect periodic boundary conditions
#         diff = p_c.unsqueeze(1) - t_c.unsqueeze(0)
#         diff = diff - torch.round(diff)

#         # Approximate Cartesian scaling using lattice lengths (a, b, c)
#         lengths = target_lattice[b, :3].view(1, 1, 3)
#         dist_matrix = torch.sqrt(((diff * lengths) ** 2).sum(dim=-1) + 1e-8)

#         # 2. Build Hungarian matching cost matrix (detached from autograd)
#         if predict_types:
#             p_t = pred_type_logits[b, :n]    # [n, num_elements]
#             t_t = target_types[b, :n]        # [n] compact class indices (0 = pad, 1..K = active elements)

#             # Pairwise negative log-likelihood matrix [n, n]:
#             # ce_matrix[i, j] = -log P(predicted slot i is target atom j's element)
#             log_probs = F.log_softmax(p_t, dim=-1)
#             ce_matrix = -log_probs[:, t_t]

#             # Combine geometry + chemistry cost so slots align with both position and element
#             cost_matrix = (dist_matrix + type_cost_weight * ce_matrix).detach().cpu().numpy()
#         else:
#             # Single-element mode (e.g., Carbon-24): match purely on periodic distance
#             cost_matrix = dist_matrix.detach().cpu().numpy()

#         # 3. Solve optimal 1-to-1 slot assignment on CPU
#         pred_ind, target_ind = linear_sum_assignment(cost_matrix)
#         pred_ind_t = torch.tensor(pred_ind, dtype=torch.long, device=device)
#         target_ind_t = torch.tensor(target_ind, dtype=torch.long, device=device)

#         # 4. Accumulate differentiable coordinate loss on matched pairs
#         matched_dist = dist_matrix[pred_ind_t, target_ind_t]
#         total_coord_loss = total_coord_loss + matched_dist.mean()

#         # 5. Accumulate differentiable element-type cross-entropy on the exact same matched pairs
#         if predict_types:
#             matched_type_loss = F.cross_entropy(
#                 p_t[pred_ind_t],
#                 t_t[target_ind_t],
#                 ignore_index=0,  # Ignore padding class index 0
#                 label_smoothing=label_smoothing
#             )
#             total_type_loss = total_type_loss + matched_type_loss

#     return total_coord_loss / batch_size, total_type_loss / batch_size



# class BinaryVAELoss(nn.Module):
#     def __init__(self, w_lattice: float = 10.0, w_mask: float = 1.0, w_coord: float = 2.0, beta: float = 0.5):
#         super().__init__()
#         self.w_lattice = w_lattice
#         self.w_mask = w_mask
#         self.w_coord = w_coord
#         self.beta = beta

#     def batch_marginal_kl(self, logits: torch.Tensor) -> torch.Tensor:
#         """
#         Encourages each bit to fire ~50% of the time across the batch while allowing
#         individual crystals to have confident 0 or 1 assignments.
#         """
#         q = torch.sigmoid(logits)
#         q_mean = torch.clamp(q.mean(dim=0), 1e-6, 1.0 - 1e-6)
#         kl = q_mean * torch.log(q_mean / 0.5) + (1.0 - q_mean) * torch.log((1.0 - q_mean) / 0.5)
#         return torch.sum(kl)

#     def periodic_chamfer_frac(self, pred_coords: torch.Tensor, target_coords: torch.Tensor, num_target_atoms: torch.Tensor) -> torch.Tensor:
#         batch_size = pred_coords.size(0)
#         total_chamfer = 0.0

#         for b in range(batch_size):
#             n_atoms = num_target_atoms[b].item()
#             pred_b = pred_coords[b, :n_atoms, :]
#             target_b = target_coords[b, :n_atoms, :]

#             # Periodic minimum-image difference in fractional space [-0.5, 0.5]
#             diff = pred_b.unsqueeze(1) - target_b.unsqueeze(0)
#             diff = diff - torch.round(diff)
#             dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)

#             total_chamfer += torch.mean(torch.min(dist_matrix, dim=1)[0]) + torch.mean(torch.min(dist_matrix, dim=0)[0])

#         return total_chamfer / batch_size

#     def forward(self, pred_lattice, pred_coords, pred_mask_logits, encoder_logits, target_lattice, target_coords, num_target_atoms):
#         lat_scale = torch.tensor([10.0, 10.0, 10.0, 180.0, 180.0, 180.0], device=pred_lattice.device)
#         loss_lattice = F.mse_loss(pred_lattice / lat_scale, target_lattice / lat_scale)

#         batch_size, max_atoms = pred_mask_logits.shape
#         target_mask = torch.zeros((batch_size, max_atoms), device=pred_lattice.device)
#         for b in range(batch_size):
#             target_mask[b, :num_target_atoms[b]] = 1.0
#         loss_mask = F.binary_cross_entropy_with_logits(pred_mask_logits, target_mask)

#         loss_coord = self.periodic_chamfer_frac(pred_coords, target_coords, num_target_atoms)
#         loss_kl = self.batch_marginal_kl(encoder_logits) if encoder_logits.size(0) > 1 else torch.tensor(0.0, device=pred_lattice.device)

#         loss_recon = self.w_lattice * loss_lattice + self.w_mask * loss_mask + self.w_coord * loss_coord
#         total_loss = loss_recon + self.beta * loss_kl

#         return total_loss, {
#             "loss_total": total_loss.item(),
#             "loss_recon": loss_recon.item(),
#             "loss_lattice": loss_lattice.item(),
#             "loss_mask": loss_mask.item(),
#             "loss_coord": loss_coord.item(),
#             "loss_kl": loss_kl.item()
#         }

class InfoMaxBinaryVAELoss(nn.Module):
    def __init__(
        self,
        w_lattice: float = 10.0,
        w_mask: float = 1.0,
        w_coord: float = 10.0,
        w_type: float = 2.0,
        beta: float = 0.05,
        type_cost_weight: float = 0.5,
        label_smoothing: float = 0.05
    ):
        super().__init__()
        self.w_lattice = w_lattice
        self.w_mask = w_mask
        self.w_coord = w_coord
        self.w_type = w_type
        self.beta = beta
        self.type_cost_weight = type_cost_weight
        self.label_smoothing = label_smoothing

    def mutual_info_regularizer(self, logits: torch.Tensor) -> torch.Tensor:
        q = torch.clamp(torch.sigmoid(logits), 1e-6, 1.0 - 1e-6)

        # 1. Batch-marginal KL: pushes average bit usage across batch toward 50%
        q_mean = torch.clamp(q.mean(dim=0), 1e-6, 1.0 - 1e-6)
        marginal_kl = torch.sum(
            q_mean * torch.log(q_mean / 0.5) + (1.0 - q_mean) * torch.log((1.0 - q_mean) / 0.5)
        )

        # 2. Sample conditional entropy: forces each crystal's bits to be confident (near 0 or 1)
        sample_entropy = -torch.sum(
            q * torch.log(q) + (1.0 - q) * torch.log(1.0 - q), dim=-1
        ).mean()

        return marginal_kl + 0.5 * sample_entropy

    def periodic_chamfer_frac(self, pred_coords, target_coords, num_target_atoms):
        batch_size = pred_coords.size(0)
        total_chamfer = 0.0
        for b in range(batch_size):
            n_atoms = num_target_atoms[b].item()
            diff = pred_coords[b, :n_atoms].unsqueeze(1) - target_coords[b, :n_atoms].unsqueeze(0)
            diff = diff - torch.round(diff)
            dist_matrix = torch.sqrt((diff ** 2).sum(dim=-1) + 1e-8)
            total_chamfer += torch.mean(torch.min(dist_matrix, dim=1)[0]) + torch.mean(torch.min(dist_matrix, dim=0)[0])
        return total_chamfer / batch_size

    def forward(
        self,
        pred_lattice,
        pred_coords,
        pred_mask_logits,
        pred_type_logits,      # [B, max_atoms, num_elements] or None (single-element mode)
        encoder_logits,
        target_lattice,
        target_coords,
        target_types,          # [B, max_atoms] (long, compact indices 1..K, 0 = padding) or None
        num_target_atoms
    ):
        # 1. Normalized lattice parameter MSE (scaled for MP-20 / Perovskites)
        lat_scale = torch.tensor([20.0, 20.0, 20.0, 180.0, 180.0, 180.0], device=pred_lattice.device)
        loss_lattice = F.mse_loss(pred_lattice / lat_scale, target_lattice / lat_scale)

        # 2. Atom existence mask BCE
        batch_size, max_atoms = pred_mask_logits.shape
        target_mask = torch.zeros((batch_size, max_atoms), device=pred_lattice.device)
        for b in range(batch_size):
            target_mask[b, :num_target_atoms[b]] = 1.0
        loss_mask = F.binary_cross_entropy_with_logits(pred_mask_logits, target_mask)

        # 3. Permutation-invariant coordinate + (optional) element-type loss via Hungarian matching
        loss_coord, loss_type = periodic_hungarian_joint_loss(
            pred_coords=pred_coords,
            pred_type_logits=pred_type_logits,
            target_coords=target_coords,
            target_types=target_types,
            target_lattice=target_lattice,
            num_target_atoms=num_target_atoms,
            type_cost_weight=self.type_cost_weight,
            label_smoothing=self.label_smoothing
        )

        # 4. Mutual information / KL regularizer on binary encoder logits
        loss_mi = (
            self.mutual_info_regularizer(encoder_logits)
            if encoder_logits.size(0) > 1
            else torch.tensor(0.0, device=pred_lattice.device)
        )

        # 5. Combine reconstruction terms (skip type loss in single-element mode)
        loss_recon = (
            self.w_lattice * loss_lattice
            + self.w_mask * loss_mask
            + self.w_coord * loss_coord
        )
        if pred_type_logits is not None:
            loss_recon = loss_recon + self.w_type * loss_type

        total_loss = loss_recon + self.beta * loss_mi

        return total_loss, {
            "loss_total": total_loss.item(),
            "loss_recon": loss_recon.item(),
            "loss_lattice": loss_lattice.item(),
            "loss_mask": loss_mask.item(),
            "loss_coord": loss_coord.item(),
            "loss_type": loss_type.item() if torch.is_tensor(loss_type) else float(loss_type),
            "loss_kl": loss_mi.item()
        }

# def decode_to_pymatgen_structure(
#     lattice_param: torch.Tensor,
#     frac_coords: torch.Tensor,
#     mask_logits: torch.Tensor,
#     threshold: float = 0.5
# ) -> Structure:
#     """
#     Converts single-sample decoded PyTorch tensors into a Pymatgen Structure object.
#     """
#     # 1. Construct Pymatgen Lattice from [a, b, c, alpha, beta, gamma]
#     a, b, c, alpha, beta, gamma = lattice_param.detach().cpu().numpy()
#     lattice = Lattice.from_parameters(a, b, c, alpha, beta, gamma)

#     # 2. Filter active Carbon atom positions based on site probabilities
#     mask_probs = torch.sigmoid(mask_logits).detach().cpu().numpy()
#     active_indices = np.where(mask_probs >= threshold)[0]

#     # Fallback: If no site passes threshold, select top 4 highest probability sites
#     if len(active_indices) == 0:
#         active_indices = np.argsort(mask_probs)[-4:]

#     active_coords = frac_coords[active_indices].detach().cpu().numpy()
#     species = ["C"] * len(active_indices)

#     # 3. Instantiate Pymatgen Structure
#     reconstructed_structure = Structure(
#         lattice=lattice,
#         species=species,
#         coords=active_coords,
#         coords_are_cartesian=False
#     )
#     return reconstructed_structure