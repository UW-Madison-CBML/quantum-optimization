import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from pymatgen.core import Structure

def parse_cif_for_vae(cif_str: str, radius: float = 5.0, max_num_nbr: int = 12, max_atoms: int = 24):
    struct = Structure.from_str(cif_str, fmt="cif")
    
    lat = struct.lattice
    target_lattice = torch.tensor(
        [lat.a, lat.b, lat.c, lat.alpha, lat.beta, lat.gamma], dtype=torch.float32
    )

    # Fractional Coordinates padded to max_atoms
    num_atoms = min(len(struct), max_atoms)
    frac_coords = torch.zeros((max_atoms, 3), dtype=torch.float32)
    coords_np = np.array([site.frac_coords for site in struct[:num_atoms]])
    frac_coords[:num_atoms] = torch.tensor(coords_np, dtype=torch.float32)

    # Graph Inputs for Encoder
    atomic_numbers = [site.specie.number for site in struct]
    coords_cart = torch.tensor(struct.cart_coords, dtype=torch.float32)
    all_neighbors = struct.get_all_neighbors(radius, include_index=True)
    
    src_list, dst_list, dist_list = [], [], []
    for i, nbrs in enumerate(all_neighbors):
        nbrs = sorted(nbrs, key=lambda x: x.nn_distance)[:max_num_nbr]
        for nbr in nbrs:
            src_list.append(i)
            dst_list.append(nbr.index)
            dist_list.append(nbr.nn_distance)
            
    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_dist = torch.tensor(dist_list, dtype=torch.float32).unsqueeze(-1)
    x_features = torch.tensor(atomic_numbers, dtype=torch.float32).unsqueeze(-1)

    return {
        "h": x_features,
        "pos": coords_cart,
        "edge_index": edge_index,
        "edge_dist": edge_dist,
        "num_nodes": len(atomic_numbers),
        "target_lattice": target_lattice,
        "target_coords": frac_coords,
        "num_target_atoms": torch.tensor(num_atoms, dtype=torch.long)
    }

class CIFDataset(Dataset):
    def __init__(self, df: pd.DataFrame, cif_col: str = 'cif', radius: float = 5.0, max_atoms: int = 24):
        self.df = df
        self.cif_col = cif_col
        self.radius = radius
        self.max_atoms = max_atoms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        cif_str = self.df[self.cif_col].iloc[idx]
        return parse_cif_for_vae(cif_str, radius=self.radius, max_atoms=self.max_atoms)

def collate_vae_batch(batch):
    batch_h, batch_pos, batch_edge_index, batch_edge_dist, batch_idx = [], [], [], [], []
    target_lattices, target_coords, num_target_atoms = [], [], []
    node_offset = 0

    for g_idx, graph in enumerate(batch):
        num_nodes = graph["num_nodes"]
        batch_h.append(graph["h"])
        batch_pos.append(graph["pos"])
        batch_edge_dist.append(graph["edge_dist"])
        batch_edge_index.append(graph["edge_index"] + node_offset)
        batch_idx.append(torch.full((num_nodes,), g_idx, dtype=torch.long))
        node_offset += num_nodes

        target_lattices.append(graph["target_lattice"].unsqueeze(0))
        target_coords.append(graph["target_coords"].unsqueeze(0))
        num_target_atoms.append(graph["num_target_atoms"].unsqueeze(0))

    return {
        "h": torch.cat(batch_h, dim=0),
        "pos": torch.cat(batch_pos, dim=0),
        "edge_index": torch.cat(batch_edge_index, dim=1),
        "edge_dist": torch.cat(batch_edge_dist, dim=0),
        "batch_idx": torch.cat(batch_idx, dim=0),
        "target_lattice": torch.cat(target_lattices, dim=0),
        "target_coords": torch.cat(target_coords, dim=0),
        "num_target_atoms": torch.cat(num_target_atoms, dim=0)
    }


def train_binary_vae_pipeline(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    num_epochs: int = 50,
    lr: float = 1e-3,
    beta_max: float = 0.1,
    warmup_epochs: int = 10,
    save_every: int = 5,
    checkpoint_dir: str = "./checkpoints"
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    temp_start = 1.0
    temp_min = 0.1

    print(f"=== Training Binary VAE on Device: {device} ===")

    for epoch in range(1, num_epochs + 1):
        model.train()
        
        # 1. Temperature Annealing: High tau (smooth gradients) -> Low tau (discrete bits)
        # current_temp = max(temp_min, temp_start * (0.95 ** (epoch - 1)))
        current_temp = max(0.2, 1.0 * (0.97 ** (epoch - 1)))
        
        # 2. Beta KL Warm-Up: Linear ramp to prevent bit collapse in early epochs
        current_beta = beta_max * min(1.0, epoch / max(1, warmup_epochs))
        criterion.beta = current_beta

        epoch_metrics = {
            "total": 0.0, "recon": 0.0, "lat": 0.0, "mask": 0.0, "coord": 0.0, "kl": 0.0
        }

        for batch in dataloader:
            h = batch["h"].to(device)
            pos = batch["pos"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_dist = batch["edge_dist"].to(device)
            batch_idx = batch["batch_idx"].to(device)
            
            target_lattice = batch["target_lattice"].to(device)
            target_coords = batch["target_coords"].to(device)
            num_target_atoms = batch["num_target_atoms"].to(device)

            optimizer.zero_grad()

            outputs = model(
                h, pos, edge_index, edge_dist, batch_idx=batch_idx, temp=current_temp, hard=False, target_lattice=target_lattice
            )

            loss, breakdown = criterion(
                outputs["pred_lattice"],
                outputs["pred_coords"],
                outputs["pred_mask_logits"],
                outputs["encoder_logits"],
                target_lattice,
                target_coords,
                num_target_atoms
            )

            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Accumulate logs
            epoch_metrics["total"] += breakdown["loss_total"]
            epoch_metrics["recon"] += breakdown["loss_recon"]
            epoch_metrics["lat"] += breakdown["loss_lattice"]
            epoch_metrics["mask"] += breakdown["loss_mask"]
            epoch_metrics["coord"] += breakdown["loss_coord"]
            epoch_metrics["kl"] += breakdown["loss_kl"]

        # Average metrics per batch
        num_batches = len(dataloader)
        for k in epoch_metrics:
            epoch_metrics[k] /= num_batches

        print(
            f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
            f"Loss: {epoch_metrics['total']:.4f} (Rec: {epoch_metrics['recon']:.4f}, KL: {epoch_metrics['kl']:.4f}) | "
            f"τ: {current_temp:.3f} | β: {current_beta:.3f}"
        )

        # Save Checkpoint
        if epoch % save_every == 0 or epoch == num_epochs:
            checkpoint_path = os.path.join(checkpoint_dir, f"binary_vae_epoch_{epoch}.pt")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': epoch_metrics['total'],
                'temp': current_temp,
                'beta': current_beta
            }, checkpoint_path)
            print(f" -> Checkpoint saved: {checkpoint_path}")