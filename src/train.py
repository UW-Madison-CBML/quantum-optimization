import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os
from pymatgen.core import Structure
from tqdm import tqdm
from pymatgen.core import Structure, Lattice
from pymatgen.analysis.structure_matcher import StructureMatcher
import csv

def parse_cif_for_vae(cif_str: str, radius: float = 5.0, max_num_nbr: int = 12, max_atoms: int = 24):
    struct = Structure.from_str(cif_str, fmt="cif")
    struct = struct.get_reduced_structure()
    
    lat = struct.lattice
    target_lattice = torch.tensor(
        [lat.a, lat.b, lat.c, lat.alpha, lat.beta, lat.gamma], dtype=torch.float32
    )

    # Fractional Coordinates & Atomic Numbers padded to max_atoms
    num_atoms = min(len(struct), max_atoms)
    frac_coords = torch.zeros((max_atoms, 3), dtype=torch.float32)
    target_types = torch.zeros((max_atoms,), dtype=torch.long)  # 0 = padding

    coords_np = np.array([site.frac_coords for site in struct[:num_atoms]])
    frac_coords[:num_atoms] = torch.tensor(coords_np, dtype=torch.float32)
    target_types[:num_atoms] = torch.tensor([site.specie.number for site in struct[:num_atoms]], dtype=torch.long)

    # Graph Inputs for Encoder (1D long tensor for nn.Embedding)
    atomic_numbers = [site.specie.number for site in struct]
    
    # Graph Inputs for Encoder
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
    x_types = torch.tensor(atomic_numbers, dtype=torch.long)

    return {
        "atom_types": x_types,   # Renamed from "h" (or keep as "h" if you prefer)
        "pos": coords_cart,
        "edge_index": edge_index,
        "edge_dist": edge_dist,
        "num_nodes": len(atomic_numbers),
        "target_lattice": target_lattice,
        "target_coords": frac_coords,
        "target_types": target_types,
        "num_target_atoms": torch.tensor(num_atoms, dtype=torch.long)
    }

class CIFDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        cif_col: str = 'cif',
        radius: float = 5.0,
        max_num_nbr: int = 12,
        max_atoms: int = 24,
        show_progress: bool = True
    ):
        self.cached_graphs = []
        cif_series = df[cif_col].tolist()
        iterator = tqdm(cif_series, desc="Pre-caching crystal graphs") if show_progress else cif_series

        for cif_str in iterator:
            self.cached_graphs.append(
                parse_cif_for_vae(
                    cif_str,
                    radius=radius,
                    max_num_nbr=max_num_nbr,
                    max_atoms=max_atoms
                )
            )

    def __len__(self):
        return len(self.cached_graphs)

    def __getitem__(self, idx):
        return self.cached_graphs[idx]
    
def collate_vae_batch(batch):
    batch_types, batch_pos, batch_edge_index, batch_edge_dist, batch_idx = [], [], [], [], []
    target_lattices, target_coords, target_types, num_target_atoms = [], [], [], []
    node_offset = 0

    for g_idx, graph in enumerate(batch):
        num_nodes = graph["num_nodes"]
        batch_types.append(graph["atom_types"])
        batch_pos.append(graph["pos"])
        batch_edge_dist.append(graph["edge_dist"])
        batch_edge_index.append(graph["edge_index"] + node_offset)
        batch_idx.append(torch.full((num_nodes,), g_idx, dtype=torch.long))
        node_offset += num_nodes

        target_lattices.append(graph["target_lattice"].unsqueeze(0))
        target_coords.append(graph["target_coords"].unsqueeze(0))
        target_types.append(graph["target_types"].unsqueeze(0))
        num_target_atoms.append(graph["num_target_atoms"].unsqueeze(0))

    return {
        "atom_types": torch.cat(batch_types, dim=0),
        "pos": torch.cat(batch_pos, dim=0),
        "edge_index": torch.cat(batch_edge_index, dim=1),
        "edge_dist": torch.cat(batch_edge_dist, dim=0),
        "batch_idx": torch.cat(batch_idx, dim=0),
        "target_lattice": torch.cat(target_lattices, dim=0),
        "target_coords": torch.cat(target_coords, dim=0),
        "target_types": torch.cat(target_types, dim=0),
        "num_target_atoms": torch.cat(num_target_atoms, dim=0)
    }
    
def decode_to_pymatgen_structure(pred_lattice, pred_coords, pred_mask_logits, pred_type_logits, idx_to_z: torch.Tensor = None,  threshold: float = 0.5) -> Structure:
    """Converts single-sample decoder outputs into a Pymatgen Structure with predicted elements."""
    lat = pred_lattice.detach().cpu().numpy()
    lattice = Lattice.from_parameters(
        a=float(lat[0]), b=float(lat[1]), c=float(lat[2]),
        alpha=float(lat[3]), beta=float(lat[4]), gamma=float(lat[5])
    )
    
    probs = torch.sigmoid(pred_mask_logits).detach().cpu()
    active = probs > threshold
    if active.sum().item() == 0:
        active[torch.argmax(probs)] = True

    coords = (pred_coords[active].detach().cpu().numpy()) % 1.0
    
    if pred_type_logits is None:
        # Single-element mode: read the sole element directly from idx_to_z[1]
        z_val = int(idx_to_z[1].item()) if idx_to_z is not None else 6
        species = [z_val] * len(coords)
    else:
        active_logits = pred_type_logits[active, 1:].detach().cpu()  # skip padding index 0
        class_ids = torch.argmax(active_logits, dim=-1) + 1          # 1..K
        species = idx_to_z.cpu()[class_ids].tolist() if idx_to_z is not None else class_ids.tolist()

    return Structure(lattice, species, coords)


@torch.no_grad()
def evaluate_binary_vae(
    model: nn.Module,
    criterion: nn.Module,
    test_dataloader: DataLoader,
    train_dataloader: DataLoader = None,
    device: torch.device = None,
    compute_rms: bool = False,
    max_rms_samples: int = 200
) -> dict:
    """
    Evaluates FullBinaryVAE on a test DataLoader.
    If train_dataloader is provided, calibrates encoder BatchNorm stats on train data first
    so eval() thresholds match current weights without leaking test statistics.
    """
    if device is None:
        device = next(model.parameters()).device

    if train_dataloader is not None:
        calibrate_encoder_bn(model, train_dataloader, device)

    model.eval()
    metrics = {
        "total": 0.0, "recon": 0.0, "lat": 0.0, "mask": 0.0, "coord": 0.0, "type": 0.0, "kl": 0.0
    }
    all_bitstrings = []
    matcher = StructureMatcher(ltol=0.3, stol=0.5, angle_tol=10.0) if compute_rms else None
    rms_values = []
    matched_count = 0
    evaluated_structs = 0

    for batch in test_dataloader:
        pos = batch["pos"].to(device)
        edge_index = batch["edge_index"].to(device)
        edge_dist = batch["edge_dist"].to(device)
        batch_idx = batch["batch_idx"].to(device)
        target_lattice = batch["target_lattice"].to(device)
        target_coords = batch["target_coords"].to(device)
        num_target_atoms = batch["num_target_atoms"].to(device)
        atom_types = batch["atom_types"].to(device)
        target_types = batch["target_types"].to(device)

        outputs = model(
            atom_types,
            pos,
            edge_index,
            edge_dist,
            batch_idx=batch_idx,
            target_lattice=target_lattice,
            temp=0.1,
            hard=True
        )

        # Map raw atomic numbers Z -> compact class indices [0..K] for multi-element loss
        pred_type_logits = outputs["pred_type_logits"]
        compact_target_types = (
            model.encode_types(target_types)
            if pred_type_logits is not None
            else target_types
        )

        _, breakdown = criterion(
            outputs["pred_lattice"],
            outputs["pred_coords"],
            outputs["pred_mask_logits"],
            pred_type_logits,
            outputs["encoder_logits"],
            target_lattice,
            target_coords,
            compact_target_types,
            num_target_atoms
        )

        metrics["type"] += breakdown["loss_type"]
        metrics["total"] += breakdown["loss_total"]
        metrics["recon"] += breakdown["loss_recon"]
        metrics["lat"] += breakdown["loss_lattice"]
        metrics["mask"] += breakdown["loss_mask"]
        metrics["coord"] += breakdown["loss_coord"]
        metrics["kl"] += breakdown["loss_kl"]

        all_bitstrings.append(outputs["discrete_z"].int().cpu())

        # Optional crystallographic StructureMatcher RMS evaluation
        if compute_rms and evaluated_structs < max_rms_samples:
            batch_size = target_lattice.size(0)
            for b in range(batch_size):
                if evaluated_structs >= max_rms_samples:
                    break
                n = num_target_atoms[b].item()
                t_lat = target_lattice[b].cpu().numpy()
                orig_species = target_types[b, :n].cpu().tolist()
                orig_struct = Structure(
                    Lattice.from_parameters(*t_lat),
                    orig_species,
                    target_coords[b, :n].cpu().numpy()
                )
                recon_struct = decode_to_pymatgen_structure(
                    outputs["pred_lattice"][b],
                    outputs["pred_coords"][b],
                    outputs["pred_mask_logits"][b],
                    pred_type_logits[b] if pred_type_logits is not None else None,
                    idx_to_z=model.idx_to_z
                )
                rms_res = matcher.get_rms_dist(orig_struct, recon_struct)
                if rms_res is not None:
                    matched_count += 1
                    rms_values.append(rms_res[0])
                evaluated_structs += 1

    num_batches = max(1, len(test_dataloader))
    for k in metrics:
        metrics[k] /= num_batches

    z_all = torch.cat(all_bitstrings, dim=0)
    unique_codes = len(set(map(tuple, z_all.tolist())))
    bit_rates = z_all.float().mean(dim=0)
    active_bits = ((bit_rates >= 0.05) & (bit_rates <= 0.95)).sum().item()

    metrics["unique_bitstrings"] = unique_codes
    metrics["total_samples"] = z_all.size(0)
    metrics["active_bits"] = active_bits
    metrics["total_bits"] = z_all.size(1)

    if compute_rms and evaluated_structs > 0:
        metrics["match_rate"] = matched_count / evaluated_structs
        metrics["mean_rms"] = float(sum(rms_values) / len(rms_values)) if rms_values else float("nan")

    return metrics

@torch.no_grad()
def calibrate_encoder_bn(model: nn.Module, dataloader: DataLoader, device: torch.device):
    """Computes exact dataset-wide mean and variance for bit_bn."""
    bn = model.encoder.bit_bn
    old_momentum = bn.momentum
    bn.reset_running_stats()
    bn.momentum = None  # Cumulative moving average = exact dataset mean/var

    model.train()
    for batch in dataloader:
        model(
            batch["atom_types"].to(device),
            batch["pos"].to(device),
            batch["edge_index"].to(device),
            batch["edge_dist"].to(device),
            batch_idx=batch["batch_idx"].to(device),
            target_lattice=batch["target_lattice"].to(device),
        )

    bn.momentum = old_momentum
    model.eval()

@torch.no_grad()
def evaluate_bit_health(model: nn.Module, dataloader: DataLoader, device: torch.device):
    model.eval()
    all_z = []
    for batch in dataloader:
        out = model(
            batch["atom_types"].to(device),
            batch["pos"].to(device),
            batch["edge_index"].to(device),
            batch["edge_dist"].to(device),
            batch_idx=batch["batch_idx"].to(device),
            target_lattice=batch["target_lattice"].to(device),
        )
        all_z.append(out["discrete_z"].int().cpu())

    z = torch.cat(all_z, dim=0)  # [N_total, 32]
    unique_count = len(set(map(tuple, z.tolist())))
    bit_rates = z.float().mean(dim=0)
    dead_bits = ((bit_rates < 0.05) | (bit_rates > 0.95)).sum().item()

    print(f"Dataset-wide unique bitstrings: {unique_count} / {z.size(0)}")
    print(f"Dead/saturated bits (<5% or >95%): {dead_bits} / {z.size(1)}")
    print("Per-bit activation rates:", bit_rates.round(decimals=2).tolist())

def train_binary_vae_pipeline(
    model: nn.Module,
    criterion: nn.Module,
    dataloader: DataLoader,
    test_dataloader: DataLoader = None,
    num_epochs: int = 80,
    lr: float = 1e-3,
    beta_max: float = 0.005,
    warmup_epochs: int = 10,
    eval_every: int = 5,
    save_every: int = 10,
    checkpoint_dir: str = "./vae_checkpoints",
    log_csv: str = "training_stats.csv"
):
    os.makedirs(checkpoint_dir, exist_ok=True)
    csv_path = os.path.join(checkpoint_dir, log_csv)
    csv_fields = [
        "epoch", "lr", "temp", "beta",
        "train_total", "train_recon", "train_lat", "train_mask", "train_coord", "train_type", "train_kl",
        "test_total", "test_recon", "test_lat", "test_mask", "test_coord", "test_type", "test_kl",
        "test_unique_bitstrings", "test_total_samples", "test_active_bits", "test_total_bits",
        "test_match_rate", "test_mean_rms"
    ]

    with open(csv_path, mode="w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    best_test_recon = float("inf")
    print(f"=== Training Binary VAE on Device: {device} (logging to {csv_path}) ===")

    for epoch in range(1, num_epochs + 1):
        model.train()
        current_temp = max(0.2, 1.0 * (0.97 ** (epoch - 1)))
        current_beta = beta_max * min(1.0, epoch / max(1, warmup_epochs))
        criterion.beta = current_beta

        epoch_metrics = {
            "total": 0.0, "recon": 0.0, "lat": 0.0, "mask": 0.0, "coord": 0.0, "type": 0.0, "kl": 0.0
        }

        for batch in dataloader:
            pos = batch["pos"].to(device)
            atom_types = batch["atom_types"].to(device)
            edge_index = batch["edge_index"].to(device)
            edge_dist = batch["edge_dist"].to(device)
            batch_idx = batch["batch_idx"].to(device)
            target_lattice = batch["target_lattice"].to(device)
            target_coords = batch["target_coords"].to(device)
            num_target_atoms = batch["num_target_atoms"].to(device)
            target_types = batch["target_types"].to(device)

            optimizer.zero_grad()

            outputs = model(
                atom_types, pos, edge_index, edge_dist,
                batch_idx=batch_idx,
                target_lattice=target_lattice,
                temp=current_temp,
                hard=True
            )

            # Map raw atomic numbers Z -> compact class indices [0..K] for multi-element loss
            pred_type_logits = outputs["pred_type_logits"]
            compact_target_types = (
                model.encode_types(target_types)
                if pred_type_logits is not None
                else target_types
            )

            loss, breakdown = criterion(
                outputs["pred_lattice"],
                outputs["pred_coords"],
                outputs["pred_mask_logits"],
                pred_type_logits,
                outputs["encoder_logits"],
                target_lattice,
                target_coords,
                compact_target_types,
                num_target_atoms
            )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_metrics["total"] += breakdown["loss_total"]
            epoch_metrics["recon"] += breakdown["loss_recon"]
            epoch_metrics["lat"] += breakdown["loss_lattice"]
            epoch_metrics["mask"] += breakdown["loss_mask"]
            epoch_metrics["coord"] += breakdown["loss_coord"]
            epoch_metrics["kl"] += breakdown["loss_kl"]
            epoch_metrics["type"] += breakdown["loss_type"]

        num_batches = len(dataloader)
        for k in epoch_metrics:
            epoch_metrics[k] /= num_batches

        log_msg = (
            f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
            f"Train Loss: {epoch_metrics['total']:.4f} "
            f"(Rec: {epoch_metrics['recon']:.4f}, Coord: {epoch_metrics['coord']:.3f} Å, Type: {epoch_metrics['type']:.3f}) | "
            f"β: {current_beta:.4f}"
        )

        # Prepare CSV row for this epoch
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "temp": current_temp,
            "beta": current_beta,
            "train_total": epoch_metrics["total"],
            "train_recon": epoch_metrics["recon"],
            "train_lat": epoch_metrics["lat"],
            "train_mask": epoch_metrics["mask"],
            "train_coord": epoch_metrics["coord"],
            "train_type": epoch_metrics["type"],
            "train_kl": epoch_metrics["kl"],
        }

        # Periodic evaluation on test_dataloader
        if test_dataloader is not None and (epoch % eval_every == 0 or epoch == num_epochs):
            test_metrics = evaluate_binary_vae(
                model=model,
                criterion=criterion,
                test_dataloader=test_dataloader,
                train_dataloader=dataloader,
                device=device,
                compute_rms=(epoch == num_epochs)
            )
            log_msg += (
                f" || Test Rec: {test_metrics['recon']:.4f} "
                f"(Coord: {test_metrics['coord']:.3f} Å, Type: {test_metrics['type']:.3f}) | "
                f"Unique: {test_metrics['unique_bitstrings']}/{test_metrics['total_samples']}"
            )

            row.update({
                "test_total": test_metrics["total"],
                "test_recon": test_metrics["recon"],
                "test_lat": test_metrics["lat"],
                "test_mask": test_metrics["mask"],
                "test_coord": test_metrics["coord"],
                "test_type": test_metrics["type"],
                "test_kl": test_metrics["kl"],
                "test_unique_bitstrings": test_metrics["unique_bitstrings"],
                "test_total_samples": test_metrics["total_samples"],
                "test_active_bits": test_metrics["active_bits"],
                "test_total_bits": test_metrics["total_bits"],
                "test_match_rate": test_metrics.get("match_rate", ""),
                "test_mean_rms": test_metrics.get("mean_rms", ""),
            })

            if test_metrics["recon"] < best_test_recon:
                best_test_recon = test_metrics["recon"]
                best_path = os.path.join(checkpoint_dir, "best_binary_vae.pt")
                torch.save({
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "test_recon": best_test_recon,
                    "test_metrics": test_metrics
                }, best_path)
                log_msg += " [Best Saved]"

        # Append row immediately so stats are preserved even if training is interrupted
        with open(csv_path, mode="a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow(row)

        print(log_msg)

        if epoch % save_every == 0 or epoch == num_epochs:
            calibrate_encoder_bn(model, dataloader, device)
            checkpoint_path = os.path.join(checkpoint_dir, f"binary_vae_epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": epoch_metrics["total"],
                "temp": current_temp,
                "beta": current_beta
            }, checkpoint_path)

# def train_binary_vae_pipeline(
#     model: nn.Module,
#     criterion: nn.Module,
#     dataloader: DataLoader,
#     num_epochs: int = 50,
#     lr: float = 1e-3,
#     beta_max: float = 0.1,
#     warmup_epochs: int = 10,
#     save_every: int = 5,
#     checkpoint_dir: str = "./checkpoints"
# ):
#     os.makedirs(checkpoint_dir, exist_ok=True)
#     optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model.to(device)

#     temp_start = 1.0
#     temp_min = 0.1

#     print(f"=== Training Binary VAE on Device: {device} ===")

#     for epoch in range(1, num_epochs + 1):
#         model.train()
        
#         # 1. Temperature Annealing: High tau (smooth gradients) -> Low tau (discrete bits)
#         # current_temp = max(temp_min, temp_start * (0.95 ** (epoch - 1)))
#         current_temp = max(0.2, 1.0 * (0.97 ** (epoch - 1)))
        
#         # 2. Beta KL Warm-Up: Linear ramp to prevent bit collapse in early epochs
#         current_beta = beta_max * min(1.0, epoch / max(1, warmup_epochs))
#         criterion.beta = current_beta

#         epoch_metrics = {
#             "total": 0.0, "recon": 0.0, "lat": 0.0, "mask": 0.0, "coord": 0.0, "kl": 0.0
#         }

#         for batch in dataloader:
#             h = batch["h"].to(device)
#             pos = batch["pos"].to(device)
#             edge_index = batch["edge_index"].to(device)
#             edge_dist = batch["edge_dist"].to(device)
#             batch_idx = batch["batch_idx"].to(device)
            
#             target_lattice = batch["target_lattice"].to(device)
#             target_coords = batch["target_coords"].to(device)
#             num_target_atoms = batch["num_target_atoms"].to(device)

#             optimizer.zero_grad()

#             outputs = model(
#                 h, pos, edge_index, edge_dist, batch_idx=batch_idx, temp=current_temp, hard=False, target_lattice=target_lattice
#             )

#             loss, breakdown = criterion(
#                 outputs["pred_lattice"],
#                 outputs["pred_coords"],
#                 outputs["pred_mask_logits"],
#                 outputs["encoder_logits"],
#                 target_lattice,
#                 target_coords,
#                 num_target_atoms
#             )

#             loss.backward()
            
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             # Accumulate logs
#             epoch_metrics["total"] += breakdown["loss_total"]
#             epoch_metrics["recon"] += breakdown["loss_recon"]
#             epoch_metrics["lat"] += breakdown["loss_lattice"]
#             epoch_metrics["mask"] += breakdown["loss_mask"]
#             epoch_metrics["coord"] += breakdown["loss_coord"]
#             epoch_metrics["kl"] += breakdown["loss_kl"]

#         # Average metrics per batch
#         num_batches = len(dataloader)
#         for k in epoch_metrics:
#             epoch_metrics[k] /= num_batches

#         print(
#             f"Epoch [{epoch:02d}/{num_epochs:02d}] | "
#             f"Loss: {epoch_metrics['total']:.4f} (Rec: {epoch_metrics['recon']:.4f}, KL: {epoch_metrics['kl']:.4f}) | "
#             f"τ: {current_temp:.3f} | β: {current_beta:.3f}"
#         )

#         # Save Checkpoint
#         if epoch % save_every == 0 or epoch == num_epochs:
#             calibrate_encoder_bn(model, dataloader, device)
#             checkpoint_path = os.path.join(checkpoint_dir, f"binary_vae_epoch_{epoch}.pt")
#             torch.save({
#                 'epoch': epoch,
#                 'model_state_dict': model.state_dict(),
#                 'optimizer_state_dict': optimizer.state_dict(),
#                 'loss': epoch_metrics['total'],
#                 'temp': current_temp,
#                 'beta': current_beta
#             }, checkpoint_path)
#             print(f" -> Checkpoint saved (calibrated): {checkpoint_path}")
