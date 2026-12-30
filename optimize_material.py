import pandas as pd
from pymatgen.core import Structure
import py3Dmol
import torch 
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pymatgen.core import Lattice, Structure
from torch.utils.data import Dataset, DataLoader
from pymatgen.analysis.structure_matcher import StructureMatcher
from chgnet.model import CHGNet, StructOptimizer

from src.QEVO import QEVOMaterialOptimizer
from src.train import CIFDataset, collate_vae_batch, train_binary_vae_pipeline, parse_cif_for_vae, evaluate_binary_vae, decode_to_pymatgen_structure
from src.model import MaterialBinaryVAEEncoder, MaterialDecoder, FullBinaryVAE, InfoMaxBinaryVAELoss
from src.SurrogateMaterialEvaluator import MultiPropertyMaterialEvaluator

# load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Parameters
K_BITS = 32
MAX_ATOMS = 24
BATCH_SIZE = 32

encoder = MaterialBinaryVAEEncoder(
    num_elements=100,
    hidden_dim=128,
    latent_bits=K_BITS,
    num_gaussians=32,
    cutoff=6.0
)

decoder = MaterialDecoder(latent_bits=K_BITS, max_atoms=MAX_ATOMS, num_elements=100, hidden_dim=128)
bvae = FullBinaryVAE(encoder, decoder)


checkpoint = torch.load(
    "./saved_models/checkpoints_mp_20/best_binary_vae.pt",
    weights_only=True,
    map_location=device
)

# 2. Extract only the model weights
bvae = FullBinaryVAE(encoder, decoder)
bvae.load_state_dict(checkpoint["model_state_dict"])
bvae.eval()



def structure_from_bitstring(
    model: torch.nn.Module,
    bitstring,
    threshold: float = 0.5
) -> Structure:
    """
    Decodes a single binary vector (list, np.ndarray, tensor, or '0101...' string)
    into a multi-element Pymatgen Structure.
    """
    device = next(model.parameters()).device
    model.eval()

    if isinstance(bitstring, str):
        bit_arr = np.array([int(b) for b in bitstring.strip()], dtype=np.float32)
    elif isinstance(bitstring, torch.Tensor):
        bit_arr = bitstring.detach().cpu().numpy().astype(np.float32)
    else:
        bit_arr = np.asarray(bitstring, dtype=np.float32)

    z = torch.from_numpy(bit_arr).to(device).view(1, -1)

    with torch.no_grad():
        pred_lattice, pred_coords, pred_mask_logits, pred_type_logits = model.decoder(z)

    return decode_to_pymatgen_structure(
        pred_lattice[0],
        pred_coords[0],
        pred_mask_logits[0],
        pred_type_logits[0],
        threshold=threshold
    )


def structures_from_bitstrings(
    model: torch.nn.Module,
    bitstrings,
    threshold: float = 0.5
) -> list[Structure]:
    """
    Batched version for QEVO populations: decodes [N, K_BITS] in a single forward pass.
    """
    device = next(model.parameters()).device
    model.eval()

    if isinstance(bitstrings, torch.Tensor):
        z = bitstrings.to(device=device, dtype=torch.float32)
    else:
        z = torch.from_numpy(np.asarray(bitstrings, dtype=np.float32)).to(device)

    with torch.no_grad():
        pred_lattice, pred_coords, pred_mask_logits, pred_type_logits = model.decoder(z)

    return [
        decode_to_pymatgen_structure(
            pred_lattice[i],
            pred_coords[i],
            pred_mask_logits[i],
            pred_type_logits[i],
            threshold=threshold
        )
        for i in range(z.size(0))
    ]


def binary_to_logits(binary_str: str) -> list[int]:
    return [1 if bit == '1' else -1 for bit in binary_str]


# build surrogate evaluator

evaluator = MultiPropertyMaterialEvaluator(
    use_chgnet=True,
    use_eform=True,
    use_bandgap=True,
    use_elastic_moduli=True,
    use_smact=True,
    relax_with_chgnet=False,  # Set True for higher accuracy on smaller iteration budgets
)

def qevo_loss_perov5_water_splitting(bitstring: str) -> float:
    """Minimize formation energy while targeting a 1.8 - 2.2 eV band gap."""
    struct = structure_from_bitstring(bvae, bitstring)
    props = evaluator.evaluate_all(struct, bandgap_fidelity=2)  # 2 = HSE fidelity
    if not props["valid_geom"] or np.isnan(props["formation_energy_eV_atom"]):
        return 100.0
    bg_penalty = abs(props["band_gap_eV"] - 2.0)
    return props["formation_energy_eV_atom"] + 2.0 * bg_penalty

def qevo_loss_mp20_permanent_magnet(bitstring: str) -> float:
    """Maximize magnetic density (mu_B/A^3) subject to SMACT validity and stability."""
    struct = structure_from_bitstring(bvae, bitstring)
    props = evaluator.evaluate_all(struct)
    if not props["valid_geom"] or np.isnan(props["mag_density_muB_A3"]):
        return 10.0
    smact_penalty = 0.0 if props["smact_valid"] else 5.0
    return np.clip(props["formation_energy_eV_atom"] - 10.0 * props["mag_density_muB_A3"] + smact_penalty, -10.0, 10.0)

def qevo_loss_carbon24_superhard(bitstring: str) -> float:
    """Maximize Vickers hardness and density while keeping CHGNet energy low."""
    struct = structure_from_bitstring(bvae, bitstring)
    props = evaluator.evaluate_all(struct)
    if not props["valid_geom"] or np.isnan(props["energy_per_atom_eV"]):
        return 100.0
    return props["energy_per_atom_eV"] - 0.1 * props["vickers_hardness_GPa"] - 0.5 * props["density_g_cm3"]




# qevo = QEVOMaterialOptimizer(
#     num_qubits=32,
#     layers=3,
#     candidate_evaluator=qevo_loss_mp20_permanent_magnet,
#     max_bond_dim=64,
#     results_dir="./",
# )

# opt_result, history = qevo.optimize(
#     maxiter=2000,
#     num_samples=500,
#     checkpoint_every=25,
#     run_name="results",
# )

qevo = QEVOMaterialOptimizer(
    num_qubits=32,
    layers=1,               # Start shallower (64 params) so purity collapses faster
    candidate_evaluator=qevo_loss_mp20_permanent_magnet,
    max_bond_dim=64,
    results_dir="./",
)

# best_params, meta = QEVOMaterialOptimizer.load_checkpoint(
#     "./saved_models/best_checkpoint.npz"
# )

opt_result, history = qevo.optimize(
    maxiter=500,
    num_samples=500,
    a=0.3,
    c=0.15,
    blocking=True,
    checkpoint_every=25,
    resamplings = 5,
    run_name="results",
)
