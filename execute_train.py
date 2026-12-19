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

from src.train import CIFDataset, collate_vae_batch, train_binary_vae_pipeline, parse_cif_for_vae, evaluate_binary_vae, decode_to_pymatgen_structure
from src.model import MaterialBinaryVAEEncoder, MaterialDecoder, FullBinaryVAE, InfoMaxBinaryVAELoss


# Parameters
K_BITS = 32
MAX_ATOMS = 24
BATCH_SIZE = 32

train_df = pd.read_csv("./data/MP_20/train.csv")
test_df = pd.read_csv("./data/MP_20/test.csv")

train_dataset = CIFDataset(train_df, cif_col="cif", radius=5.0, max_num_nbr=12, max_atoms=MAX_ATOMS)
test_dataset = CIFDataset(test_df, cif_col="cif", radius=5.0, max_num_nbr=12, max_atoms=MAX_ATOMS)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_vae_batch)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_vae_batch)

encoder = MaterialBinaryVAEEncoder(
    num_elements=100,
    in_dim=64,
    hidden_dim=64,
    latent_bits=K_BITS,
    num_gaussians=32,
    cutoff=5.0
)

decoder = MaterialDecoder(latent_bits=K_BITS, max_atoms=MAX_ATOMS, num_elements=100, hidden_dim=64)
full_vae = FullBinaryVAE(encoder, decoder)

# criterion = BinaryVAELoss(w_lattice=1.0, w_mask=1.0, w_coord=5.0, beta=0.1)
criterion = InfoMaxBinaryVAELoss(w_lattice=10.0, w_mask=1.0, w_coord=1.0, w_type=1.5, beta=0.1)

train_binary_vae_pipeline(
    model=full_vae,
    criterion=criterion,
    dataloader=train_dataloader,
    test_dataloader=test_dataloader,
    num_epochs=160,
    lr=1e-3,
    beta_max=0.000,
    warmup_epochs=5,
    save_every=5,
    checkpoint_dir="./checkpoints"
)