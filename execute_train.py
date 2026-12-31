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
from src.model import MaterialBinaryVAEEncoder, MaterialDecoder, FullBinaryVAE, InfoMaxBinaryVAELoss, ELEMENT_VOCABS

import argparse

parser = argparse.ArgumentParser(description="")

# Optional argument with type conversion and a default
parser.add_argument("-b", "--bits", type=int, default=32, help="number of bits")

parser.add_argument("-d", "--datasets", nargs="+", required=True, help="datasets to train on")

args = parser.parse_args()


# Parameters
K_BITS = 32
MAX_ATOMS = 24
BATCH_SIZE = 32

# carbon_train = pd.read_csv("./data/carbon_24/train.csv").assign(source="carbon_24")
# carbon_test = pd.read_csv("./data/carbon_24/test.csv").assign(source="carbon_24")

# mp_train = pd.read_csv("./data/MP_20/train.csv").assign(source="mp_20")
# mp_test = pd.read_csv("./data/MP_20/test.csv").assign(source="mp_20")

# perov_train = pd.read_csv("./data/perov_5/train.csv").assign(source="perov_5")
# perov_test = pd.read_csv("g/data/perov_5/test.csv").assign(source="perov_5")

# train_df = pd.concat([carbon_train, mp_train, perov_train], ignore_index=True)
# test_df = pd.concat([carbon_test, mp_test, perov_test], ignore_index=True)

datasets_train = []
datasets_test = []

for dataset in args.datasets:
    datasets_train.append(pd.read_csv(dataset+"/train.csv"))
    datasets_test.append(pd.read_csv(dataset+"/test.csv"))


train_df = pd.concat(datasets_train, ignore_index=True)
test_df = pd.concat(datasets_test, ignore_index=True)

train_df = train_df.sample(frac=1.0, random_state=42).reset_index(drop=True)

train_dataset = CIFDataset(train_df, cif_col="cif", radius=5.0, max_num_nbr=12, max_atoms=MAX_ATOMS)
test_dataset = CIFDataset(test_df, cif_col="cif", radius=5.0, max_num_nbr=12, max_atoms=MAX_ATOMS)

train_dataloader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_vae_batch)
test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_vae_batch)

vocab = ELEMENT_VOCABS["carbon_24"]  # or "carbon_24", "mp_20", or custom list[int]
num_elements = len(vocab) + 1      # +1 for padding index 0

encoder = MaterialBinaryVAEEncoder(
    num_elements=num_elements,
    hidden_dim=128,
    latent_bits=K_BITS,
    num_gaussians=32,
    cutoff=6.0
)
decoder = MaterialDecoder(
    latent_bits=K_BITS,
    max_atoms=MAX_ATOMS,
    num_elements=num_elements,
    hidden_dim=256
)
full_vae = FullBinaryVAE(encoder, decoder, allowed_elements=vocab)

# criterion = BinaryVAELoss(w_lattice=1.0, w_mask=1.0, w_coord=5.0, beta=0.1)
criterion = InfoMaxBinaryVAELoss(w_lattice=10.0, w_mask=1.0, w_coord=5.0, w_type=1.5, beta=0.1)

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
