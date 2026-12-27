

import pandas as pd
from pymatgen.core import Structure
from pymatgen.io.cif import CifWriter
import py3Dmol
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pymatgen.core import Lattice, Structure
from torch.utils.data import Dataset, DataLoader
from pymatgen.analysis.structure_matcher import StructureMatcher
import math
from IPython.display import display, HTML
from tqdm.auto import tqdm

from scipy.optimize import minimize
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector
from skquant.opt import minimize as skq_minimize
from qiskit_aer import AerSimulator

import csv
import json
import os
import time
from qiskit_algorithms.optimizers import SPSA
from typing import Callable, Optional, List, Dict, Tuple

class QEVOMaterialOptimizer:
    def __init__(
        self,
        num_qubits: int,
        layers: int,
        candidate_evaluator: Callable[[str], float],
        max_bond_dim: int = 64,
        truncation_threshold: float = 1e-8,
        results_dir: str = "./qevo_results",
        seed: Optional[int] = 42,
    ):
        self.num_qubits = num_qubits
        self.layers = layers
        self.candidate_evaluator = candidate_evaluator
        self.max_bond_dim = max_bond_dim
        self.truncation_threshold = truncation_threshold
        self.results_dir = results_dir
        self.seed = seed
        self.cvar_alpha = 0.2

        self._score_cache: Dict[str, float] = {}
        self.history: List[Dict] = []

        # Track stats from the most recent ensemble_loss() call so the SPSA callback
        # can log n_unique and purity without running an extra MPS simulation.
        self._last_stats = {
            "loss": np.nan,
            "num_samples": 0,
            "num_unique": 0,
            "purity": np.nan,
        }

        os.makedirs(self.results_dir, exist_ok=True)

        # Initialize the Matrix Product State (MPS) simulator
        self.backend = AerSimulator(
            method="matrix_product_state",
            matrix_product_state_max_bond_dimension=max_bond_dim,
            matrix_product_state_truncation_threshold=truncation_threshold,
        )

        # Build and pre-transpile the parameterized circuit once
        raw_circuit, self.theta = self._build_qevo_ansatz()
        self.circuit = transpile(raw_circuit, self.backend)

    def _build_qevo_ansatz(self) -> Tuple[QuantumCircuit, ParameterVector]:
        num_params = self.num_qubits * (self.layers + 1)
        theta = ParameterVector("θ", num_params)
        qc = QuantumCircuit(self.num_qubits)

        qc.h(range(self.num_qubits))

        param_idx = 0
        for _ in range(self.layers):
            for q in range(self.num_qubits):
                qc.ry(theta[param_idx], q)
                param_idx += 1

            for q in range(self.num_qubits - 1):
                qc.cx(q, q + 1)

        # Final rotation layer
        for q in range(self.num_qubits):
            qc.ry(theta[param_idx], q)
            param_idx += 1

        qc.measure_all()
        return qc, theta

    def _eval_cached(self, bitstring: str) -> float:
        """Evaluates a bitstring once and caches its classical objective score."""
        if bitstring not in self._score_cache:
            self._score_cache[bitstring] = float(self.candidate_evaluator(bitstring))
        return self._score_cache[bitstring]

    def ensemble_loss(
        self,
        params: np.ndarray,
        num_samples: int = 1000,
        return_metrics: bool = False,
    ):
        """
        Samples `num_samples` bitstrings from the Aer MPS simulator and computes
        the mean classical score, unique candidate count, and purity (1 - n_unique / n_ensemble).
        """
        flat_params = np.asarray(params, dtype=np.float64).ravel()
        bound_qc = self.circuit.assign_parameters(flat_params)

        job = self.backend.run(bound_qc, shots=num_samples)
        counts = job.result().get_counts()

        # 1. Collect (score, count) pairs for all sampled bitstrings
        scored_counts = [
            (float(self._eval_cached(bitstring)), int(count))
            for bitstring, count in counts.items()
        ]

        # 2. Sort from lowest (best) to highest (worst) score
        scored_counts.sort(key=lambda pair: pair[0])

        # 3. Compute CVaR over the lowest cvar_alpha fraction of shots
        cvar_alpha = getattr(self, "cvar_alpha", 0.2)  # e.g., 0.2 = best 20% of shots
        cvar_alpha = float(np.clip(cvar_alpha, 1.0 / max(num_samples, 1), 1.0))

        target_shots = max(1, int(np.ceil(cvar_alpha * num_samples)))
        remaining_shots = target_shots
        cvar_weighted_sum = 0.0

        for score, count in scored_counts:
            if remaining_shots <= 0:
                break
            used = min(count, remaining_shots)
            cvar_weighted_sum += score * used
            remaining_shots -= used

        cvar_loss = float(cvar_weighted_sum / target_shots)

        # Optional: keep standard mean_loss in _last_stats for logging/comparison
        mean_loss = float(sum(score * count for score, count in scored_counts) / max(num_samples, 1))

        num_unique = len(counts)
        purity = float(1.0 - (num_unique / num_samples))

        self._last_stats = {
            "loss": cvar_loss,
            "mean_loss": mean_loss,
            "cvar_alpha": cvar_alpha,
            "num_samples": num_samples,
            "num_unique": num_unique,
            "purity": purity,
        }

        if return_metrics:
            return cvar_loss, num_unique, purity
        return cvar_loss

    def get_top_candidates(
        self,
        optimal_params: np.ndarray,
        top_k: int = 3,
        num_samples: int = 10000,
    ) -> List[Tuple[str, float]]:
        """
        Samples the optimized MPS circuit to extract the highest-probability
        molecular candidates without building a 2^N statevector.
        """
        flat_params = np.asarray(optimal_params, dtype=np.float64).ravel()
        bound_qc = self.circuit.assign_parameters(flat_params)

        job = self.backend.run(bound_qc, shots=num_samples)
        counts = job.result().get_counts()

        sorted_candidates = sorted(
            ((bitstring, count / num_samples) for bitstring, count in counts.items()),
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_candidates[:top_k]

    def save_checkpoint(
        self,
        filepath: str,
        params: np.ndarray,
        iteration: int,
        loss: float,
        extra_meta: Optional[Dict] = None,
    ) -> None:
        """Saves parameters and optimizer metadata to a compressed .npz file."""
        meta = {
            "iteration": int(iteration),
            "loss": float(loss),
            "num_qubits": self.num_qubits,
            "layers": self.layers,
            "max_bond_dim": self.max_bond_dim,
            "cache_size": len(self._score_cache),
        }
        if extra_meta:
            meta.update(extra_meta)

        np.savez(
            filepath,
            params=np.asarray(params, dtype=np.float64),
            meta_json=np.array(json.dumps(meta)),
        )

    @staticmethod
    def load_checkpoint(filepath: str) -> Tuple[np.ndarray, Dict]:
        """Loads saved parameter vector and metadata from an .npz checkpoint."""
        data = np.load(filepath, allow_pickle=False)
        params = data["params"]
        meta = json.loads(str(data["meta_json"]))
        return params, meta

    def optimize(
        self,
        maxiter: int = 500,
        num_samples: int = 1000,
        a: Optional[float] = 0.15,
        c: Optional[float] = 0.1,
        alpha: float = 0.602,
        gamma: float = 0.101,
        initial_params: Optional[np.ndarray] = None,
        checkpoint_every: int = 25,
        blocking: bool = True,
        second_order: bool = False,
        resamplings: int = 10,
        run_name: Optional[str] = None,
    ):
        """
        Optimizes variational parameters using qiskit_algorithms.optimizers.SPSA.
        Logs ensemble loss, unique candidates, and purity at every iteration to CSV,
        and saves parameter checkpoints to `results_dir`.
        """
        rng = np.random.default_rng(self.seed)
        num_params = len(self.theta)

        if initial_params is not None:
            x0 = np.asarray(initial_params, dtype=np.float64).ravel()
        else:
            x0 = rng.uniform(0.0, 0.1, size=num_params)

        run_dir = (
            os.path.join(self.results_dir, run_name)
            if run_name
            else self.results_dir
        )
        ckpt_dir = os.path.join(run_dir, "checkpoints")
        os.makedirs(ckpt_dir, exist_ok=True)

        # Save run configuration
        config = {
            "num_qubits": self.num_qubits,
            "layers": self.layers,
            "max_bond_dim": self.max_bond_dim,
            "maxiter": maxiter,
            "num_samples": num_samples,
            "a": a,
            "c": c,
            "alpha": alpha,
            "gamma": gamma,
            "blocking": blocking,
            "second_order": second_order,
            "seed": self.seed,
        }
        with open(os.path.join(run_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        # Build power-series generators matching SPSA standard schedules
        A = 0.1 * maxiter
        if a is not None and c is not None:
            ks = np.arange(maxiter + 10, dtype=np.float64)
            learning_rate = a / ((ks + 1.0 + A) ** alpha)
            perturbation = c / ((ks + 1.0) ** gamma)
        else:
            learning_rate = None
            perturbation = None

        # Initialize CSV logging
        metrics_csv = os.path.join(run_dir, "metrics.csv")
        fieldnames = [
            "iteration",
            "nfev",
            "ensemble_loss",
            "num_unique",
            "purity",
            "step_size",
            "accepted",
            "elapsed_sec",
        ]
        with open(metrics_csv, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

        self.history = []
        best_loss = float("inf")
        best_params = x0.copy()
        iter_state = {"k": 0}
        start_time = time.time()
        pbar = tqdm(total=maxiter, desc="Optimizing (Qiskit SPSA)")

        def loss_fn(params: np.ndarray) -> float:
            return self.ensemble_loss(params, num_samples=num_samples)

        def spsa_callback(nfev, params, value, stepsize, accepted):
            nonlocal best_loss, best_params
            iter_state["k"] += 1
            k = iter_state["k"]
            elapsed = time.time() - start_time

            num_unique = self._last_stats["num_unique"]
            purity = self._last_stats["purity"]

            row = {
                "iteration": k,
                "nfev": int(nfev),
                "ensemble_loss": float(value),
                "num_unique": int(num_unique),
                "purity": float(purity),
                "step_size": float(stepsize),
                "accepted": bool(accepted),
                "elapsed_sec": round(elapsed, 3),
            }
            self.history.append(row)

            # Append immediately to CSV so progress survives crashes
            with open(metrics_csv, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(row)

            is_best = value < best_loss
            if is_best:
                best_loss = float(value)
                best_params = np.array(params, copy=True)
                self.save_checkpoint(
                    os.path.join(ckpt_dir, "best_checkpoint.npz"),
                    best_params,
                    k,
                    best_loss,
                    extra_meta={"num_unique": num_unique, "purity": purity},
                )

            if checkpoint_every > 0 and (k % checkpoint_every == 0 or k == maxiter):
                self.save_checkpoint(
                    os.path.join(ckpt_dir, f"checkpoint_iter_{k:04d}.npz"),
                    params,
                    k,
                    value,
                    extra_meta={"num_unique": num_unique, "purity": purity},
                )
                self.save_checkpoint(
                    os.path.join(ckpt_dir, "latest_checkpoint.npz"),
                    params,
                    k,
                    value,
                    extra_meta={"num_unique": num_unique, "purity": purity},
                )

            pbar.update(1)
            pbar.set_postfix(
                loss=f"{value:.4f}",
                best=f"{best_loss:.4f}",
                uniq=num_unique,
                purity=f"{purity:.3f}",
            )

        spsa = SPSA(
            maxiter=maxiter,
            blocking=blocking,
            second_order=second_order,
            resamplings=resamplings,
            learning_rate=learning_rate,
            perturbation=perturbation,
            callback=spsa_callback,
        )

        result = spsa.minimize(fun=loss_fn, x0=x0)
        pbar.close()

        # Save final summary
        final_summary = {
            "final_loss": float(result.fun),
            "best_loss": float(best_loss),
            "nfev": int(result.nfev) if result.nfev is not None else None,
            "total_iterations": iter_state["k"],
            "unique_evaluated_bitstrings": len(self._score_cache),
            "final_purity": self.history[-1]["purity"] if self.history else None,
            "final_num_unique": self.history[-1]["num_unique"] if self.history else None,
        }
        with open(os.path.join(run_dir, "final_results.json"), "w") as f:
            json.dump(final_summary, f, indent=2)

        return result, self.history
    

