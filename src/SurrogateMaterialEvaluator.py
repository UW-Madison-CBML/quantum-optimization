# import warnings
# import numpy as np
# import torch
# from pymatgen.core import Structure
# from matgl.ext.ase import PESCalculator
# from pymatgen.io.ase import AseAtomsAdaptor

# try:
#     import matgl
#     HAS_MATGL = True
# except ImportError:
#     HAS_MATGL = False

# try:
#     from chgnet.model.model import CHGNet
#     from chgnet.model import StructOptimizer
#     HAS_CHGNET = True
# except ImportError:
#     HAS_CHGNET = False

# try:
#     from smact.screening import smact_validity
#     HAS_SMACT = True
# except ImportError:
#     HAS_SMACT = False

# warnings.filterwarnings("ignore")


# class MultiPropertyMaterialEvaluator:
#     """
#     Streamlined GPU/CPU surrogate evaluator for QEVO inverse design across
#     Perov-5, MP-20, and Carbon-24.

#     Uses MatGL v3/v4 checkpoints:
#       - M3GNet-Eform-MP-2019.4.1 (formation energy)
#       - CHGNet-PES-MatPES-PBE-1M-2026.9 (energy, forces, stress, magmom)
#     """

#     def __init__(
#         self,
#         use_eform: bool = True,
#         use_pes: bool = True,
#         use_smact: bool = True,
#         pes_model_name: str = "CHGNet-PES-MatPES-PBE-1M-2026.9",
#         use_standalone_chgnet: bool = False,
#         relax_with_chgnet: bool = False,
#         relax_steps: int = 10,
#         compute_forces_stress: bool = False,
#         device: str = None,
#     ):
#         self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
#         self.use_smact = use_smact and HAS_SMACT
#         self.relax_with_chgnet = relax_with_chgnet
#         self.relax_steps = relax_steps
#         self.compute_forces_stress = compute_forces_stress

#         self.eform_model = None
#         self.pes_model = None
#         self.chgnet = None
#         self.relaxer = None

#         if use_standalone_chgnet and HAS_CHGNET:
#             print(f"[Evaluator] Loading standalone CHGNet on {self.device}...")
#             self.chgnet = CHGNet.load().to(self.device)
#             if self.relax_with_chgnet:
#                 self.relaxer = StructOptimizer(model=self.chgnet, use_device=self.device)
#         elif HAS_MATGL:
#             available = set(matgl.get_available_pretrained_models())
#             if use_eform and "M3GNet-Eform-MP-2019.4.1" in available:
#                 print("[Evaluator] Loading M3GNet-Eform-MP-2019.4.1...")
#                 self.eform_model = matgl.load_model("M3GNet-Eform-MP-2019.4.1")
#             if use_pes and pes_model_name in available:
#                 print(f"[Evaluator] Loading MatGL PES model ({pes_model_name})...")
#                 self.pes_model = matgl.load_model(pes_model_name)
#                 self.adaptor = AseAtomsAdaptor()
#                 self.pes_calc = PESCalculator(potential=self.pes_model) if self.pes_model is not None else None

#         # Ensure eform still loads if standalone CHGNet was selected
#         if use_standalone_chgnet and use_eform and HAS_MATGL and self.eform_model is None:
#             self.eform_model = matgl.load_model("M3GNet-Eform-MP-2019.4.1")

#     def _geometric_sanity_check(self, struct: Structure, min_bond_dist: float = 0.90) -> bool:
#         """Instant (< 1 ms) gate rejecting empty cells, extreme volumes, or steric clashes."""
#         if struct is None or len(struct) == 0:
#             return False
#         if not (5.0 <= struct.volume <= 5000.0):
#             return False
#         if len(struct) > 1:
#             dist_mat = struct.distance_matrix
#             np.fill_diagonal(dist_mat, np.inf)
#             if np.min(dist_mat) < min_bond_dist:
#                 return False
#         return True

#     def evaluate_all(self, struct: Structure) -> dict:
#         """
#         Evaluates all enabled properties for a single Pymatgen Structure.
#         """
#         result = {
#             "valid_geom": False,
#             "smact_valid": None,
#             "density_g_cm3": np.nan,
#             "energy_per_atom_eV": np.nan,
#             "max_force_eV_A": np.nan,
#             "hydrostatic_stress_GPa": np.nan,
#             "mean_abs_magmom_muB": np.nan,
#             "total_magmom_muB": np.nan,
#             "mag_density_muB_A3": np.nan,
#             "formation_energy_eV_atom": np.nan,
#         }

#         if not self._geometric_sanity_check(struct):
#             return result

#         result["valid_geom"] = True
#         result["density_g_cm3"] = float(struct.density)
#         work_struct = struct

#         # 1. SMACT chemical / charge neutrality validity (< 1 ms)
#         if self.use_smact:
#             try:
#                 result["smact_valid"] = bool(smact_validity(work_struct.composition))
#             except Exception:
#                 result["smact_valid"] = False

#         # 2. PES Model: Energy, Magmom (and optional Forces / Stress)
#         if self.chgnet is not None:
#             try:
#                 if self.relax_with_chgnet and self.relaxer is not None:
#                     rel = self.relaxer.relax(work_struct, steps=self.relax_steps, verbose=False)
#                     work_struct = rel["final_structure"]
#                     result["energy_per_atom_eV"] = float(rel["trajectory"].energies[-1] / len(work_struct))
#                     result["density_g_cm3"] = float(work_struct.density)

#                 pred = self.chgnet.predict_structure(work_struct)
#                 if np.isnan(result["energy_per_atom_eV"]):
#                     result["energy_per_atom_eV"] = float(pred["e"])

#                 abs_mags = np.abs(np.asarray(pred["m"], dtype=np.float64))
#                 result["mean_abs_magmom_muB"] = float(np.mean(abs_mags))
#                 result["total_magmom_muB"] = float(np.sum(abs_mags))
#                 result["mag_density_muB_A3"] = float(np.sum(abs_mags) / work_struct.volume)

#                 if self.compute_forces_stress:
#                     forces = np.asarray(pred["f"], dtype=np.float64)
#                     result["max_force_eV_A"] = float(np.max(np.linalg.norm(forces, axis=1)))
#                     stress = np.asarray(pred["s"], dtype=np.float64)
#                     result["hydrostatic_stress_GPa"] = float(-np.trace(stress) / 3.0)
#             except Exception:
#                 pass
#         elif self.pes_calc is not None:
#             try:
#                 atoms = self.adaptor.get_atoms(work_struct)
#                 atoms.calc = self.pes_calc

#                 result["energy_per_atom_eV"] = float(atoms.get_potential_energy() / len(work_struct))

#                 # CHGNet PES populates 'magmoms' in calculator results
#                 magmoms = self.pes_calc.results.get("magmoms", None)
#                 if magmoms is None:
#                     magmoms = atoms.get_magnetic_moments()
#                 abs_mags = np.abs(np.asarray(magmoms, dtype=np.float64))
#                 result["mean_abs_magmom_muB"] = float(np.mean(abs_mags))
#                 result["total_magmom_muB"] = float(np.sum(abs_mags))
#                 result["mag_density_muB_A3"] = float(np.sum(abs_mags) / work_struct.volume)

#                 if self.compute_forces_stress:
#                     forces = np.asarray(atoms.get_forces(), dtype=np.float64)
#                     result["max_force_eV_A"] = float(np.max(np.linalg.norm(forces, axis=1)))
#                     stress = np.asarray(atoms.get_stress(voigt=True), dtype=np.float64)
#                     # Hydrostatic pressure = -1/3 * (s_xx + s_yy + s_zz)
#                     result["hydrostatic_stress_GPa"] = float(-np.sum(stress[:3]) / 3.0)
#             except Exception as e:
#                 print(f"[PESCalculator Error] {type(e).__name__}: {e}")

#         # 3. MatGL Formation Energy (eV/atom)
#         if self.eform_model is not None:
#             try:
#                 eform = self.eform_model.predict_structure(work_struct)
#                 result["formation_energy_eV_atom"] = float(eform)
#             except Exception:
#                 pass

#         return result

import warnings
import numpy as np
import torch
from pymatgen.core import Structure

try:
    import matgl
    HAS_MATGL = True
except ImportError:
    HAS_MATGL = False

try:
    from chgnet.model.model import CHGNet
    from chgnet.model import StructOptimizer
    HAS_CHGNET = True
except ImportError:
    HAS_CHGNET = False

try:
    from smact.screening import smact_validity
    HAS_SMACT = True
except ImportError:
    HAS_SMACT = False

warnings.filterwarnings("ignore")


class MultiPropertyMaterialEvaluator:
    """
    Unified GPU/CPU surrogate evaluator for QEVO inverse design across
    Perov-5, MP-20, and Carbon-24.

    Lazy-loads only the requested MatGL / CHGNet models so startup is fast
    and GPU memory stays low.
    """

    def __init__(
        self,
        use_chgnet: bool = True,
        use_eform: bool = True,
        use_bandgap: bool = True,
        use_elastic_moduli: bool = False,
        use_smact: bool = True,
        relax_with_chgnet: bool = False,
        relax_steps: int = 10,
        device: str = None,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.relax_with_chgnet = relax_with_chgnet
        self.relax_steps = relax_steps
        self.use_smact = use_smact and HAS_SMACT

        self.chgnet = None
        self.relaxer = None
        self.eform_model = None
        self.bandgap_model = None
        self.bulk_model = None
        self.shear_model = None

        if use_chgnet and HAS_CHGNET:
            print(f"[Evaluator] Loading CHGNet on {self.device}...")
            self.chgnet = CHGNet.load().to(self.device)
            if self.relax_with_chgnet:
                self.relaxer = StructOptimizer(model=self.chgnet, use_device=self.device)

        if HAS_MATGL:
            available = matgl.get_available_pretrained_models()
            print("Available MatGL models:", available)

            def safe_load_matgl(name: str):
                if name in available:
                    return matgl.load_model(name)
                matches = [m for m in available if name.split("-")[0] in m]
                print(f"[Warning] '{name}' not found in this matgl version. Close matches: {matches[:5]}")
                return None

            # 1. Formation Energy (only direct property regressor in MatGL v3.x)
            if use_eform:
                print("[Evaluator] Loading MatGL Formation Energy model (M3GNet-Eform-MP-2019.4.1)...")
                self.eform_model = safe_load_matgl("M3GNet-Eform-MP-2019.4.1")

            # 2. Universal PES Model (replaces standalone `chgnet` wheel — gives E, F, stress, magmom)
            # Compact ~1M param default; swap for "CHGNet-PES-MatPES-r2SCAN-1M-2026.9" for higher accuracy
            # or "TensorNet-PES-MatPES-PBE-2025.3" if you don't need magnetic moments.
            if use_chgnet:
                pes_name = "CHGNet-PES-MatPES-PBE-1M-2026.9"
                print(f"[Evaluator] Loading MatGL PES model ({pes_name})...")
                self.pes_model = safe_load_matgl(pes_name)

            # 3. Band Gap & Elastic Moduli (no MEGNet checkpoints in MatGL v3.x)
            if use_bandgap:
                print(
                    "[Warning] Pretrained MEGNet band-gap models were removed in MatGL v3.x. "
                    "Setting self.bandgap_model = None."
                )
                self.bandgap_model = None

            if use_elastic_moduli:
                print(
                    "[Warning] Pretrained MEGNet K/G models were removed in MatGL v3.x. "
                    "Compute K/G via finite-difference strain using `self.pes_model` + `matcalc` instead."
                )
                self.bulk_model = None
                self.shear_model = None

    def _geometric_sanity_check(self, struct: Structure, min_bond_dist: float = 0.90) -> bool:
        """Instant (< 1 ms) gate rejecting empty cells, extreme volumes, or severe steric clashes."""
        if struct is None or len(struct) == 0:
            return False
        if struct.volume < 5.0 or struct.volume > 5000.0:
            return False
        if len(struct) > 1:
            dist_mat = struct.distance_matrix
            np.fill_diagonal(dist_mat, np.inf)
            if np.min(dist_mat) < min_bond_dist:
                return False
        return True

    def evaluate_all(self, struct: Structure, bandgap_fidelity: int = 0) -> dict:
        """
        Evaluates all enabled properties for a single Pymatgen Structure.

        Args:
            struct: Decoded Pymatgen Structure from your Binary VAE.
            bandgap_fidelity: Multi-fidelity level for MEGNet band gap
                              (0 = PBE, 1 = GLLB-SC, 2 = HSE, 3 = Exp).

        Returns:
            Dictionary containing all computed physical and surrogate properties.
        """
        result = {
            "valid_geom": False,
            "smact_valid": None,
            "density_g_cm3": np.nan,
            "energy_per_atom_eV": np.nan,
            "max_force_eV_A": np.nan,
            "hydrostatic_stress_GPa": np.nan,
            "mean_abs_magmom_muB": np.nan,
            "total_magmom_muB": np.nan,
            "mag_density_muB_A3": np.nan,
            "formation_energy_eV_atom": np.nan,
            "band_gap_eV": np.nan,
            "bulk_modulus_GPa": np.nan,
            "shear_modulus_GPa": np.nan,
            "vickers_hardness_GPa": np.nan,
        }

        if not self._geometric_sanity_check(struct):
            return result

        result["valid_geom"] = True
        result["density_g_cm3"] = float(struct.density)

        # 1. SMACT chemical / charge neutrality validity (instant)
        if self.use_smact:
            try:
                result["smact_valid"] = bool(smact_validity(struct.composition))
            except Exception:
                result["smact_valid"] = False

        work_struct = struct

        # 2. CHGNet: Energy, Forces, Stress, Magnetic Moments (optional fast relaxation)
        if self.chgnet is not None:
            try:
                if self.relax_with_chgnet and self.relaxer is not None:
                    rel = self.relaxer.relax(work_struct, steps=self.relax_steps, verbose=False)
                    work_struct = rel["final_structure"]
                    result["energy_per_atom_eV"] = float(rel["trajectory"].energies[-1] / len(work_struct))
                    result["density_g_cm3"] = float(work_struct.density)

                pred = self.chgnet.predict_structure(work_struct)
                if np.isnan(result["energy_per_atom_eV"]):
                    result["energy_per_atom_eV"] = float(pred["e"])

                forces = np.asarray(pred["f"], dtype=np.float64)
                result["max_force_eV_A"] = float(np.max(np.linalg.norm(forces, axis=1)))

                stress = np.asarray(pred["s"], dtype=np.float64)
                # Hydrostatic pressure/stress = -1/3 * Tr(stress tensor)
                result["hydrostatic_stress_GPa"] = float(-np.trace(stress) / 3.0)

                magmoms = np.asarray(pred["m"], dtype=np.float64)
                abs_mags = np.abs(magmoms)
                result["mean_abs_magmom_muB"] = float(np.mean(abs_mags))
                result["total_magmom_muB"] = float(np.sum(abs_mags))
                result["mag_density_muB_A3"] = float(np.sum(abs_mags) / work_struct.volume)
            except Exception:
                pass

        # 3. MatGL: Formation Energy (eV/atom)
        if self.eform_model is not None:
            try:
                eform = self.eform_model.predict_structure(work_struct)
                result["formation_energy_eV_atom"] = float(eform)
            except Exception:
                pass

        # 4. MatGL: Multi-Fidelity Electronic Band Gap (eV)
        if self.bandgap_model is not None:
            try:
                state_attr = torch.tensor([bandgap_fidelity], dtype=torch.long)
                bg = self.bandgap_model.predict_structure(work_struct, state_attr=state_attr)
                result["band_gap_eV"] = float(max(0.0, float(bg)))
            except Exception:
                pass

        # 5. MatGL: Bulk Modulus (K), Shear Modulus (G), & Chen's Vickers Hardness (H_V)
        if self.bulk_model is not None and self.shear_model is not None:
            try:
                # Note: MEGNet-MP-2018.6.1 K/G models output log10(Modulus in GPa)
                log_k = float(self.bulk_model.predict_structure(work_struct))
                log_g = float(self.shear_model.predict_structure(work_struct))
                K = 10.0 ** log_k
                G = 10.0 ** log_g
                result["bulk_modulus_GPa"] = K
                result["shear_modulus_GPa"] = G

                # Chen's empirical Vickers hardness formula
                if K > 0 and G > 0:
                    k_ratio = G / K
                    hv = 2.0 * ((k_ratio ** 2) * G) ** 0.585 - 3.0
                    result["vickers_hardness_GPa"] = float(max(0.0, hv))
            except Exception:
                pass

        return result


