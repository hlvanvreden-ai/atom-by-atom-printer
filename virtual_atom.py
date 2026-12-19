import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# Physical Constants
H_EV_S = 4.135667696e-15       # Planck's constant (eV*s)
HBAR_EV_S = 6.582119569e-16    # Reduced Planck's constant (eV*s)
HC_EV_NM = 1239.84198          # h*c (eV*nm)
MU_B_EV_T = 5.788381806e-5     # Bohr magneton (eV/T)
KB_EV_K = 8.617333262e-5       # Boltzmann constant (eV/K)
AMU_TO_KG = 1.6605390666e-27   # Atomic mass unit (kg)
EV_TO_J = 1.602176634e-19      # Joules per eV


@dataclass
class ElementSpec:
    symbol: str
    atomic_number: int
    mass_amu: float
    covalent_radius_a: float       # Angstroms
    max_bonds: int
    transition_energy_ev: float    # Primary valence excitation (eV)
    radiative_lifetime_ns: float   # Natural excited-state lifetime (ns)
    ionization_energy_ev: float    # First ionization potential (eV)
    lande_g_factor: float          # Effective Zeeman factor (g_J * m_J)
    morse_de_ev: float             # Covalent bond dissociation energy (eV)
    morse_re_a: float              # Equilibrium bond length (Angstroms)
    morse_a: float                 # Potential well width parameter (1/Angstrom)


# Baseline element library for initial assembly experiments
ELEMENTS: Dict[str, ElementSpec] = {
    "Si": ElementSpec(
        symbol="Si",
        atomic_number=14,
        mass_amu=27.9769,
        covalent_radius_a=1.11,
        max_bonds=4,
        transition_energy_ev=4.931,   # ~251.4 nm UV transition
        radiative_lifetime_ns=5.9,
        ionization_energy_ev=8.1517,
        lande_g_factor=1.5,
        morse_de_ev=2.34,
        morse_re_a=2.35,
        morse_a=1.55,
    ),
    "H": ElementSpec(
        symbol="H",
        atomic_number=1,
        mass_amu=1.0078,
        covalent_radius_a=0.31,
        max_bonds=1,
        transition_energy_ev=10.199,  # Lyman-alpha (~121.6 nm)
        radiative_lifetime_ns=1.6,
        ionization_energy_ev=13.5984,
        lande_g_factor=2.0,
        morse_de_ev=4.52,
        morse_re_a=0.74,
        morse_a=1.94,
    ),
    "C": ElementSpec(
        symbol="C",
        atomic_number=6,
        mass_amu=12.0000,
        covalent_radius_a=0.76,
        max_bonds=4,
        transition_energy_ev=7.484,   # ~165.7 nm VUV transition
        radiative_lifetime_ns=3.1,
        ionization_energy_ev=11.2603,
        lande_g_factor=1.5,
        morse_de_ev=3.60,
        morse_re_a=1.54,
        morse_a=1.80,
    ),
}


@dataclass
class VirtualAtom:
    atom_id: str
    element: ElementSpec
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)  # (x, y, z) in Angstroms
    excited: bool = False
    ionized: bool = False
    charge: int = 0
    bonds: List[str] = field(default_factory=list)

    @property
    def open_dangling_bonds(self) -> int:
        return max(0, self.element.max_bonds - len(self.bonds))

    @property
    def natural_linewidth_ev(self) -> float:
        """Heisenberg energy linewidth Gamma = hbar / tau (in eV)."""
        return HBAR_EV_S / (self.element.radiative_lifetime_ns * 1e-9)

    def local_resonant_energy_ev(self, local_b_field_t: float = 0.0) -> float:
        """
        Calculates the exact resonant transition energy at the atom's current
        location, accounting for a local magnetic field (Zeeman shift).
        """
        zeeman_shift = MU_B_EV_T * self.element.lande_g_factor * local_b_field_t
        return self.element.transition_energy_ev + zeeman_shift

    def local_resonant_wavelength_nm(self, local_b_field_t: float = 0.0) -> float:
        return HC_EV_NM / self.local_resonant_energy_ev(local_b_field_t)

    def expose_to_radiation(
        self,
        photon_energy_ev: float,
        local_b_field_t: float = 0.0,
        laser_linewidth_ev: float = 1e-6,
    ) -> Dict[str, object]:
        """
        Simulates irradiating this atom with a tuned electromagnetic source.
        Returns the physical response (ionized, excited, or transparent).
        """
        if self.ionized:
            return {"event": "already_ionized", "absorption_prob": 0.0}

        # Check for photoionization
        if photon_energy_ev >= self.element.ionization_energy_ev:
            self.ionized = True
            self.excited = False
            self.charge += 1
            return {
                "event": "photoionized",
                "charge": self.charge,
                "excess_electron_ke_ev": round(
                    photon_energy_ev - self.element.ionization_energy_ev, 4
                ),
            }

        # Lorentzian resonance response combining natural + laser linewidth
        target_e = self.local_resonant_energy_ev(local_b_field_t)
        detuning = photon_energy_ev - target_e
        half_width = 0.5 * (self.natural_linewidth_ev + laser_linewidth_ev)
        absorption_prob = (half_width ** 2) / (detuning ** 2 + half_width ** 2)

        if absorption_prob > 0.5:
            self.excited = True
            return {
                "event": "resonant_excitation",
                "detuning_ev": detuning,
                "absorption_prob": round(absorption_prob, 6),
                "target_energy_ev": target_e,
            }

        return {
            "event": "off_resonance",
            "detuning_ev": detuning,
            "absorption_prob": round(absorption_prob, 6),
            "target_energy_ev": target_e,
        }

    def step_time(self, dt_ns: float) -> Dict[str, object]:
        """Advances the atom's internal clock to model spontaneous emission."""
        if not self.excited:
            return {"event": "ground_state"}

        decay_prob = 1.0 - math.exp(-dt_ns / self.element.radiative_lifetime_ns)
        if random.random() < decay_prob:
            self.excited = False
            return {
                "event": "spontaneous_emission",
                "emitted_energy_ev": self.element.transition_energy_ev,
            }
        return {"event": "remains_excited", "decay_prob_step": round(decay_prob, 4)}

    def rms_thermal_speed_m_s(self, temperature_k: float) -> float:
        """Calculates root-mean-square thermal velocity at chamber temperature T."""
        mass_kg = self.element.mass_amu * AMU_TO_KG
        return math.sqrt(3.0 * (KB_EV_K * EV_TO_J) * temperature_k / mass_kg)

    def distance_to(self, other: "VirtualAtom") -> float:
        dx = self.position[0] - other.position[0]
        dy = self.position[1] - other.position[1]
        dz = self.position[2] - other.position[2]
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def interaction_energy_ev(self, other: "VirtualAtom") -> float:
        """
        Estimates pair potential energy (eV):
        - If both atoms have open dangling bonds, uses an averaged Morse potential.
        - Excited atoms get a modest reactivity boost (lowered barrier approximation).
        - Like-charged ions experience Coulomb repulsion.
        """
        r = max(self.distance_to(other), 0.1)  # Avoid division by zero

        # Electrostatic Coulomb repulsion/attraction if ionized (14.3996 eV*A = e^2 / 4*pi*eps0)
        coulomb_ev = 14.3996 * (self.charge * other.charge) / r

        if self.open_dangling_bonds > 0 and other.open_dangling_bonds > 0:
            de = math.sqrt(self.element.morse_de_ev * other.element.morse_de_ev)
            re = 0.5 * (self.element.morse_re_a + other.element.morse_re_a)
            a = 0.5 * (self.element.morse_a + other.element.morse_a)
            morse_ev = de * ((1.0 - math.exp(-a * (r - re))) ** 2) - de
            return morse_ev + coulomb_ev

        # Passivated/closed-shell fallback: weak van der Waals (Lennard-Jones 12-6)
        sigma = self.element.covalent_radius_a + other.element.covalent_radius_a + 0.8
        epsilon = 0.02  # eV (weak physisorption)
        sr6 = (sigma / r) ** 6
        return 4.0 * epsilon * (sr6 ** 2 - sr6) + coulomb_ev

    def to_xyz_line(self) -> str:
        x, y, z = self.position
        return f"{self.element.symbol:<2} {x:10.5f} {y:10.5f} {z:10.5f}"


# --- Quick Bench Test of Step 1 ---
if __name__ == "__main__":
    # Create two identical Silicon-28 atoms sitting 10 Angstroms apart
    si_a = VirtualAtom("Si_1", ELEMENTS["Si"], position=(0.0, 0.0, 0.0))
    si_b = VirtualAtom("Si_2", ELEMENTS["Si"], position=(10.0, 0.0, 0.0))

    # Apply a magnetic field gradient: 1.0 T at Si_1, 1.5 T at Si_2
    b_at_a, b_at_b = 1.0, 1.5
    tuned_laser_ev = si_a.local_resonant_energy_ev(b_at_a)

    print(f"Si_1 Natural Linewidth : {si_a.natural_linewidth_ev:.3e} eV")
    print(f"Si_1 Shifted Resonance : {tuned_laser_ev:.7f} eV")
    print(f"Si_2 Shifted Resonance : {si_b.local_resonant_energy_ev(b_at_b):.7f} eV")
    print(f"Si_1 Thermal Speed @ 4K: {si_a.rms_thermal_speed_m_s(4.0):.1f} m/s")
    print(f"Si_1 Thermal Speed @300K:{si_a.rms_thermal_speed_m_s(300.0):.1f} m/s\n")

    # Fire the laser tuned specifically to Si_1's coordinate across both atoms
    print("Irradiating both atoms at Si_1's exact local frequency:")
    print("  Si_1 response ->", si_a.expose_to_radiation(tuned_laser_ev, b_at_a))
    print("  Si_2 response ->", si_b.expose_to_radiation(tuned_laser_ev, b_at_b))
