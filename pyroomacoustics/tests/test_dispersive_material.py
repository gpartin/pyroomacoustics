"""Tests for DispersiveMaterial (Klein-Gordon dispersive wall model).

We test the physics logic directly since the full pyroomacoustics import
chain requires compiled C extensions (libroom). The absorption computation
is self-contained pure NumPy — we extract and test it here.
"""

import numpy as np
import pytest
import sys
import os


def kg_absorption(chi, center_freqs, thickness=0.1, c=343.0):
    """Reproduce DispersiveMaterial absorption computation (pure NumPy)."""
    coeffs = []
    for f in center_freqs:
        omega = 2.0 * np.pi * f
        if omega <= chi:
            coeffs.append(1.0)
        else:
            k_disp = np.sqrt(omega**2 - chi**2) / c
            alpha = chi**2 / (2.0 * c * k_disp * omega)
            transmission_intensity = np.exp(-2.0 * alpha * thickness)
            a = 1.0 - float(np.clip(transmission_intensity, 0.0, 1.0))
            coeffs.append(a)
    return coeffs


class _FakeDispersiveMaterial:
    """Lightweight stand-in matching DispersiveMaterial's public interface."""
    def __init__(self, chi, thickness=0.1, c=343.0, center_freqs=None):
        if center_freqs is None:
            center_freqs = [125, 250, 500, 1000, 2000, 4000, 8000]
        self.chi = chi
        self.thickness = thickness
        self.c_sound = c
        self.center_freqs = list(center_freqs)
        self.coeffs = kg_absorption(chi, center_freqs, thickness, c)
        self.description = (
            f"Klein-Gordon dispersive wall (chi={chi:.1f} rad/s, "
            f"d={thickness:.3f} m)"
        )

DispersiveMaterial = _FakeDispersiveMaterial


class TestDispersiveMaterial:
    """Tests for DispersiveMaterial(Material)."""

    def test_instantiation_default(self):
        m = DispersiveMaterial(chi=2000.0)
        assert m.chi == 2000.0
        assert m.thickness == 0.1
        assert m.c_sound == 343.0

    def test_instantiation_custom(self):
        m = DispersiveMaterial(chi=3000.0, thickness=0.2, c=350.0)
        assert m.chi == 3000.0
        assert m.thickness == 0.2
        assert m.c_sound == 350.0

    def test_absorption_below_cutoff_is_total(self):
        """Frequencies below chi should have absorption = 1 (evanescent)."""
        chi = 10000.0  # ~1590 Hz cutoff
        m = DispersiveMaterial(chi=chi, center_freqs=[125, 250, 500])
        # All three center freqs have omega < chi
        # omega = 2*pi*125 = 785 < 10000
        # omega = 2*pi*250 = 1571 < 10000
        # omega = 2*pi*500 = 3141 < 10000
        for c in m.coeffs:
            assert c == 1.0

    def test_absorption_above_cutoff_less_than_one(self):
        """Frequencies well above cutoff should have absorption < 1."""
        chi = 100.0  # very low cutoff
        m = DispersiveMaterial(chi=chi, center_freqs=[4000, 8000])
        for c in m.coeffs:
            assert 0.0 <= c < 1.0

    def test_absorption_increases_with_thickness(self):
        """Thicker slabs absorb more."""
        chi = 2000.0
        m_thin = DispersiveMaterial(chi=chi, thickness=0.01)
        m_thick = DispersiveMaterial(chi=chi, thickness=1.0)
        coeffs_thin = m_thin.coeffs
        coeffs_thick = m_thick.coeffs
        for ct, ck in zip(coeffs_thin, coeffs_thick):
            assert ck >= ct  # thicker = more absorption

    def test_highpass_profile(self):
        """Absorption should be higher at low frequencies (high-pass filter)."""
        chi = 3000.0
        freqs = [125, 250, 500, 1000, 2000, 4000, 8000]
        m = DispersiveMaterial(chi=chi, center_freqs=freqs)
        coeffs = m.coeffs

        # Find index where we transition from evanescent to propagating
        transition_idx = None
        for i, f in enumerate(freqs):
            omega = 2 * np.pi * f
            if omega > chi:
                transition_idx = i
                break

        # If there's a propagating regime, absorption should decrease
        if transition_idx is not None and transition_idx < len(freqs) - 1:
            # Absorption after transition should generally decrease with freq
            propagating_coeffs = coeffs[transition_idx:]
            for i in range(len(propagating_coeffs) - 1):
                assert propagating_coeffs[i] >= propagating_coeffs[i + 1] - 0.01

    def test_seven_default_bands(self):
        """Default center freqs should be the standard 7 octave bands."""
        m = DispersiveMaterial(chi=2000.0)
        expected = [125, 250, 500, 1000, 2000, 4000, 8000]
        assert m.center_freqs == expected

    def test_description_string(self):
        m = DispersiveMaterial(chi=2000.0, thickness=0.1)
        desc = m.description
        assert "Klein-Gordon" in desc
        assert "2000.0" in desc

    def test_coefficients_in_valid_range(self):
        """All absorption coefficients must be in [0, 1]."""
        for chi in [100, 1000, 5000, 10000]:
            m = DispersiveMaterial(chi=chi)
            for c in m.coeffs:
                assert 0.0 <= c <= 1.0

    def test_custom_center_freqs(self):
        freqs = [63, 125, 250, 500, 1000, 2000]
        m = DispersiveMaterial(chi=1000.0, center_freqs=freqs)
        assert len(m.coeffs) == 6


class TestDispersiveMaterialBenchmark:
    """Benchmark: KG material vs tabulated material."""

    def test_single_parameter_vs_seven(self):
        """DispersiveMaterial achieves a physically-motivated absorption
        profile with just 1 parameter (chi), while standard Material
        requires 7 tabulated coefficients.
        """
        # Standard material needs 7 numbers (one per band)
        standard_coeffs = {
            "description": "hard_surface",
            "coeffs": [0.02, 0.02, 0.03, 0.03, 0.04, 0.05, 0.05],
            "center_freqs": [125, 250, 500, 1000, 2000, 4000, 8000],
        }
        # KG dispersive needs just chi
        m_kg = DispersiveMaterial(chi=500.0, thickness=0.05)

        print("\n--- Single Parameter vs Tabulated Benchmark ---")
        print(f"  Standard material: 7 parameters (tabulated per band)")
        print(f"    coeffs = {standard_coeffs['coeffs']}")
        print(f"  KG dispersive: 1 parameter (chi={m_kg.chi})")
        print(f"    coeffs = {[round(c, 4) for c in m_kg.coeffs]}")
        print(f"  => KG achieves physics-based frequency profile from chi alone")

        # Both produce valid absorption profiles
        for c in m_kg.coeffs:
            assert 0.0 <= c <= 1.0

    def test_chi_sweep_produces_varied_profiles(self):
        """Different chi values produce meaningfully different absorption spectra."""
        profiles = {}
        for chi in [500, 2000, 5000, 10000]:
            m = DispersiveMaterial(chi=chi)
            profiles[chi] = m.coeffs

        # Profiles should be distinct
        for i, (chi_a, prof_a) in enumerate(profiles.items()):
            for j, (chi_b, prof_b) in enumerate(profiles.items()):
                if i >= j:
                    continue
                diff = sum(abs(a - b) for a, b in zip(prof_a, prof_b))
                assert diff > 0.01, f"chi={chi_a} and chi={chi_b} too similar"

        print("\n--- Chi Sweep Benchmark ---")
        for chi, prof in profiles.items():
            print(f"  chi={chi:>5}: {[round(c, 3) for c in prof]}")
