"""Deterministic synthetic aerodynamic behavior used by mock solver adapters."""

from __future__ import annotations

from math import cos, pi, radians, sin, sqrt, tanh
from typing import Sequence

from cfd_agent.domain import AerodynamicCoefficients, AirfoilGeometryParameters, FlightCondition


def _bounded(value: float, lower: float, upper: float) -> float:
    """Clamp a value into the provided range."""
    return max(lower, min(upper, value))


def _geometry_parameters(geometry: AirfoilGeometryParameters) -> tuple[float, float]:
    """Return reasonable defaults for thickness and camber ratios."""
    thickness = geometry.max_thickness_ratio if geometry.max_thickness_ratio is not None else 0.12
    camber = geometry.max_camber_ratio if geometry.max_camber_ratio is not None else 0.02
    return thickness, camber


def _integrated_flow_characteristics(
    geometry: AirfoilGeometryParameters,
    condition: FlightCondition,
    *,
    panel_count: int,
    refinement_passes: int,
) -> tuple[float, float, float]:
    """Compute deterministic pseudo-flow integrals for synthetic aerodynamics."""
    thickness, camber = _geometry_parameters(geometry)
    alpha_rad = radians(condition.aoa_deg)

    circulation = 0.0
    drag_integral = 0.0
    moment_integral = 0.0

    for refinement_index in range(refinement_passes):
        refinement_weight = 1.0 + 0.04 * refinement_index
        for panel_index in range(panel_count):
            x = (panel_index + 0.5) / panel_count
            camber_line = camber * sin(pi * x)
            thickness_shape = thickness * sqrt(max(sin(0.5 * pi * x), 0.0))
            local_alpha = alpha_rad + 1.6 * camber_line - 0.09 * thickness_shape
            load_shape = 1.15 - 0.75 * x + 0.08 * cos(pi * x)

            circulation += refinement_weight * local_alpha * load_shape
            drag_integral += refinement_weight * (
                local_alpha**2 * (0.075 + 0.11 * thickness_shape) + 0.0035 * thickness_shape
            )
            moment_integral += refinement_weight * local_alpha * (x - 0.25) * load_shape

    denominator = panel_count * refinement_passes
    return (
        circulation / denominator,
        drag_integral / denominator,
        moment_integral / denominator,
    )


def hf_coefficients(
    geometry: AirfoilGeometryParameters,
    condition: FlightCondition,
) -> AerodynamicCoefficients:
    """Generate a higher-fidelity synthetic aerodynamic estimate."""
    thickness, camber = _geometry_parameters(geometry)
    circulation, drag_integral, moment_integral = _integrated_flow_characteristics(
        geometry,
        condition,
        panel_count=160,
        refinement_passes=4,
    )

    mach_factor = 1.0 - 0.06 * min(condition.mach, 0.85)
    cl_linear = 8.6 * circulation * mach_factor
    cl_max = 1.22 + 4.5 * camber - 0.7 * max(thickness - 0.12, 0.0)
    stall_angle_deg = _bounded(14.0 + 40.0 * camber - 18.0 * thickness - 5.0 * condition.mach, 8.5, 18.0)
    cl_value = cl_max * tanh(cl_linear / max(cl_max, 0.1))

    abs_aoa_deg = abs(condition.aoa_deg)
    if abs_aoa_deg > stall_angle_deg:
        stall_excess = abs_aoa_deg - stall_angle_deg
        cl_value *= 1.0 / (1.0 + 0.06 * stall_excess**1.35)
        cl_value -= (0.018 * stall_excess) if cl_value >= 0.0 else (-0.018 * stall_excess)

    reynolds_scale = max((condition.reynolds / 1_000_000.0) ** 0.35, 0.4)
    cd0 = 0.0055 + 0.018 * thickness**2 + 0.012 * condition.mach**2 + 0.0022 / reynolds_scale
    cd_value = cd0 + 0.0085 * cl_value**2 + 0.52 * drag_integral
    if abs_aoa_deg > stall_angle_deg:
        stall_excess = abs_aoa_deg - stall_angle_deg
        cd_value += 0.0025 * stall_excess**2

    cm0 = -0.02 - 0.45 * camber
    cm_value = cm0 - 0.07 * cl_value + 0.32 * moment_integral

    return AerodynamicCoefficients(cl=cl_value, cd=max(cd_value, 0.0), cm=cm_value)


def lf_coefficients(
    geometry: AirfoilGeometryParameters,
    condition: FlightCondition,
) -> AerodynamicCoefficients:
    """Generate a lower-fidelity synthetic aerodynamic estimate with systematic bias."""
    thickness, camber = _geometry_parameters(geometry)
    coarse_truth = hf_coefficients(geometry, condition)
    alpha_rad = radians(condition.aoa_deg)
    stall_angle_deg = _bounded(13.0 + 35.0 * camber - 20.0 * thickness - 6.0 * condition.mach, 8.0, 17.0)
    stall_ratio = min(abs(condition.aoa_deg) / stall_angle_deg, 1.6)

    cl_value = coarse_truth.cl * (0.975 - 0.035 * stall_ratio) - 0.012 * sin(alpha_rad)
    cd_value = coarse_truth.cd * (1.08 + 0.05 * stall_ratio) + 0.0009 + 0.0012 * thickness
    cm_value = coarse_truth.cm + 0.008 * sin(2.0 * alpha_rad) + 0.015 * camber

    return AerodynamicCoefficients(cl=cl_value, cd=max(cd_value, 0.0), cm=cm_value)


def make_csv_rows(aoa_deg: Sequence[float], coefficients: Sequence[AerodynamicCoefficients]) -> str:
    """Render aerodynamic rows into a CSV string reusable by parser tests and wrappers."""
    lines = ["aoa_deg,cl,cd,cm"]
    for aoa_value, coeff in zip(aoa_deg, coefficients, strict=True):
        lines.append(
            ",".join(
                [
                    f"{aoa_value:.8f}",
                    f"{coeff.cl:.8f}",
                    f"{coeff.cd:.8f}",
                    f"{coeff.cm:.8f}",
                ]
            )
        )
    return "\n".join(lines)
