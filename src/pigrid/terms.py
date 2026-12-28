"""Named containers shared by network outputs, targets and loss weights."""

from __future__ import annotations

from typing import NamedTuple, TypeVar

T = TypeVar("T")


class OpfTerms(NamedTuple):
    """One entry per quantity the PINN predicts and is trained against.

    The same container holds network outputs, supervised targets and loss
    weights, so terms can be paired by name instead of by position.

    Attributes:
        voltage: Real parts followed by imaginary parts of the bus voltages.
        generation: Active followed by reactive generator output.
        balance: Normalised multipliers of the power-balance equations.
        gen_up: Normalised multipliers of the generation upper limits.
        gen_dn: Normalised multipliers of the generation lower limits.
        volt_up: Normalised multipliers of the voltage upper limits.
        volt_dn: Normalised multipliers of the voltage lower limits.
        line_up: Normalised multipliers of the line-flow limits.
        residual: KKT residual, whose target is zero.
    """

    voltage: T
    generation: T
    balance: T
    gen_up: T
    gen_dn: T
    volt_up: T
    volt_dn: T
    line_up: T
    residual: T


DUAL_FIELDS = OpfTerms._fields[2:8]
"""Names of the six multiplier blocks of :class:`OpfTerms`, in storage order."""


class DualScale(NamedTuple):
    """Per-multiplier maxima that normalise the dual targets to about [-1, 1].

    Each field holds a ``(1, width)`` array, aligned with the same-named field of
    :class:`OpfTerms`.

    Attributes:
        balance: Scale of the power-balance multipliers.
        gen_up: Scale of the generation upper-limit multipliers.
        gen_dn: Scale of the generation lower-limit multipliers.
        volt_up: Scale of the voltage upper-limit multipliers.
        volt_dn: Scale of the voltage lower-limit multipliers.
        line_up: Scale of the line-flow-limit multipliers.
    """

    balance: T
    gen_up: T
    gen_dn: T
    volt_up: T
    volt_dn: T
    line_up: T
