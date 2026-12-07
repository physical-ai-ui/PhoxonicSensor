import torch

def optical_bloch(
    frequencies,
    d1,
    d2,
    n1,
    n2
):
    """
    Photonic Bloch wave vector using Eq. (13).

    Returns:
        normalized_wavevector: k * Lambda / (2*pi)
        dispersion_argument: argument of arccos
    """

    c = 299792458.0

    period = d1 + d2

    k1 = 2.0 * torch.pi * frequencies * n1 / c
    k2 = 2.0 * torch.pi * frequencies * n2 / c

    phase1 = k1 * d1
    phase2 = k2 * d2

    argument = (
        torch.cos(phase1) * torch.cos(phase2)
        - 0.5 * (
            n1 / n2 + n2 / n1
        ) * torch.sin(phase1) * torch.sin(phase2)
    )

    normalized_wavevector = torch.full(
        (len(frequencies),),
        torch.tensor(float('nan'))
    )

    propagating = torch.abs(argument) <= 1.0

    normalized_wavevector[propagating] = (
        torch.arccos(argument[propagating]) / (2.0 * torch.pi)
    )

    return normalized_wavevector, argument