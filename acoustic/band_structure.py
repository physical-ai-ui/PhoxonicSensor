import torch 

def acoustic_bloch(frequencies, d1, d2, rho1, rho2, v1, v2):
    """
    Phononic Bloch wave vector using Eq. (9).

    Returns:
        normalized_wavevector: k_a * Lambda / (2*pi)
        dispersion_argument: argument of arccos
    """


    z1 = rho1 * v1
    z2 = rho2 * v2

    phase1 = 2.0 * torch.pi * frequencies * d1 / v1
    phase2 = 2.0 * torch.pi * frequencies * d2 / v2

    argument = (
        torch.cos(phase1) * torch.cos(phase2)
        - 0.5 * (
            z1 / z2 + z2 / z1
        ) * torch.sin(phase1) * torch.sin(phase2)
    )

    normalized_wavevector = torch.full(
        (len(frequencies),),
        torch.nan
    )

    propagating = torch.abs(argument) <= 1.0

    normalized_wavevector[propagating] = (
        torch.arccos(argument[propagating]) / (2.0 * torch.pi)
    )

    return normalized_wavevector, argument