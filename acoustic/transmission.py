import torch

from acoustic.transfer_matrix import acoustic_total_matrix


def acoustic_transmission(layers, frequencies):
    """
    Calculate acoustic transmittance using Eq. (8).
    """

    transmission = torch.zeros(len(frequencies))

    for i, frequency in enumerate(frequencies):

        matrix = acoustic_total_matrix(
            layers=layers,
            frequency=frequency
        )

        transmission[i] = torch.abs(1.0 / matrix[0, 0]) ** 2

    return transmission