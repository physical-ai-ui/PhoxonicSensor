import torch

def acoustic_interface_matrix(rho_left, v_left, rho_right, v_right, position, frequency):
    """
    Acoustic interface matrix from Eq. (3).

    Maps the wave coefficients in the right-hand medium
    to the wave coefficients in the left-hand medium.
    """

    omega = 2.0 * torch.pi * frequency

    z1 = rho_left * v_left
    z2 = rho_right * v_right

    k1 = omega / v_left
    k2 = omega / v_right

    x = position

    matrix = (1.0 / (2.0 * z1)) * torch.tensor(
        [
            [
                (z1 + z2) * torch.exp(1j * (k1 - k2) * x),
                (z1 - z2) * torch.exp(1j * (k1 + k2) * x)
            ],
            [
                (z1 - z2) * torch.exp(-1j * (k1 + k2) * x),
                (z1 + z2) * torch.exp(-1j * (k1 - k2) * x)
            ]
        ],
        dtype=complex
    )

    return matrix


def acoustic_total_matrix(layers, frequency):
    """
    Total acoustic transfer matrix.

    The matrix multiplication follows Eqs. (5)-(7).
    The layers are supplied from left to right.

    Each layer must contain:
        thickness
        density
        velocity
    """

    total_matrix = torch.eye(2, dtype=torch.complex64 )

    position = 0.0

    for i in range(len(layers) - 1):

        left_layer = layers[i]
        right_layer = layers[i + 1]

        position += left_layer["thickness"]

        interface = acoustic_interface_matrix(
            rho_left=left_layer["density"],
            v_left=left_layer["velocity"],
            rho_right=right_layer["density"],
            v_right=right_layer["velocity"],
            position=position,
            frequency=frequency
        )

        total_matrix = total_matrix @ interface

    return total_matrix