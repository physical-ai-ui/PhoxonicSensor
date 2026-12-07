import torch


def dynamical_matrix(n):
    """
    Dynamical matrix D_i for TE polarization.

    Normal incidence: theta_i = 0.
    """

    return torch.tensor(
        [
            [1.0, 1.0],
            [n, -n]
        ],
        dtype=torch.complex64
    )


def propagation_matrix(n, thickness, wavelength):
    """
    Propagation matrix P_i.
    """

    phi = 2.0 * torch.pi * n * thickness / wavelength

    return torch.tensor(
        [
            [torch.exp(1j * phi), 0.0],
            [0.0, torch.exp(-1j * phi)]
        ],
        dtype=torch.complex64
    )


def layer_matrix(n, thickness, wavelength):
    """
    D_i P_i D_i^(-1).
    """

    D = dynamical_matrix(n)

    P = propagation_matrix(
        n=n,
        thickness=thickness,
        wavelength=wavelength
    )

    return D @ P @ torch.linalg.inv(D)


def optical_total_matrix(
    n_si,
    n_sio2,
    n_liquid,
    d_si,
    d_sio2,
    d_cavity,
    wavelength,
    periods
):
    """
    Optical total transfer matrix using Eq. (11).

    Structure:
        Air | (Si/SiO2)^N | Cavity | (SiO2/Si)^N | Air
    """

    # Air dynamical matrix
    D_air = dynamical_matrix(1.0)

    # Si, SiO2 and cavity matrices
    M_si = layer_matrix(
        n_si,
        d_si,
        wavelength
    )

    M_sio2 = layer_matrix(
        n_sio2,
        d_sio2,
        wavelength
    )

    M_cavity = layer_matrix(
        n_liquid,
        d_cavity,
        wavelength
    )

    # Left periodic structure
    left_unit_cell = M_si @ M_sio2

    left_matrix = torch.linalg.matrix_power(
        left_unit_cell,
        periods
    )

    # Right periodic structure, mirrored
    right_unit_cell = M_sio2 @ M_si

    right_matrix = torch.linalg.matrix_power(
        right_unit_cell,
        periods
    )

    # Eq. (11)
    total_matrix = (
        torch.linalg.inv(D_air)
        @ left_matrix
        @ M_cavity
        @ right_matrix
        @ D_air
    )

    return total_matrix