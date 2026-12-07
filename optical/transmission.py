import torch

from optical.transfer_matrix import optical_total_matrix


def optical_transmission(
    frequencies,
    n_si,
    n_sio2,
    n_liquid,
    d_si,
    d_sio2,
    d_cavity,
    periods
):
    """
    Optical transmittance using Eq. (12).

    Frequency is supplied in Hz.
    Lengths are supplied in meters.
    """

    c = 299792458.0

    transmission = torch.zeros(len(frequencies))
    wavelengths = c / frequencies

    for i, wavelength in enumerate(wavelengths):

        matrix = optical_total_matrix(
            n_si=n_si,
            n_sio2=n_sio2,
            n_liquid=n_liquid,
            d_si=d_si,
            d_sio2=d_sio2,
            d_cavity=d_cavity,
            wavelength=wavelength,
            periods=periods
        )

        transmission[i] = torch.abs(
            1.0 / matrix[0, 0]
        ) ** 2

    return wavelengths, transmission