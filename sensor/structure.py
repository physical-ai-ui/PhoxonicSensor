def build_acoustic_layers(
    periods,
    d_si,
    d_sio2,
    d_cavity,
    rho_si,
    rho_sio2,
    rho_liquid,
    v_si,
    v_sio2,
    v_liquid
):
    """
    Build the acoustic multilayer structure.

    Structure:
        (Si / SiO2)^N | Liquid cavity | (SiO2 / Si)^N

    Parameters
    ----------
    periods : int
        Number of unit cells on each side.

    d_si, d_sio2, d_cavity : float
        Layer thicknesses in meters.

    rho_si, rho_sio2, rho_liquid : float
        Material densities in kg/m^3.

    v_si, v_sio2, v_liquid : float
        Longitudinal sound velocities in m/s.

    Returns
    -------
    layers : list
        Acoustic multilayer structure.
    """

    if rho_liquid is None:
        raise ValueError(
            "The liquid density is not specified in the paper's "
            "main text. Supply the value from reference [15] "
            "before calculating acoustic transmission."
        )

    layers = []

    # Left side: (Si / SiO2)^N
    for _ in range(periods):

        layers.append({
            "thickness": d_si,
            "density": rho_si,
            "velocity": v_si
        })

        layers.append({
            "thickness": d_sio2,
            "density": rho_sio2,
            "velocity": v_sio2
        })

    # Liquid cavity
    layers.append({
        "thickness": d_cavity,
        "density": rho_liquid,
        "velocity": v_liquid
    })

    # Right side: (SiO2 / Si)^N
    for _ in range(periods):

        layers.append({
            "thickness": d_sio2,
            "density": rho_sio2,
            "velocity": v_sio2
        })

        layers.append({
            "thickness": d_si,
            "density": rho_si,
            "velocity": v_si
        })

    return layers