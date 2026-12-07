import torch
from scipy.signal import find_peaks, peak_widths


class SensorMetrics:

    def __init__(
        self,
        wavelengths_nm,
        step_size_nm,
        wavelength_min,
        wavelength_max
    ):

        if wavelengths_nm.dim() != 1:
            raise ValueError("wavelengths_nm must be a 1D tensor")

        if step_size_nm <= 0:
            raise ValueError("step_size_nm must be positive")

        if wavelength_min >= wavelength_max:
            raise ValueError("wavelength_min must be less than wavelength_max")

        self.wavelengths = wavelengths_nm.detach().cpu().numpy()
        self.dw = step_size_nm

        self.wavelength_min = wavelength_min
        self.wavelength_max = wavelength_max

        self.mask = (
            (self.wavelengths >= wavelength_min) &
            (self.wavelengths <= wavelength_max)
        )

        if not torch.any(self.mask):
            raise ValueError("No wavelengths inside the specified range")

        self.wavelengths_window = self.wavelengths[self.mask]

    # =====================================================
    # Resonance extraction and FWHM
    # =====================================================

    def extract_dip(self, reflectance_spectrum):

        R = reflectance_spectrum.squeeze()

        if R.dim() != 1:
            raise ValueError(
                "reflectance_spectrum must be 1D after squeeze()"
            )

        if len(R) != len(self.wavelengths):
            raise ValueError(
                "Spectrum length must match wavelengths length"
            )

        R = R.detach().cpu().numpy()
        R_window = R[self.mask]

        # Convert reflectance dip into a peak
        inverted_R = -R_window

        # Detect resonance dip
        peaks, _ = find_peaks(inverted_R)

        if len(peaks) == 0:
            return torch.tensor(float('nan')), torch.tensor(float('nan'))

        # Select the deepest reflectance dip
        peak_idx = peaks[torch.argmax(inverted_R[peaks])]

        lambda_res = self.wavelengths_window[peak_idx]

        # Calculate FWHM using SciPy
        widths, _, left_ips, right_ips = peak_widths(
            inverted_R,
            [peak_idx],
            rel_height=0.5
        )

        # Convert width from samples to nm
        fwhm = widths[0] * self.dw

        # Reject incomplete resonance widths at window boundaries
        if (
            left_ips[0] <= 0
            or right_ips[0] >= len(R_window) - 1
            or fwhm <= 0
        ):
            fwhm = torch.tensor(float('nan'))

        return lambda_res, fwhm

    # =====================================================
    # Optical sensitivity (Equation 14a)
    # =====================================================

    @staticmethod
    def calculate_sensitivity(lambda_base, lambda_shifted, dn):

        if (
            not torch.isfinite(lambda_base)
            or not torch.isfinite(lambda_shifted)
            or abs(dn) <= 1e-12
        ):
            return torch.tensor(float('nan'))

        return abs(lambda_shifted - lambda_base) / abs(dn)

    # =====================================================
    # Quality factor
    # =====================================================

    @staticmethod
    def calculate_quality_factor(lambda_res, fwhm):

        if (
            not torch.isfinite(lambda_res)
            or not torch.isfinite(fwhm)
            or fwhm <= 0
        ):
            return torch.tensor(float('nan'))

        return lambda_res / fwhm

    # =====================================================
    # Optical FoM (Equation 15a)
    # =====================================================

    @staticmethod
    def calculate_fom(sensitivity, q_factor, lambda_res):

        if (
            not torch.isfinite(sensitivity)
            or not torch.isfinite(q_factor)
            or not torch.isfinite(lambda_res)
            or lambda_res <= 0
        ):
            return torch.tensor(float('nan'))

        return (sensitivity * q_factor) / lambda_res

    # =====================================================
    # Complete evaluation
    # =====================================================

    def evaluate(self, R_base, R_shifted, dn):

        lambda_base, fwhm_base = self.extract_dip(R_base)

        lambda_shifted, fwhm_shifted = self.extract_dip(R_shifted)

        sensitivity = self.calculate_sensitivity(
            lambda_base,
            lambda_shifted,
            dn
        )

        q_factor = self.calculate_quality_factor(
            lambda_shifted,
            fwhm_shifted
        )

        fom = self.calculate_fom(
            sensitivity,
            q_factor,
            lambda_shifted
        )

        return {
            "lambda_res": lambda_shifted,
            "fwhm": fwhm_shifted,
            "sensitivity": sensitivity,
            "fom": fom,
            "q_factor": q_factor
        }