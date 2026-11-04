"""Natural-unit constants and conversions with GeV = 1.

Multiply numeric values by a unit constant to express them in the project's
natural units; divide by that constant to recover values in the named unit.
Cosmological parameters are imported from ``core.cosmology``.
"""

import math
import numpy as np

from core.cosmology import (
    CMB_TEMPERATURE_K,
    HELIUM_MASS_FRACTION,
    H0_KM_S_MPC,
    LITTLE_H,
    OMEGA_B,
    OMEGA_LAMBDA,
    OMEGA_M,
)

GeV = 1
TeV = 10**3 * GeV
MeV = 10**-3 * GeV
keV = 10**-3 * MeV
eV = 10**-3 * keV
meV = 10**-3 * eV

Kg = 5.6096 * 10**26 * GeV
Gram = 10**-3 * Kg
Meter = 1/(0.1973 * 10**-15 * GeV)
CentiMeter = 10**-2 * Meter
FemtoMeter = 10**-15 * Meter
KiloMeter = 10**3 * Meter
Second = 2.99792458 * 10**8 * Meter
Hz = Second**-1
kHz = 10**3 * Hz
MHz = 10**6 * Hz
GHz = 10**9 * Hz
THz = 10**12 * Hz
mHz = 10**-3 * Hz
Hour = 3600*Second
Year = 365*24*Hour

Kelvin = 8.62 * 10**-5 * eV
microKelvin = 10**-6 * Kelvin
Joule = Kg * Meter**2 * Second**-2
erg = 10**-7 * Joule
Watt = Joule * Second**-1
Jansky = 10**-26 * Watt / Meter**2 / Hz
milliJansky = 10**-3 * Jansky
Newton = Kg * Meter * Second**-2
Pa = Kg * Meter**-1 * Second**-2
GPa = 10**9 * Pa

NAvo = 6.022 * 10**23
bar = 10**5 * Pa
Torr = 1/750.061683 * bar
nst = bar/(273.15 * Kelvin)

MPlanck = 1.2209*math.pow(10, 19)
GN = math.pow(MPlanck, -2)
mPlanck = MPlanck/math.sqrt(8*math.pi)

kpc = 3261*Year
Mpc = math.pow(10, 3)*kpc
pc = math.pow(10, -3)*kpc
AU = 150 * 10**6 * 10**3 * Meter
RSolar = 695.51 * 10**6 * Meter
MSolar = 1.98 * 10**30 * Kg
LumSolar = 3.827 * 10**26 * Watt
MassEarth = 5.972 * 10**24 * Kg
MassMoon = 0.012300 * MassEarth
MassJupiter = 1.898 * 10**27 * Kg
aJupiter = 5.2044 * AU
MassVenus = 4.867 * 10**24 * Kg
aVenus = 0.72333 * AU
MassDensityEarth = 5.59 * Kg/(10 * CentiMeter)**3
RadiusEarth = 6371 * 10**3 * Meter
SigmaThompson = 6.652 * 10 **-29 * Meter**2
L_sun = 3.828*10**26*Watt

Hubble0 = H0_KM_S_MPC*KiloMeter/Second/Mpc
zeq = 3250
HubbleEq = Hubble0*math.pow(1+zeq, 3/2) 
aeq = 1/(1 + zeq)
RhoCrit = (3*math.pow(Hubble0,2))/(8*math.pi*GN)
hubble0 = LITTLE_H
OmegaM = OMEGA_M
OmegaLambda = OMEGA_LAMBDA
OmegaB = OMEGA_B
Yp = HELIUM_MASS_FRACTION
RhoDMU = (OmegaM-OmegaB)*RhoCrit
RhoDMG = 0.4/math.pow(CentiMeter, 3)
v0DM = 235*1000*Meter/Second
SigmavDM = v0DM/math.sqrt(2)
t0 = 6.586 * 10**32 * eV**-1 
TCMB0 = CMB_TEMPERATURE_K*Kelvin


def blackbody_dBdT(frequency, temperature=TCMB0):
    """Derivative of blackbody spectral radiance per frequency and temperature.

    Frequencies and temperatures are in the project's natural units.  The
    radiance is per steradian, with steradians dimensionless.
    """
    frequency = np.asarray(frequency, dtype=float)
    x = 2*np.pi*frequency/temperature
    return 4*np.pi*frequency**3*x*np.exp(x)/(temperature*np.expm1(x)**2)

arcmin = (2*math.pi)/360/60
arcsec = (2*math.pi)/360/3600
mas = math.pow(10, -3)*arcsec
muas = math.pow(10, -6)*arcsec
masy = math.pow(10, -3)*arcsec/Year
muasy = math.pow(10, -6)*arcsec/Year
muasyy = math.pow(10, -6)*arcsec/math.pow(Year, 2)
degree = math.radians(1.0)

Tesla = 195 * eV**2
Gauss = 10**-4 * Tesla
AlphaEM = 1/137
ElectronCharge  = np.sqrt(4 * np.pi * AlphaEM)
Coulomb = (5.28 * 10**-19)**-1
Volt = eV/ElectronCharge
Ampere = Coulomb/Second
Ohm = Volt/Ampere
Farad = Coulomb/Volt
Henry = Joule/Ampere**2
Debye = 3.33564 * 10**-30 * Coulomb * Meter

MProton = 0.938 * GeV
MPion = 134.976 * MeV
MElectron = 511. * keV
MQuarkUp = 2.01 * MeV
MQuarkDown = 4.79 * MeV
MHiggs = 125 * GeV
vEW = 246 * GeV
MuNuclear = ElectronCharge/(2 *MProton)
MuBohr = ElectronCharge/(2 *MElectron)
BohrRadius = 1/(AlphaEM *MElectron)
Angstrom  = 10**-10 * Meter
fm = 10**-15 * Meter
amu = 1.67377 * 1e-27 * Kg
nH = OmegaB*(1-Yp)*RhoCrit/amu
nHe = OmegaB*Yp*RhoCrit/(4*amu)

# Helium contributes one free electron while it is HeII and one additional
# electron when it becomes HeIII.  Keep the abundance ratio and the fraction
# of fully-ionized electrons in separate, explicitly named quantities: they
# have different denominators and are not interchangeable.
helium_to_hydrogen_number_ratio = nHe / nH
helium_electron_fraction = nHe / (nH + 2*nHe)


def mean_free_electron_density_today(x_HeIII):
    """Return the present-day mean free-electron density for helium reionization.

    ``x_HeIII`` is the fraction of helium nuclei in the doubly ionized state.
    Hydrogen is assumed to be HII and the remaining helium to be HeII, so the
    endpoints are ``nH + nHe`` at ``x_HeIII = 0`` and ``nH + 2*nHe`` at
    ``x_HeIII = 1``.
    """

    x_HeIII = np.asarray(x_HeIII, dtype=float)
    return nH + nHe * (1 + x_HeIII)

barn = 10**-28 * Meter**2
fb = 10**-15 * barn
GF = 1.166 * 10**-5 * GeV**-2
