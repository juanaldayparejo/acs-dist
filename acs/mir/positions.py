#!/usr/local/bin/python3
# -*- coding: utf-8 -*-
#
# acs - Python package to process observations from TGO/ACS
# database - Functions to make a database of the ACS MIR observations
#
# Copyright (C) 2026 Juan Alday
#
# ACS is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.


# Wavenumber limits in cm⁻¹, with 50 subtracted from each minimum
# and 150 added to each maximum.
acs_mir_coverage = {
    0: {
        "secondary_grating": 361,
        "relative_angle_deg": 7.5,
        "diffraction_orders": (205, 213),
        "wavenumber_min": 2720.,
        "wavenumber_max": 2730.,
    },
    3: {
        "secondary_grating": 361,
        "relative_angle_deg": 7.5,
        "diffraction_orders": (205, 213),
        "wavenumber_min": 3445.042,
        "wavenumber_max": 3610.246,
    },
    4: {
        "secondary_grating": 361,
        "relative_angle_deg": 5.7,
        "diffraction_orders": (214, 223),
        "wavenumber_min": 3596.129,
        "wavenumber_max": 3777.899,
    },
    5: {
        "secondary_grating": 361,
        "relative_angle_deg": 3.9,
        "diffraction_orders": (224, 235),
        "wavenumber_min": 3779.825,
        "wavenumber_max": 3995.885,
    },
    6: {
        "secondary_grating": 361,
        "relative_angle_deg": 2.1,
        "diffraction_orders": (236, 248),
        "wavenumber_min": 3947.483,
        "wavenumber_max": 4199.145,
    },
    7: {
        "secondary_grating": 361,
        "relative_angle_deg": 0.3,
        "diffraction_orders": (249, 258),
        "wavenumber_min": 4147.006,
        "wavenumber_max": 4436.482,
    },
    9: {
        "secondary_grating": 180,
        "relative_angle_deg": -3.3,
        "diffraction_orders": (142, 149),
        "wavenumber_min": 2358.656,
        "wavenumber_max": 2564.651,
    },
    10: {
        "secondary_grating": 180,
        "relative_angle_deg": -5.1,
        "diffraction_orders": (150, 161),
        "wavenumber_min": 2528.098,
        "wavenumber_max": 2760.801,
    },
    11: {
        "secondary_grating": 180,
        "relative_angle_deg": -6.9,
        "diffraction_orders": (162, 174),
        "wavenumber_min": 2659.636,
        "wavenumber_max": 2952.635,
    },
    12: {
        "secondary_grating": 180,
        "relative_angle_deg": -8.7,
        "diffraction_orders": (175, 190),
        "wavenumber_min": 2893.745,
        "wavenumber_max": 3239.370,
    },
    13: {
        "secondary_grating": 180,
        "relative_angle_deg": -10.5,
        "diffraction_orders": (191, 208),
        "wavenumber_min": 3178.025,
        "wavenumber_max": 3643.157,
    },
}