"""Standalone Python examples exercising uncertainties 3.2.3 across scalar, array, and matrix workflows."""

import math
import numpy as np
import uncertainties
from uncertainties import (
    UFloat,
    correlated_values,
    correlated_values_norm,
    correlation_matrix,
    covariance_matrix,
    nominal_value,
    std_dev,
    ufloat,
    ufloat_fromstr,
    wrap,
)
from uncertainties import umath, unumpy
from uncertainties.unumpy import ulinalg


def dual_sensor_calibration_demo():
    """Compute the difference and sum of two range readings sharing a systematic offset."""
    shared_offset = ufloat(0.0, 0.5, tag="calibration_offset")
    sensor_a = ufloat(12.0, 0.2, tag="sensor_a_noise") + shared_offset
    sensor_b = ufloat(9.0, 0.2, tag="sensor_b_noise") + shared_offset

    delta = sensor_a - sensor_b
    total = sensor_a + sensor_b
    cov = covariance_matrix([sensor_a, sensor_b])
    corr = correlation_matrix([sensor_a, sensor_b])

    rebuilt_a, rebuilt_b = correlated_values(
        [nominal_value(sensor_a), nominal_value(sensor_b)],
        cov,
        tags=["rebuilt_a", "rebuilt_b"],
    )
    rebuilt_delta = rebuilt_a - rebuilt_b

    return {
        "delta_nominal": nominal_value(delta),
        "delta_std_dev": std_dev(delta),
        "total_std_dev": std_dev(total),
        "shared_covariance": cov[0][1],
        "correlation": float(corr[0, 1]),
        "rebuilt_delta_std_dev": std_dev(rebuilt_delta),
    }


def correlation_matrix_reconstruction_demo():
    """Build correlated thermal and pressure sensors from marginal uncertainties and a correlation matrix."""
    pairs = [(295.4, 0.8), (101.3, 0.4), (0.62, 0.03)]
    corr_mat = [
        [1.0, 0.65, -0.30],
        [0.65, 1.0, -0.15],
        [-0.30, -0.15, 1.0],
    ]
    temperature, pressure, humidity = correlated_values_norm(
        pairs,
        corr_mat,
        tags=["temp_K", "press_kPa", "rel_humidity"],
    )
    ideal_gas_ratio = pressure / temperature
    adjusted_index = ideal_gas_ratio * (1.0 - 0.1 * humidity)
    recomputed_corr = correlation_matrix([temperature, pressure, humidity])
    return {
        "ratio": adjusted_index,
        "ratio_nominal": nominal_value(adjusted_index),
        "ratio_std": std_dev(adjusted_index),
        "corr_01": float(recomputed_corr[0, 1]),
    }


def ohms_law_and_power_budget():
    """Propagate voltage and resistance uncertainties into current, power, and energy dissipation."""
    voltage = ufloat(12.40, 0.15, tag="supply_voltage")
    series_resistor = ufloat(47.0, 0.9, tag="series_resistor")
    load_resistor = ufloat(100.0, 1.5, tag="load_resistor")

    total_resistance = series_resistor + load_resistor
    loop_current = voltage / total_resistance
    load_voltage = loop_current * load_resistor
    load_power = (load_voltage ** 2) / load_resistor
    efficiency = load_resistor / total_resistance

    contributions = {}
    for variable, component in load_power.error_components().items():
        contributions[variable.tag] = component

    sensitivities = {
        "dP_dV": load_power.derivatives[voltage],
        "dP_dRs": load_power.derivatives[series_resistor],
        "dP_dRl": load_power.derivatives[load_resistor],
    }
    return {
        "current": loop_current,
        "load_power": load_power,
        "efficiency": efficiency,
        "contributions": contributions,
        "sensitivities": sensitivities,
    }


def optical_refraction_snells_law():
    """Propagate angular measurement uncertainty through Snell's law and critical angle expressions."""
    incident_deg = ufloat(38.5, 0.4, tag="incident_angle")
    n_air = ufloat(1.00029, 0.00001, tag="air_index")
    n_glass = ufloat(1.517, 0.004, tag="glass_index")

    incident_rad = umath.radians(incident_deg)
    sin_refracted = (n_air / n_glass) * umath.sin(incident_rad)
    refracted_rad = umath.asin(sin_refracted)
    refracted_deg = umath.degrees(refracted_rad)

    critical_rad = umath.asin(n_air / n_glass)
    critical_deg = umath.degrees(critical_rad)
    margin_deg = critical_deg - incident_deg

    return {
        "refracted_deg": refracted_deg,
        "critical_deg": critical_deg,
        "margin_deg": margin_deg,
        "is_subcritical": margin_deg > 0.0,
    }


def polar_coordinate_conversion(x_coord, y_coord):
    """Convert uncertain Cartesian coordinates into radius and bearing angle using umath.atan2."""
    radius = umath.sqrt(x_coord ** 2 + y_coord ** 2)
    angle_rad = umath.atan2(y_coord, x_coord)
    angle_deg = umath.degrees(angle_rad)
    return {
        "radius_nominal": nominal_value(radius),
        "radius_std": std_dev(radius),
        "angle_rad": angle_rad,
        "angle_deg": angle_deg,
    }


def trajectory_bearing_example():
    """Evaluate correlated Cartesian displacements sharing an origin offset."""
    origin_x = ufloat(0.0, 0.12, tag="origin_x")
    origin_y = ufloat(0.0, 0.08, tag="origin_y")
    target_x = ufloat(4.2, 0.05, tag="target_x") - origin_x
    target_y = ufloat(3.1, 0.05, tag="target_y") - origin_y

    polar = polar_coordinate_conversion(target_x, target_y)
    cross_cov = covariance_matrix([polar["radius_nominal"] * 0 + target_x, polar["angle_rad"]])
    return {
        "radius": polar["radius_std"],
        "angle_deg": polar["angle_deg"],
        "cov_x_angle": cross_cov[0][1],
    }


def thermal_decay_and_small_exponents():
    """Compare umath.expm1 against exp(x) - 1 for small negative dimensionless quantities."""
    delta_t = ufloat(0.002, 0.0001, tag="time_step")
    rate = ufloat(0.05, 0.002, tag="decay_rate")
    exponent = -rate * delta_t

    accurate_change = -umath.expm1(exponent)
    naive_change = 1.0 - umath.exp(exponent)
    ratio = accurate_change / naive_change

    return {
        "accurate": accurate_change,
        "naive": naive_change,
        "relative_diff": nominal_value(ratio) - 1.0,
    }


def wrapped_blackbody_integrand():
    """Use uncertainties.wrap with both numerical and explicit partial derivatives."""
    def spectral_factor(wavelength_um, temp_k):
        c2 = 14387.77
        ratio = c2 / (wavelength_um * temp_k)
        return 1.0 / (math.exp(ratio) - 1.0)

    def d_factor_d_wavelength(wavelength_um, temp_k):
        c2 = 14387.77
        ratio = c2 / (wavelength_um * temp_k)
        exp_r = math.exp(ratio)
        return (c2 * exp_r) / ((wavelength_um ** 2) * temp_k * ((exp_r - 1.0) ** 2))

    def d_factor_d_temp(wavelength_um, temp_k):
        c2 = 14387.77
        ratio = c2 / (wavelength_um * temp_k)
        exp_r = math.exp(ratio)
        return (c2 * exp_r) / (wavelength_um * (temp_k ** 2) * ((exp_r - 1.0) ** 2))

    wrapped_numeric = wrap(spectral_factor)
    wrapped_analytic = wrap(
        spectral_factor,
        derivatives_args=[d_factor_d_wavelength, d_factor_d_temp],
    )

    lam = ufloat(10.0, 0.05, tag="wavelength")
    temp = ufloat(300.0, 1.2, tag="temperature")

    val_num = wrapped_numeric(lam, temp)
    val_ana = wrapped_analytic(lam, temp)
    return {
        "numeric": val_num,
        "analytic": val_ana,
        "agreement": abs(std_dev(val_num) - std_dev(val_ana)),
    }


def wrapped_keyword_calibration_model():
    """Wrap a multi-parameter calibration function using keyword-argument derivative mappings."""
    def linear_response(raw_counts, gain=1.0, offset=0.0):
        return gain * (raw_counts - offset)

    wrapped_calib = wrap(
        linear_response,
        derivatives_args=[lambda raw_counts, gain=1.0, offset=0.0: gain],
        derivatives_kwargs={
            "gain": lambda raw_counts, gain=1.0, offset=0.0: raw_counts - offset,
            "offset": lambda raw_counts, gain=1.0, offset=0.0: -gain,
        },
    )

    counts = ufloat(1520.0, 4.5, tag="adc_counts")
    gain = ufloat(0.025, 0.0003, tag="adc_gain")
    offset = ufloat(110.0, 2.0, tag="adc_offset")
    calibrated = wrapped_calib(counts, gain=gain, offset=offset)
    return {
        "calibrated": calibrated,
        "nominal": nominal_value(calibrated),
        "std_dev": std_dev(calibrated),
    }


def parsing_and_formatting_showcase():
    """Demonstrate string parsing formats and standard output formatting options."""
    samples = [
        "12.58+/-0.23",
        "12.58 ± 0.23",
        "3.85e5 +/- 2.3e4",
        "(38.5 +/- 2.3)e4",
        "72.15(4)",
        "680(41)e-3",
        "23.29",
    ]
    parsed = [ufloat_fromstr(text) for text in samples]

    formatted_records = []
    for item in parsed:
        formatted_records.append({
            "default": f"{item}",
            "pretty": format(item, "P"),
            "shorthand": format(item, ".1uS"),
            "latex": format(item, "L"),
            "parenthesized": format(item, ".2up"),
            "percent": format(item / 100.0, ".1u%"),
        })
    return formatted_records


def z_score_quality_control():
    """Check measurement consistency against reference standards using UFloat.std_score."""
    reference_mass_g = 50.000
    batch = [
        ufloat_fromstr("50.04(3)"),
        ufloat_fromstr("49.95(2)"),
        ufloat_fromstr("50.14(4)"),
    ]
    scores = [sample.std_score(reference_mass_g) for sample in batch]
    within_two_sigma = [abs(score) <= 2.0 for score in scores]
    mixed_inputs = [batch[0], 50.0, batch[1]]
    extracted_nominals = [nominal_value(val) for val in mixed_inputs]
    extracted_stds = [std_dev(val) for val in mixed_inputs]
    return {
        "scores": scores,
        "within_two_sigma": within_two_sigma,
        "nominals": extracted_nominals,
        "stds": extracted_stds,
    }


def unumpy_array_operations_demo():
    """Perform vectorized trigonometry and mixed-array inspection with uncertainties.unumpy."""
    angles_deg = unumpy.uarray([15.0, 30.0, 45.0, 60.0], [0.2, 0.3, 0.25, 0.4])
    angles_rad = angles_deg * (math.pi / 180.0)
    sines = unumpy.sin(angles_rad)
    cosines = unumpy.cos(angles_rad)
    identity_check = sines ** 2 + cosines ** 2

    mixed_array = np.array([ufloat(3.0, 0.4), 2.0, ufloat(5.5, 0.1)], dtype=object)
    mixed_nominals = unumpy.nominal_values(mixed_array)
    mixed_stds = unumpy.std_devs(mixed_array)

    return {
        "sines_nom": unumpy.nominal_values(sines).tolist(),
        "sines_std": unumpy.std_devs(sines).tolist(),
        "identity_nom": unumpy.nominal_values(identity_check).tolist(),
        "identity_std": unumpy.std_devs(identity_check).tolist(),
        "mixed_nominals": mixed_nominals.tolist(),
        "mixed_stds": mixed_stds.tolist(),
    }


def linear_system_inversion_demo():
    """Invert a 2x2 matrix of uncertain measurements and solve a linear calibration system."""
    mat_values = [[2.0, 0.5], [0.3, 1.5]]
    mat_stds = [[0.04, 0.02], [0.01, 0.03]]
    calib_matrix = unumpy.umatrix(mat_values, mat_stds)

    inverse_matrix = ulinalg.inv(calib_matrix)
    rhs_vector = unumpy.uarray([[5.0], [3.2]], [[0.08], [0.06]])
    solution = inverse_matrix * rhs_vector

    sol_nom = unumpy.nominal_values(solution)
    sol_std = unumpy.std_devs(solution)
    return {
        "inverse_nominals": unumpy.nominal_values(inverse_matrix).tolist(),
        "solution_nominals": np.asarray(sol_nom).ravel().tolist(),
        "solution_stds": np.asarray(sol_std).ravel().tolist(),
    }


def rectangular_pseudoinverse_demo():
    """Compute a Moore-Penrose pseudoinverse for an overdetermined uncertain design matrix."""
    design_nom = [[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]]
    design_std = [[0.01, 0.0], [0.01, 0.02], [0.01, 0.03]]
    design_arr = unumpy.uarray(design_nom, design_std)

    pinv_arr = ulinalg.pinv(design_arr, rcond=1e-12)
    observations = unumpy.uarray([1.1, 2.9, 5.2], [0.08, 0.10, 0.12])
    fitted_params = pinv_arr @ observations

    return {
        "intercept": fitted_params[0],
        "slope": fitted_params[1],
        "pinv_shape": pinv_arr.shape,
    }


def weighted_least_squares_two_readings():
    """Combine independent measurements using inverse-variance weights inside uncertainties."""
    readings = [(10.12, 0.15), (10.35, 0.25), (10.05, 0.10), (10.22, 0.20)]
    variables = [ufloat(val, err, tag=f"obs_{idx}") for idx, (val, err) in enumerate(readings)]
    weights = [1.0 / (err ** 2) for _, err in readings]
    total_weight = sum(weights)
    weighted_mean = sum(w * var for w, var in zip(weights, variables)) / total_weight

    cov = covariance_matrix(variables + [weighted_mean])
    is_ufloat = isinstance(weighted_mean, UFloat)
    return {
        "weighted_mean": weighted_mean,
        "nominal": nominal_value(weighted_mean),
        "std_dev": std_dev(weighted_mean),
        "cov_size": len(cov),
        "is_ufloat": is_ufloat,
    }


def dynamic_stddev_update_demo():
    """Illustrate how updating a Variable's std_dev dynamically updates dependent expressions."""
    base_length = ufloat(2.50, 0.01, tag="length")
    base_width = ufloat(1.20, 0.02, tag="width")
    area = base_length * base_width
    perimeter = 2.0 * (base_length + base_width)

    initial_area_std = std_dev(area)
    base_length.std_dev = 0.05
    updated_area_std = std_dev(area)
    updated_perim_std = std_dev(perimeter)

    return {
        "initial_area_std": initial_area_std,
        "updated_area_std": updated_area_std,
        "updated_perim_std": updated_perim_std,
    }


def custom_array_wrapper_demo():
    """Wrap a NumPy array transformation with uncertainties.unumpy.core.wrap_array_func."""
    def normalize_vector(arr):
        norm = np.sqrt(np.sum(arr ** 2))
        return arr / norm

    uncertain_normalize = uncertainties.unumpy.core.wrap_array_func(normalize_vector)
    vec = unumpy.uarray([3.0, 4.0], [0.06, 0.08])
    unit_vec = uncertain_normalize(vec)
    squared_sum = np.sum(unit_vec ** 2)

    return {
        "unit_nominals": unumpy.nominal_values(unit_vec).tolist(),
        "unit_stds": unumpy.std_devs(unit_vec).tolist(),
        "unit_norm_squared": squared_sum,
    }


def comparison_and_boolean_semantics():
    """Verify pragmatic comparison and boolean rules for independent and identical UFloats."""
    x_val = ufloat(3.14, 0.01, tag="x")
    y_val = ufloat(3.14, 0.01, tag="y")
    z_zero = ufloat(0.0, 0.05, tag="z")
    exact_zero = ufloat(0.0, 0.0, tag="exact_zero")

    return {
        "x_eq_x": x_val == x_val,
        "x_eq_y": x_val == y_val,
        "x_gt_zero": x_val > z_zero,
        "bool_x": bool(x_val),
        "bool_z_zero": bool(z_zero),
        "bool_exact_zero": bool(exact_zero),
    }


def run_all_examples():
    """Execute each workflow and summarize key scalar metrics."""
    cal = dual_sensor_calibration_demo()
    corr = correlation_matrix_reconstruction_demo()
    power = ohms_law_and_power_budget()
    optics = optical_refraction_snells_law()
    traj = trajectory_bearing_example()
    decay = thermal_decay_and_small_exponents()
    blackbody = wrapped_blackbody_integrand()
    linear_cal = wrapped_keyword_calibration_model()
    qc = z_score_quality_control()
    arr = unumpy_array_operations_demo()
    inv_res = linear_system_inversion_demo()
    pinv_res = rectangular_pseudoinverse_demo()
    wls = weighted_least_squares_two_readings()
    dyn = dynamic_stddev_update_demo()
    norm_res = custom_array_wrapper_demo()
    cmp_res = comparison_and_boolean_semantics()

    print("Dual sensor delta:", cal["delta_nominal"], "+/-", round(cal["delta_std_dev"], 3))
    print("Gas ratio std:", round(corr["ratio_std"], 5))
    print("Load power:", power["load_power"])
    print("Refracted angle (deg):", optics["refracted_deg"])
    print("Trajectory angle (deg):", traj["angle_deg"])
    print("Thermal decay diff:", decay["relative_diff"])
    print("Blackbody wrapper agreement:", blackbody["agreement"])
    print("Calibrated ADC:", linear_cal["calibrated"])
    print("QC within 2 sigma:", qc["within_two_sigma"])
    print("Array identity stds:", arr["identity_std"])
    print("Linear system solution:", inv_res["solution_nominals"])
    print("Fitted slope:", pinv_res["slope"])
    print("Weighted mean:", wls["weighted_mean"])
    print("Updated area std:", round(dyn["updated_area_std"], 4))
    print("Normalized unit vector norm^2:", norm_res["unit_norm_squared"])
    print("Comparison x == y:", cmp_res["x_eq_y"], "bool(exact_zero):", cmp_res["bool_exact_zero"])


if __name__ == "__main__":
    run_all_examples()


def rounding_and_custom_formatting_demo():
    """Exercise uncertainties.formatting helpers and PDG significant-digit selection."""
    from uncertainties import formatting

    std_values = [0.00142, 0.0354, 0.949, 1.25, 18.7]
    pdg_results = [formatting.PDG_precision(val) for val in std_values]
    first_digits = [formatting.first_digit(val) for val in [0.0, 0.045, 12.3, 450.0]]
    limits = [formatting.signif_dgt_to_limit(12.345, d) for d in [1, 2, 3]]
    superscripts = [formatting.to_superscript(exp) for exp in [-5, -1, 0, 2, 10]]
    normalized_exp = [formatting.nrmlze_superscript(s) for s in ["12", "-3", "0"]]

    sample = ufloat(0.0001234, 0.0000142, tag="micro_amp")
    formatted_variants = {
        "pdg_default": uncertainties.core.format_ufloat(sample, "f"),
        "two_sig": uncertainties.core.format_ufloat(sample, ".2uf"),
        "sci_pretty": uncertainties.core.format_ufloat(sample, ".2uEP".replace("E", "e")),
        "latex_short": uncertainties.core.format_ufloat(sample, ".1uSL"),
        "aligned_width": uncertainties.core.format_ufloat(sample, "+12.2ue"),
    }
    return {
        "pdg_results": pdg_results,
        "first_digits": first_digits,
        "limits": limits,
        "superscripts": superscripts,
        "normalized_exp": normalized_exp,
        "formatted_variants": formatted_variants,
    }


def parsing_edge_cases_demo():
    """Demonstrate parentheses parsing, float conversion, and core parsing helpers."""
    from uncertainties import core, parsing

    raw_inputs = [
        "12.34(5)",
        "12.34(142)",
        "12.5(3.4)",
        "12.3(4.2)e3",
        "13.4(nan)e10",
        "23.2",
    ]
    parsed_pairs = [parsing.parse_error_in_parentheses(txt) for txt in raw_inputs]
    core_pairs = [core.str_to_number_with_uncert(txt) for txt in ["12.58+/-0.23", "1.2(3)e-4", "nan"]]
    pretty_floats = [parsing.to_float(txt) for txt in ["3.14159", "-1.2×10⁻¹²", "2.5e-3"]]

    invalid_count = 0
    for bad in ["not_a_number", "12.3(abc)", ""]:
        try:
            ufloat_fromstr(bad)
        except ValueError:
            invalid_count += 1

    return {
        "parsed_pairs": parsed_pairs,
        "core_pairs": core_pairs,
        "pretty_floats": pretty_floats,
        "invalid_count": invalid_count,
    }


def partial_derivative_and_exception_wrapper_demo():
    """Use uncertainties.ops.partial_derivative, no_complex_result, and nan_if_exception."""
    from uncertainties import ops

    def bilinear_gain(signal, bias=0.0, scale=1.0):
        return scale * (signal ** 2) + bias * signal

    d_signal = ops.partial_derivative(bilinear_gain, 0)
    d_scale = ops.partial_derivative(bilinear_gain, "scale")

    safe_sqrt = ops.no_complex_result(lambda z: z ** 0.5)
    real_root = safe_sqrt(9.0)
    complex_caught = False
    try:
        safe_sqrt(-1.0)
    except ValueError:
        complex_caught = True

    safe_div = uncertainties.nan_if_exception(lambda a, b: a / b)
    zero_div_res = safe_div(ufloat(5.0, 0.1), 0.0)

    return {
        "d_signal": d_signal(3.0, bias=2.0, scale=1.5),
        "d_scale": d_scale(3.0, bias=2.0, scale=1.5),
        "real_root": real_root,
        "complex_caught": complex_caught,
        "zero_div_nominal": nominal_value(zero_div_res),
    }


def umath_special_functions_demo():
    """Exercise umath.fsum, frexp, ldexp, modf, ceil, and acos on uncertain values."""
    terms = [ufloat(0.1, 0.001, tag="t1"), ufloat(0.2, 0.002, tag="t2"), ufloat(0.3, 0.003, tag="t3")]
    accurate_sum = umath.fsum(terms)

    val = ufloat(6.75, 0.05, tag="val")
    mantissa, exponent = umath.frexp(val)
    reconstructed = umath.ldexp(mantissa, exponent)
    frac_part, int_part = umath.modf(val)
    ceiling_val = umath.ceil(val)
    angle_rad = umath.acos(ufloat(0.5, 0.01, tag="cos_theta"))

    return {
        "accurate_sum": accurate_sum,
        "mantissa": mantissa,
        "exponent": exponent,
        "reconstructed": reconstructed,
        "frac_part": frac_part,
        "int_part": int_part,
        "ceiling_val": ceiling_val,
        "angle_rad": angle_rad,
    }


def affine_scalar_and_matrix_attributes_demo():
    """Inspect LinearCombination, to_affine_scalar, and unumpy.matrix attributes."""
    from uncertainties import core

    const_affine = core.to_affine_scalar(42.0)
    x_var = ufloat(10.0, 0.4, tag="x_var")
    y_var = ufloat(2.5, 0.1, tag="y_var")
    expr = 3.0 * x_var - 2.0 * y_var + const_affine

    combo = core.LinearCombination({x_var: 3.0, y_var: -2.0})
    was_expanded = combo.expanded()
    if not was_expanded:
        combo.expand()

    mat = unumpy.umatrix(([4.0, 1.0], [1.0, 3.0]), ([0.1, 0.02], [0.02, 0.1]))
    inv_mat = mat.getI()
    nom_mat = mat.nominal_values
    derivative_wrt_x = uncertainties.unumpy.core.derivative(expr, x_var)

    return {
        "expr": expr,
        "was_expanded": was_expanded,
        "now_expanded": combo.expanded(),
        "inv_nom": unumpy.nominal_values(inv_mat).tolist(),
        "nom_mat_shape": nom_mat.shape,
        "derivative_wrt_x": derivative_wrt_x,
    }


def uncertainty_budget_table_demo():
    """Rank independent error contributions for a multi-sensor physical experiment."""
    length = ufloat(1.250, 0.004, tag="beam_length")
    width = ufloat(0.080, 0.001, tag="beam_width")
    thickness = ufloat(0.012, 0.0003, tag="beam_thickness")
    force = ufloat(45.0, 0.6, tag="applied_load")
    deflection = ufloat(0.0042, 0.00015, tag="tip_deflection")

    modulus = (4.0 * force * (length ** 3)) / (width * (thickness ** 3) * deflection)
    total_var = std_dev(modulus) ** 2
    budget = []
    for var, err in modulus.error_components().items():
        share = (err ** 2) / total_var if total_var > 0.0 else 0.0
        budget.append((var.tag, err, round(100.0 * share, 2)))
    budget.sort(key=lambda item: item[1], reverse=True)
    return {"modulus": modulus, "budget": budget}


def calibration_curve_interpolation_demo():
    """Propagate slope and intercept uncertainties onto predicted calibrated readings."""
    slope, intercept = correlated_values(
        [2.05, -0.35],
        [[0.0016, -0.0012], [-0.0012, 0.0025]],
        tags=["slope", "intercept"],
    )
    raw_readings = [ufloat(1.5, 0.04, tag="r1"), ufloat(3.2, 0.05, tag="r2"), ufloat(5.0, 0.06, tag="r3")]
    calibrated = [slope * reading + intercept for reading in raw_readings]
    cov_out = covariance_matrix(calibrated)
    corr_out = correlation_matrix(calibrated)
    return {
        "calibrated": calibrated,
        "cov_01": cov_out[0][1],
        "corr_02": float(corr_out[0, 2]),
    }


def correlated_values_norm_zero_std_demo():
    """Handle an exact constant alongside uncertain measurements in correlated_values_norm."""
    pairs = [(10.0, 0.2), (5.0, 0.0), (8.0, 0.4)]
    corr_mat = [
        [1.0, 0.0, 0.5],
        [0.0, 1.0, 0.0],
        [0.5, 0.0, 1.0],
    ]
    a_val, exact_const, b_val = correlated_values_norm(pairs, corr_mat, tags=["a", "const", "b"])
    combined = (a_val + b_val) / exact_const
    return {
        "combined": combined,
        "exact_std": std_dev(exact_const),
        "ab_cov": covariance_matrix([a_val, b_val])[0][1],
    }
