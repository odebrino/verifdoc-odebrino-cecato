from uncertainties import correlated_values, covariance_matrix, nominal_value, std_dev, ufloat

# Use one calibration offset for both readings.
calibration = ufloat(0.0, 0.5)
first = ufloat(12.0, 0.2) + calibration
second = ufloat(9.0, 0.2) + calibration
difference = first - second

# Reconstruct the readings from their nominal values and covariance.
means = [nominal_value(first), nominal_value(second)]
covariance = covariance_matrix([first, second])
rebuilt_first, rebuilt_second = correlated_values(means, covariance)

# Compare with independent readings that have the same marginal uncertainty.
independent_first = ufloat(means[0], std_dev(first))
independent_second = ufloat(means[1], std_dev(second))

print(f"Shared covariance: {covariance[0][1]:.3f} m²")
print(f"Difference: {nominal_value(difference):.3f} m")
print(f"Shared calibration standard deviation: {std_dev(difference):.3f} m")
print(f"Reconstructed standard deviation: {std_dev(rebuilt_first - rebuilt_second):.3f} m")
print(f"Independent standard deviation: {std_dev(independent_first - independent_second):.3f} m")
