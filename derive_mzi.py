"""
Derive the correct decomposition from the MZI matrix structure
"""

import numpy as np

def mzi_matrix(theta, phi):
    """MZI matrix: T = P_phi @ BS @ P_theta @ BS"""
    BS = (1/np.sqrt(2)) * np.array([[1, 1j], [1j, 1]])
    P_theta = np.diag([np.exp(1j*theta), 1])
    P_phi = np.diag([np.exp(1j*phi), 1])
    return P_phi @ BS @ P_theta @ BS

print("Analyzing MZI matrix structure")
print("="*60)

# Test with different theta values
theta_vals = [0, np.pi/4, np.pi/2, 3*np.pi/4, np.pi]
phi = np.pi/4  # fixed phi for testing

print(f"\nMZI matrices for different θ (with φ={phi:.3f}):")
print("-"*60)

for theta in theta_vals:
    T = mzi_matrix(theta, phi)
    print(f"\nθ={theta:.3f}:")
    print(f"  T[0,0] = {T[0,0]:.3f}")
    print(f"  T[1,0] = {T[1,0]:.3f}")
    print(f"  |T[0,0]|² = {abs(T[0,0])**2:.3f}")
    print(f"  |T[1,0]|² = {abs(T[1,0])**2:.3f}")
    print(f"  arg(T[0,0]) = {np.angle(T[0,0]):.3f}")
    print(f"  arg(T[1,0]) = {np.angle(T[1,0]):.3f}")
    print(f"  arg(T[1,0]) - arg(T[0,0]) = {np.angle(T[1,0]) - np.angle(T[0,0]):.3f}")

print("\n" + "="*60)
print("Now test the inverse: Given T, recover θ and φ")
print("="*60)

# For a given (θ, φ), we want to recover them from T
test_cases = [
    (np.pi/3, np.pi/4),   # 60°, 45°
    (np.pi/2, 0.0),       # 90°, 0°
    (np.pi/4, np.pi/2),   # 45°, 90°
    (0.0, np.pi/3),       # 0°, 60°
    (np.pi/6, np.pi/6),   # 30°, 30°
]

for theta_test, phi_test in test_cases:
    print(f"\n{'='*40}")
    print(f"Testing θ={theta_test:.3f}, φ={phi_test:.3f}")
    print(f"{'='*40}")
    
    T = mzi_matrix(theta_test, phi_test)
    
    # Look at the first column
    a = T[0, 0]
    b = T[1, 0]
    
    print(f"First column: a={a:.3f}, b={b:.3f}")
    print(f"|a|² = {abs(a)**2:.3f}, |b|² = {abs(b)**2:.3f}")
    
    # Try to recover theta from |a| and |b|
    r = np.sqrt(abs(a)**2 + abs(b)**2)
    cos_theta_half = abs(a) / r
    theta_from_mag = 2 * np.arccos(cos_theta_half)
    print(f"Recovered θ from magnitudes: {theta_from_mag:.3f}")
    print(f"Actual θ: {theta_test:.3f}")
    
    # Try to recover phi from phases
    phase_diff = np.angle(b) - np.angle(a)
    print(f"Phase difference (arg(b)-arg(a)): {phase_diff:.3f}")
    print(f"Actual φ: {phi_test:.3f}")
    
    # Try different relationships
    print(f"\nTesting relationships:")
    print(f"  φ_test - phase_diff = {phi_test - phase_diff:.3f}")
    print(f"  φ_test + phase_diff = {phi_test + phase_diff:.3f}")
    print(f"  -phase_diff = {-phase_diff:.3f}")
