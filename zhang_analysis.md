# Analysis of Zhang et al. (2015): "Research on Magnetometer Positioning Technology Based on a Variable Magnetic Source"

**Source:** Shu Zhang, Daming Liu, Hua Zhang, Sining Zhou, *Applied Mechanics and Materials*, Vol. 721 (2015), pp. 490–495. doi:10.4028/www.scientific.net/AMM.721.490. Submitted 2014-10-15, published online 2014-12-24.

This document reconstructs the mathematical content of the original paper, states its
assumptions explicitly, and identifies the precise limitations addressed by our
extension. Equation numbers **(1)–(14)** refer to the numbering used in Zhang's paper.
Everything in Sections 1–5 appears in (or is directly implied by) the paper itself;
Section 6 contains our own commentary and is marked as such.

---

## 1. System description (as in the paper)

- A **variable magnetic source** consists of *three concentric, mutually orthogonal
  solenoids* wound on a spherical holder (Fig. 1 of the paper).
- A switching circuit connects the coils sequentially (positions A, B, C, D):
  during Δt₁ only the x-coil is driven, during Δt₂ only the y-coil, during Δt₃ only
  the z-coil, and during Δt₄ the circuit is open so the sensor measures the background
  (geomagnetic) field. The period is T = Δt₁ + Δt₂ + Δt₃ + Δt₄
  (time-division multiplexing).
- The sensor to be localized is a **three-axis magnetometer** at unknown position
  M(x, y, z) whose own measurement axes (u, v, w) have *unknown orientation*. Only the
  **modulus** H = √(h_u² + h_v² + h_w²) is used, which is invariant under rotation of
  the sensor frame. This is the central idea: scalar (modulus) measurements remove the
  need for sensor attitude and for geomagnetic reference directions.
- The center of the source is the coordinate origin; the source coil axes define the
  global x, y, z axes.

## 2. Equations of the paper (reconstructed)

Zhang works with the field intensity produced by each coil and absorbs the
permeability μ into the moment. With coil radius R, per-turn current I, number of
turns n, and permeability μ:

**(1)** m_x = m_y = m_z = μ n I π R²   (equal moments by construction)

**(2)** Dipole field in spherical coordinates (coil ↔ equivalent dipole):
  **H** = (2m cos θ)/(4π r³) **e**_r + (m sin θ)/(4π r³) **e**_θ

**(3)** Field modulus:
  H = |**H**| = m √(4cos²θ + sin²θ) / (4π r³) = m √(3cos²θ + 1) / (4π r³),
  where θ is the angle between the dipole moment **m** and the position vector **r**.

With cos θ_x = x/r for the x-coil (and analogously for y, z), the three sequentially
measured moduli H₁, H₂, H₃ (acquired within Δt₁, Δt₂, Δt₃) are:

**(4)** H₁ = (m_x / 4π r³) √( (4x² + y² + z²) / r² )
**(5)** H₂ = (m_y / 4π r³) √( (x² + 4y² + z²) / r² )
**(6)** H₃ = (m_z / 4π r³) √( (x² + y² + 4z²) / r² )

Using r² = x² + y² + z² and m_x = m_y = m_z, the sum of squares collapses:

**(7)** H₁² + H₂² + H₃² = 6 m_x² / (16 π² r⁶)

**(8)** r = [ √6 · m_x / ( 4π √(H₁² + H₂² + H₃²) ) ]^{1/3}

Substituting (8) back into (4)–(6) yields closed-form coordinates:

**(9)**  x = [ √6 m_x / (4π √(H₁²+H₂²+H₃²)) ]^{1/3} · √( (5H₁² − H₂² − H₃²) / (3H₁² + 3H₂² + 3H₃²) )
**(10)** y = [ √6 m_x / (4π √(H₁²+H₂²+H₃²)) ]^{1/3} · √( (5H₂² − H₁² − H₃²) / (3H₁² + 3H₂² + 3H₃²) )
**(11)** z = [ √6 m_x / (4π √(H₁²+H₂²+H₃²)) ]^{1/3} · √( (5H₃² − H₁² − H₂²) / (3H₁² + 3H₂² + 3H₃²) )

*Numerically verified:* for orthogonal unit axes these formulas recover r to machine
precision and |x|, |y|, |z| exactly.

If the moments are unequal (m_x ≠ m_y ≠ m_z), the measured values H′ᵢ are first
rescaled before applying (9)–(11):

**(12)** H₁ = H₁′
**(13)** H₂ = (m_x/m_y) H₂′
**(14)** H₃ = (m_x/m_z) H₃′

## 3. Simulation study of the paper

- Earth coordinate system oxyz; sensor axes aligned with it (for comparison purposes
  only — the scalar method does not need this).
- The source is given an inclination ("rock"/tilt) angle φ that varies over the cycle:
  φ = +1° during Δt₁, 0° during Δt₂, −1° during Δt₃, 0° during Δt₄.
- Moments m_x = m_y = m_z = 10000 (units as in the paper).
- 21 sensors on the line x = −10:1:10 m, y = 10 m, z = 10 m.
- Results: range r error < 0.2 % for both methods compared; the proposed scalar
  method attains **maximum coordinate error 1.3 %**, **average 0.3 %** under ±1° source
  tilt. The comparison method (three-component/vector positioning) shows large y, z
  errors near x = 0 due to a **singular point at x = 0** of the component-based
  formulas; the scalar method is free of that singularity.

## 4. Assumptions of the original method

A1. **Point-dipole model**: each coil is replaced by an ideal magnetic dipole at the
    common center (valid in the far field, r ≫ R).
A2. **Exact mutual orthogonality** of the three coil moment directions
    (m̂_x ⊥ m̂_y ⊥ m̂_z, aligned with the global axes). This is a *hardware*
    assumption guaranteed "by construction" of the spherical holder.
A3. **Known moment magnitudes**, equal by construction (Eq. 1) or known ratios
    (Eqs. 12–14).
A4. **Concentric coils**: all three dipoles share the same origin.
A5. Sequential (time-multiplexed) excitation; background field measured in Δt₄ and
    (implicitly) subtracted; the sensor is static over one cycle T, or slowly moving.
A6. Noise-free algebra: Eqs. (7)–(11) are exact only for noiseless measurements;
    no estimation-theoretic treatment (no least squares, no covariance) is given.
A7. The sensor measures the *modulus* of the coil field after background removal;
    orientation of the sensor is irrelevant (rotation invariance of the norm).

## 5. Equations that depend on perfect orthogonality

- **(4)–(6)** use cos θᵢ = (component of r along the *nominal* axis)/r. If the true
  moment direction û_i deviates from the nominal axis e_i, then cos θᵢ = û_i·r/r and
  these expressions acquire first-order errors in the tilt angles.
- **(7)** relies on Σᵢ (û_i·r̂)² = 1, i.e., on {û₁, û₂, û₃} forming an *orthonormal*
  triad (Σ û_i û_iᵀ = I). For non-orthogonal unit vectors Σ û_i û_iᵀ ≠ I and the sum
  of squares is no longer independent of direction, which **biases the range estimate
  (8) at first order in the tilt angles**.
- Consequently **(8)–(11)** inherit a first-order bias. *Numerically verified:*
  halving the tilt angles halves the position error of (8)–(11), confirming the error
  is first order in the misalignment; at ~1° tilts the coordinate errors are at the
  percent level, consistent with the paper's own simulation (max 1.3 %).

## 6. Solution multiplicity and ambiguities (our commentary)

The paper itself does not analyze multiplicity; (9)–(11) silently return the
non-negative square roots. The actual situation is:

1. **Octant (sign) ambiguity.** Equations (4)–(6) depend only on x², y², z², so all
   eight points (±x, ±y, ±z) produce identical measurement triples. Zhang's formulas
   return the first-octant representative. External prior knowledge is needed to pick
   the correct octant.
2. **Antipodal ambiguity is fundamental.** The dipole field is even, B(−r) = B(r),
   so r and −r are indistinguishable from any set of scalar magnitude measurements of
   co-located dipoles — regardless of coil orientations. (This is a subset of item 1
   in the orthogonal case.)
3. **Noise robustness of the radicands.** With noisy data, 5Hᵢ² − Hⱼ² − Hₖ² in
   (9)–(11) can become negative near the coordinate planes (where the true coordinate
   is close to zero); the formulas then fail unless clamped.
4. *Numerically verified:* with misaligned (non-orthogonal) coil axes the eight
   octant candidates are **no longer** exactly magnitude-equivalent — only the
   antipodal pair ±r remains exact. The residuals that separate the spurious octants
   are O(α) (α = tilt magnitude), so for small α the discrimination is noise-limited.

## 7. Precise limitations addressed by our extension

L1. **A2 fails in practice.** Manufacturing tolerances, winding asymmetries and
    mechanical deformation produce angular misalignments of the coil moment
    directions. Zhang's own simulation shows percent-level errors at ±1° tilt but
    offers **no compensation mechanism** — the tilt is treated as an uncontrolled
    disturbance, not a calibratable parameter.
L2. **No calibration stage.** The paper assumes moments known from Eq. (1)
    (geometry/current) and directions known by construction. There is no procedure to
    estimate the actual moment directions from measurements.
L3. **No estimation framework.** The closed-form inversion is exact only in the ideal
    noiseless, orthogonal case; there is no least-squares refinement, no Jacobian,
    no error propagation, no covariance analysis.
L4. **No ambiguity analysis.** The octant/antipodal multiplicity of the scalar
    method is not discussed.

Our extension keeps Zhang's attractive properties (scalar measurements, sensor
attitude independence, closed-form initialization, time-division multiplexing) and
adds: (i) a six-parameter angular calibration of the moment directions from magnitude
measurements at known positions, (ii) a misalignment-aware measurement model,
(iii) a first-order position correction and a Gauss–Newton/Levenberg–Marquardt
refinement initialized by Zhang's closed form, and (iv) identifiability, ambiguity,
and error-propagation analysis.

## 8. Notation correspondence (Zhang → our manuscript)

| Zhang | Ours | Meaning |
|---|---|---|
| H₁, H₂, H₃ | y₁, y₂, y₃ (model h_i) | measured field moduli per coil |
| m_x = m_y = m_z = m | m_i = m | moment magnitudes (Eq. 1) |
| x, y, z; r | **r** = (x,y,z)ᵀ; r = ‖**r**‖ | sensor position |
| θ (per coil) | θ_i with cos θ_i = û_iᵀ r̂ | moment–position angle |
| H field with μ in m | **B**-field with explicit μ₀ | we use SI B-field convention |
| — | û_i(**α**), **α** ∈ ℝ⁶ | *new:* moment direction parameters |

Note on units: Zhang writes the dipole field for **H** with μ folded into m (Eq. 1).
We write **B**(r) = μ₀/(4πr⁵)(3rrᵀ − r²I)m. The two conventions coincide after the
substitution μ₀m_ours = m_Zhang (up to the μ vs μ₀ distinction, immaterial in air/
seawater). All of Zhang's Eqs. (3)–(11) carry over verbatim with m → μ₀m/… absorbed
into the constant.
