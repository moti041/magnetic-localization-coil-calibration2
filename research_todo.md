# Research TODO — Calibration-Aided Extension of Zhang's Scalar Magnetic Localization

Status legend: [x] done in this draft · [ ] open

## Phase 1 — Literature and mathematical analysis
- [x] Read Zhang et al. (2015), AMM 721:490–495 (PDF in repo: `zhang2014.pdf`)
- [x] Reconstruct equations (Z1)–(Z14) and verify (Z7)–(Z11) numerically (machine precision)
- [x] Document assumptions, ambiguities and limitations → `zhang_analysis.md`
- [ ] Dedicated literature search on source-side angular calibration of magnetic
      localization systems (novelty claim is currently stated conservatively)
- [ ] Verify bibliographic details of `uniqueness2006` (author names appear only
      abbreviated in Zhang's reference list) and `han2012` (Zhang cites it as IEEE
      Sensors Journal; the matching paper is MDPI Sensors 12(2):2026–2061)

## Phase 2 — Mathematical extension (verified numerically during development)
- [x] Closed-form magnitude h_i = (μ0 m/4π r⁴)√(3(uᵀr)² + r²)  (≡ Zhang Z3 for u = e_i)
- [x] Six-angle parameterization u_i(α), exact unit norm, orthonormal tangents at 0
- [x] First-order split: 3 non-orthogonality angles γ_ij = sums, 3 rigid-rotation
      combos = differences of the α's
- [x] Range bias of Zhang init: (r0 − r)/r = −(1/12) r̂ᵀE r̂ (first order in α)
- [x] Position Jacobian H_r (verified vs. central differences, ~1e−9)
- [x] Angular Jacobian H_α, exact per-coil block decoupling (verified, ~1e−9)
- [x] Sensitivity profile ∝ |sin2θ|/√(1+3cos²θ), maximum at θ* = arccos(1/√3) ≈ 54.7°
- [x] Ambiguity: octant symmetry broken by misalignment to antipodal pair
      (verified: spurious octants have O(α) residual, antipode exact)
- [x] Error propagation Σ_r ≈ H_r†(R + H_α Σ_α H_αᵀ)H_r†ᵀ
- [ ] OPEN: analytic characterization of the singular set {r : det H_r(r) = 0}
- [ ] OPEN: formal proof (beyond sketch) of Proposition 2(iii) genericity
- [ ] OPEN: identifiability analysis for joint angle + magnitude + offset
      calibration (up to 12 parameters)
- [ ] OPEN: non-asymptotic octant-selection error probability vs. SNR and ‖α‖

## Phase 3 — Manuscript
- [x] main.tex + 13 section files + appendix, compilable placeholders, cross-refs
- [x] references.bib (11 entries, all verified or taken from Zhang's own list)
- [ ] Draw Figure 1 (system geometry) and Figure 2 (calibration geometry) schematics
- [ ] Author names, affiliations, journal template/format selection

## Phase 4 — Simulation campaign (required results)
- [ ] Implement simulator per §Simulation (exact misaligned dipole model, MC loop)
- [ ] Fig. 3: error vs. misalignment (hypotheses: Z linear, Z+1 quadratic)
- [ ] Fig. 4: error vs. noise + covariance prediction overlay
- [ ] Fig. 5: calibration accuracy vs. N and geometry (1/√N law; coplanar floor)
- [ ] Fig. 6: Jacobian singular values / conditioning maps
- [ ] Fig. 7: init vs. one-step vs. full refinement on Zhang's benchmark line
- [ ] Fig. 8: spatial error distribution in 3-D region; octant-failure map
- [ ] Validate covariance formula within 20 % in its linear regime
- [ ] Model-mismatch study: finite coil size, non-concentricity

## Phase 5 — Experimental campaign (required results)
- [ ] Build/borrow three-coil source + switching circuit + surveyed fixture
- [ ] Pre-characterization: dipole-regime check, noise floor, moment constant
- [ ] Stage A acquisition + angular estimation + cross-validation (Fig. 10)
- [ ] Stage B localization at ≥20 held-out positions vs. ground truth (Fig. 11)
- [ ] Uncertainty quantification and bias attribution

## Suggested next research steps
1. Run the simulation campaign (fastest path to a submittable paper).
2. Close the octant-selection probability analysis (adds statistical depth).
3. Extend calibration to 12 parameters (angles + magnitudes + offsets) with
   rank analysis — likely the most-requested reviewer extension.
4. Motion-coupled estimation across multiplexing cycles (moving sensor).
5. Literature search, then sharpen or temper the novelty claims accordingly.
