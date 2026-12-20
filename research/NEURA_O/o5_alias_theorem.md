# O5 observational alias bound (restricted, elementary)

Consider two equally likely worlds with the same own response coefficients a,b, the same observed calibration sensor after both off-diagonal entries are masked, identical noise and nuisance, and the same public action u=(u0,u1). Their hidden coupling is +c and -c for c>0. The respective true response vectors are y+ = (a*u0+c*u1, b*u1+c*u0) and y- = (a*u0-c*u1, b*u1-c*u0).

Any deterministic predictor of the identical observation and action must output the same p in both worlds. Set m=(a*u0,b*u1), d=(c*u1,c*u0), so y±=m±d. The average per-output squared loss over the two worlds is

    (||p-m-d||² + ||p-m+d||²)/4
      = ||p-m||²/2 + ||d||²/2
      >= c²*(u0²+u1²)/2.

Equality holds exactly at p=m, the uncoupled oracle prediction. The lower bound is positive for nonzero action. A randomized predictor whose randomness is independent of the hidden sign given the identical observation obeys the same lower bound in expectation, by averaging the identity over its output distribution. Under unit cross-action, the two signs are opposite; a deterministic binary predictor is right on exactly one of the two, and an independent randomized binary predictor has expected accuracy exactly 1/2.

This is an elementary conditional-identifiability result, not a novelty or formal-proof-assistant claim. It depends on equal sign priors, masked coupling, identical remaining observables and public action, and absence of additional correlated information. It does not imply coupling is non-identifiable with the unmasked calibration or with additional interventions. The O5 verifier checks the algebraic identity and equality case on preserved exact observation aliases; numerical tests are not the proof.
