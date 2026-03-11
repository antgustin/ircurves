"""Terminology and naming conventions used in the codebase.

Internal terminology
--------------------
df: Discount factor.
yf: Year-fraction.
fwd: Forward rate.
zero: Zero-coupon rate. Typically satisfies df = 1 / (1 + yf*zero) or similar.
t: Internal representation of time, as days over reference date.
lambdas: Internal parameters determining the curve's shape. A curve has n+1 
    lambda parameters in total, indexed from 0 to n. The n-th lambda generally
    determines the extrapolation method beyond the last pillar.
rt: r(t)*t function, where r(t) is the continuous zero-coupon rate. A curve
    is generally defined as a specific interpolant over r(t)*t.
obj: Objective (for optimization).
jac: Jacobian matrix (for optimization).
pred: Predicted value, usually from a fitted curve/model.
pv: Present value.
ref: Reference (date).
fix: Fixing (date).
mat: Maturity (date).
freq: Frequency.

Contract dates
--------------
date_ref: Reference date. The date on which a contract's price is agreed upon;
    practically the 'data' date. A curve's reference date is that of the 
    underlying data. Treated as t=0 internally.
date_spot: Spot date. The date on which the contract starts. 
date_fix: Fixing date. The date on which the floating rate is determined for the
  upcoming contract period. Valid attribute for ZeroQuote only.
date_mat: Maturity date. The date on which the contract matures.

  ref  spot        fix  settle      mat
---|----|-----------|-----|----------|--->

Other abbreviations
-------------------
"Zero": Zero-coupon instrument, such as a deposit or FRA.
"FRA": Forward Rate Agreement.
"IRS": Interest Rate Swap.
"OIS": Overnight Index Swap.

Curve methods
-------------
"smooth_forward": Cubic spline interpolant over r(t)*t.
"step_forward": Linear interpolant over r(t)*t.
"linear_zero": Linear interpolant over r(t).

"""
