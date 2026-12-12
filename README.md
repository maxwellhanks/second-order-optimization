# second-order-optimization
Matrix-Free Second-Order Optimisation for Machine Learning

## 1. Overview

A major challenge in optimization is that first-order methods only use gradient information, where second-order methods can utilise local curvature by means of a Hessian. However, explicitly constructing and factoring the Hessian may be computationally expensive when the number of parameters is large.

Newton-Krylov methods avoid forming the Hessian by approximately solving the system using iterative methods that only require Hessian-vector products. Modern automatic differentiation makes products accessible without full construction of the Hessian. PyTorch supports this through autodiff and function transforms.

The underlying challenge is deciding when approximate second-order steps justify computational cost, and how to handle directions of negative curvature in non-convex objectives.

Thus, we propose the following question:

*Can an adaptive inner-solver tolerance reduce computational cost of Hessian-free optimisation while preserving convergenge on ill-conditioned learning problems?*