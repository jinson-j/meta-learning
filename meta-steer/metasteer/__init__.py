"""metasteer: meta-trained test-time steering of a frozen flow-matching policy (Meta-World ML45).

Architecture (see README.md):
  frozen base flow policy  +  PPS-style proxy steering v = v_base + gamma * (f(z) - f(0))  +  test-time context-space ES inner loop (critic-free, group-relative)
  +  learned reward proposer Phi (potential shaping)  +  learned gate (warm start over the context bank)  +  rotating-subset meta-training.
"""
__version__ = "0.1.0"
