"""Episode returns and metrics built from observation slots. Slots (39-d obs): hand [0:3], obj1 [4:7], obj2 [11:14], goal [36:39].
phi_slots is the FIXED (untrained) stand-in for the architecture's reward proposer Phi over entity slots; r~_t = Phi(s_{t+1}) - Phi(s_t) (potential-based shaping, Ng et al. 1999).
`telescoped` is the sum of r~ over an episode (= Phi(s_T) - Phi(s_0)); `state_avg` is a NON potential-invariant variant (mean_t Phi(s_t)), used only where flagged."""
import numpy as np
HAND, OBJ1, OBJ2, GOAL = slice(0, 3), slice(4, 7), slice(11, 14), slice(36, 39)

def phi_slots(O):
    O = np.asarray(O); n = np.linalg.norm
    phi = -n(O[:, HAND] - O[:, OBJ1], axis=1) - n(O[:, OBJ1] - O[:, GOAL], axis=1)
    pop = (np.abs(O[:, OBJ2]).sum(1) > 1e-8)
    return phi - pop * n(O[:, OBJ2] - O[:, GOAL], axis=1)

def phi_shifted_goal(delta):
    d = np.asarray(delta, np.float32)
    return lambda O: -np.linalg.norm(np.asarray(O)[:, HAND] - (np.asarray(O)[:, GOAL] + d), axis=1)

def telescoped(phi):
    return lambda ep: float(phi(ep["obs"])[-1] - phi(ep["obs"])[0])

def state_avg(phi):
    return lambda ep: float(phi(ep["obs"][1:]).mean())

def ep_metrics(ep, phi=None):
    O = ep["obs"]; d = np.linalg.norm(O[:, HAND] - O[:, OBJ1], axis=1)
    m = dict(success=float(ep["success"]), moved=float(np.linalg.norm(O[:, OBJ1] - O[0, OBJ1], axis=1).max() > 0.02),
             min_hand_obj=float(d.min()), final_hand_obj=float(d[-1]), dense=float(ep["rew_sum"]))
    if phi is not None:
        p = phi(O); m.update(phi_final=float(p[-1]), dphi=float(p[-1] - p[0]), phi_mean=float(p[1:].mean()))
    return m
