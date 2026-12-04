"""Held-out guard: the 5 real ML45 test families may only be touched after a declaration in the experiment log.

Procedure (a *research-process* guard, not a security boundary - editing the code defeats it, which is the point of making the procedure explicit):
  1. `metasteer heldout-declare` appends a HELDOUT-LOOK block (id, config hash, purpose, what will be measured, decision rule) to exp_log.md.
  2. `metasteer heldout-eval --declaration HL-00N` re-reads the log, requires the block to exist, to be unconsumed and to carry the SAME config hash
     as the config being run, writes a CONSUMED line (so a look is counted exactly once, even if the run crashes) and only then yields a token.
  3. Loading held-out tasks / environments requires that token."""
from __future__ import annotations
import datetime, os, re


class HeldoutError(RuntimeError):
    pass


class HeldoutToken:
    """Opaque capability. Only `authorize` creates valid ones."""
    __slots__ = ("decl_id", "config_hash", "_valid")
    _SENTINEL = object()

    def __init__(self, decl_id, config_hash, sentinel):
        if sentinel is not HeldoutToken._SENTINEL:
            raise HeldoutError("HeldoutToken can only be created by metasteer.data.heldout.authorize()")
        self.decl_id, self.config_hash, self._valid = decl_id, config_hash, True

    @property
    def valid(self):
        return self._valid


def _now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


_HDR = re.compile(r"^### HELDOUT-LOOK (HL-\d{3})\b", re.M)


def _read(path):
    return open(path).read() if os.path.exists(path) else ""


def existing_ids(path):
    return _HDR.findall(_read(path))


def declare(exp_log_path, config_hash, purpose, will_measure, decision_rule):
    """Append a declaration block; returns its id. Nothing is run by this call."""
    for name, val in (("purpose", purpose), ("will_measure", will_measure), ("decision_rule", decision_rule)):
        if not val or not val.strip():
            raise HeldoutError(f"declaration needs a non-empty {name}")
    ids = existing_ids(exp_log_path)
    n = 1 + max([int(i.split("-")[1]) for i in ids], default=0)
    decl_id = f"HL-{n:03d}"
    block = (f"\n### HELDOUT-LOOK {decl_id} (declared {_now()})\n- config_hash: {config_hash}\n- purpose: {purpose.strip()}\n"
             f"- will measure: {will_measure.strip()}\n- decision rule: {decision_rule.strip()}\n- status: DECLARED (not yet run)\n")
    os.makedirs(os.path.dirname(os.path.abspath(exp_log_path)), exist_ok=True)
    with open(exp_log_path, "a") as f:
        f.write(block)
    return decl_id


def authorize(exp_log_path, decl_id, config_hash):
    """Validate a declaration, mark it consumed (BEFORE any held-out access), and return the capability token."""
    txt = _read(exp_log_path)
    m = re.search(rf"^### HELDOUT-LOOK {re.escape(decl_id)}\b.*?(?=^### |\Z)", txt, re.M | re.S)
    if not m:
        raise HeldoutError(f"no declaration {decl_id} in {exp_log_path}: declare the look first (heldout-declare)")
    block = m.group(0)
    if f"{decl_id} status: CONSUMED" in txt:
        raise HeldoutError(f"declaration {decl_id} was already consumed; each declared look is a single run - declare a new one")
    h = re.search(r"- config_hash: (\w+)", block)
    if not h or h.group(1) != config_hash:
        raise HeldoutError(f"config hash mismatch: declared {h.group(1) if h else None}, running {config_hash}; "
                           f"the run must match what was declared")
    with open(exp_log_path, "a") as f:
        f.write(f"- {decl_id} status: CONSUMED {_now()}\n")
    return HeldoutToken(decl_id, config_hash, HeldoutToken._SENTINEL)


def require(token):
    if not isinstance(token, HeldoutToken) or not token.valid:
        raise HeldoutError("held-out families are guarded: obtain a token via heldout.authorize() after declaring the look in the experiment log")
    return token
