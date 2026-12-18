"""A fully synthetic maintenance catalogue and technician descriptions.

Everything here is invented for this study: the plant, the equipment tags,
the catalogue and its codes, and every description. Nothing is derived from a
company document.

Two vocabularies are kept apart on purpose:

* the **office vocabulary** below (titles and curated aliases of the
  catalogue), which an engine may index;
* the **worker vocabulary** (``_WORKER_*``), used only to write the
  descriptions. It overlaps only partly with the engine lexicon in
  ``resources/maintenance_en.json``, which was written and frozen before this
  generator. Variants unknown to the engine (``chngd``, ``put in new``,
  ``nipped up`` ...) are therefore realistic gaps rather than rules tuned to the
  benchmark.

The generator decides the expected entries, so a synthetic score measures
agreement with the generator's own assumptions. It is useful to compare
components under controlled phenomena (abbreviations, misspellings, multiple
tasks, out-of-catalogue work, tasks not yet done); it does not estimate
performance on real descriptions.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from ..data import CatalogueEntry, Dataset, Request

# ============================================================================ office side
#: object key -> (family, office name, office aliases)
OBJECTS: Dict[str, Tuple[str, str, Tuple[str, ...]]] = {
    "bearing": ("rotating", "rolling bearing", ("bearing",)),
    "seal": ("fluid", "mechanical seal", ("shaft seal",)),
    "gasket": ("fluid", "flange gasket", ("gasket",)),
    "belt": ("transmission", "V-belt", ("drive belt",)),
    "chain": ("transmission", "drive chain", ("roller chain",)),
    "sprocket": ("transmission", "chain sprocket", ("sprocket",)),
    "pulley": ("transmission", "belt pulley", ("sheave",)),
    "coupling": ("rotating", "shaft coupling", ("flexible coupling",)),
    "motor": ("drive", "electric motor", ("drive motor",)),
    "gearbox": ("drive", "gear reducer", ("gearbox",)),
    "pump": ("fluid", "centrifugal pump", ("pump unit",)),
    "impeller": ("fluid", "pump impeller", ("impeller",)),
    "valve": ("fluid", "control valve", ("valve",)),
    "solenoid": ("fluid", "solenoid valve coil", ("solenoid",)),
    "hose": ("fluid", "hydraulic hose", ("flexible hose",)),
    "filter": ("fluid", "filter cartridge", ("filter element",)),
    "nozzle": ("fluid", "spray nozzle", ("nozzle",)),
    "cylinder": ("fluid", "pneumatic cylinder", ("actuator",)),
    "sensor": ("electrical", "proximity sensor", ("inductive sensor",)),
    "encoder": ("electrical", "rotary encoder", ("encoder",)),
    "thermocouple": ("electrical", "temperature probe", ("thermocouple",)),
    "contactor": ("electrical", "motor contactor", ("contactor",)),
    "cable": ("electrical", "power cable", ("cable",)),
    "light": ("electrical", "signal lamp", ("indicator lamp",)),
    "roller": ("conveying", "conveyor roller", ("idler roller",)),
    "conveyor": ("conveying", "belt conveyor", ("conveyor",)),
    "guard": ("structure", "safety guard", ("machine guard",)),
    "bushing": ("rotating", "plain bushing", ("bush",)),
    "oil": ("lubricant", "gear oil", ("lubricating oil",)),
    "grease": ("lubricant", "bearing grease", ("grease charge",)),
}

#: action key -> (office noun, office alias templates using {o})
ACTIONS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "replace": ("replacement", ("{o} change", "renewal of {o}")),
    "repair": ("repair", ("{o} fix",)),
    "inspect": ("inspection", ("{o} check", "visual check of {o}")),
    "lubricate": ("lubrication", ("greasing of {o}",)),
    "adjust": ("adjustment", ("{o} setting",)),
    "align": ("alignment", ("{o} alignment check",)),
    "clean": ("cleaning", ("{o} wash",)),
    "calibrate": ("calibration", ("{o} calibration check",)),
    "tighten": ("retightening", ("{o} torque check",)),
    "overhaul": ("overhaul", ("{o} rebuild",)),
    "refill": ("top-up", ("{o} topping up",)),
    "test": ("functional test", ("{o} test run",)),
}

#: which actions exist in the catalogue for each object
ALLOWED: Dict[str, Tuple[str, ...]] = {
    "bearing": ("replace", "lubricate", "inspect"),
    "seal": ("replace", "inspect"),
    "gasket": ("replace",),
    "belt": ("replace", "adjust", "inspect", "align"),
    "chain": ("replace", "adjust", "lubricate"),
    "sprocket": ("replace",),
    "pulley": ("replace", "align"),
    "coupling": ("replace", "align", "inspect"),
    "motor": ("replace", "overhaul", "inspect", "test"),
    "gearbox": ("replace", "overhaul", "inspect"),
    "pump": ("replace", "overhaul", "repair", "test"),
    "impeller": ("replace", "clean"),
    "valve": ("replace", "repair", "calibrate", "test"),
    "solenoid": ("replace", "test"),
    "hose": ("replace", "repair"),
    "filter": ("replace", "clean"),
    "nozzle": ("replace", "clean", "adjust"),
    "cylinder": ("replace", "repair", "adjust"),
    "sensor": ("replace", "adjust", "calibrate", "test"),
    "encoder": ("replace", "calibrate"),
    "thermocouple": ("replace", "calibrate"),
    "contactor": ("replace", "test"),
    "cable": ("replace", "repair", "inspect"),
    "light": ("replace",),
    "roller": ("replace", "lubricate"),
    "conveyor": ("inspect", "clean", "adjust", "repair"),
    "guard": ("repair", "tighten"),
    "bushing": ("replace", "lubricate"),
    "oil": ("replace", "refill"),
    "grease": ("refill",),
}

#: generic entries: (id suffix, title, attributes, aliases)
GENERIC: Tuple[Tuple[str, str, Dict[str, str], Tuple[str, ...]], ...] = (
    ("G01", "Preventive maintenance round", {"action": "service"}, ("scheduled maintenance round",)),
    ("G02", "Electrical fault finding", {"action": "diagnose", "family": "electrical"}, ("electrical troubleshooting",)),
    ("G03", "Mechanical fault finding", {"action": "diagnose", "family": "rotating|transmission|drive"}, ("mechanical troubleshooting",)),
    ("G04", "Machine start-up assistance", {"action": "assist|operate"}, ("support to production at start-up",)),
)


def build_catalogue() -> List[CatalogueEntry]:
    entries: List[CatalogueEntry] = []
    n = 0
    for obj, actions in ALLOWED.items():
        family, office, obj_aliases = OBJECTS[obj]
        for act in actions:
            n += 1
            noun, act_aliases = ACTIONS[act]
            if n % 2:
                title = f"{office[0].upper()}{office[1:]} {noun}"
            else:
                title = f"{noun[0].upper()}{noun[1:]} of {office}"
            aliases = tuple(t.format(o=obj_aliases[0]) for t in act_aliases)
            attrs = {"action": act, "object": obj, "family": family}
            if obj in ("oil", "grease"):
                attrs["object"] = f"{obj}|gearbox" if obj == "oil" else f"{obj}|bearing"
            entries.append(CatalogueEntry(f"T{n:03d}", title, aliases, attrs))
    for suffix, title, attrs, aliases in GENERIC:
        entries.append(CatalogueEntry(f"T{suffix}", title, aliases, attrs, generic=True))
    return entries


# ============================================================================ worker side
_WORKER_PAST: Dict[str, Tuple[str, ...]] = {
    "replace": ("replaced", "changed", "swapped", "renewed", "put in new", "c/o", "repl", "chngd", "fitted new", "replaced"),
    "repair": ("fixed", "repaired", "patched up", "mended", "fixed up"),
    "inspect": ("checked", "inspected", "had a look at", "looked over", "chkd", "inspected"),
    "lubricate": ("greased", "lubed", "oiled", "lubricated"),
    "adjust": ("adjusted", "tensioned", "re-tensioned", "tweaked", "adj", "set up"),
    "align": ("aligned", "lined up", "realigned", "laser aligned"),
    "clean": ("cleaned", "washed", "blew out", "cleaned out", "degreased"),
    "calibrate": ("calibrated", "zeroed", "spanned", "cal'd", "re-calibrated"),
    "tighten": ("tightened", "nipped up", "re-torqued", "torqued"),
    "overhaul": ("overhauled", "rebuilt", "stripped and rebuilt", "reconditioned"),
    "refill": ("topped up", "filled", "added", "topped off"),
    "test": ("tested", "ran up", "function tested", "test ran"),
}
_WORKER_BASE: Dict[str, Tuple[str, ...]] = {
    "replace": ("replace", "change", "swap"),
    "repair": ("fix", "repair"),
    "inspect": ("check", "inspect"),
    "lubricate": ("grease", "lube"),
    "adjust": ("adjust", "tension"),
    "align": ("align", "line up"),
    "clean": ("clean", "wash"),
    "calibrate": ("calibrate", "zero"),
    "tighten": ("tighten", "nip up"),
    "overhaul": ("overhaul", "rebuild"),
    "refill": ("top up", "fill"),
    "test": ("test", "run up"),
}
_WORKER_OBJ: Dict[str, Tuple[str, ...]] = {
    "bearing": ("bearing", "brg", "bearings", "brng", "drive end bearing"),
    "seal": ("mech seal", "seal", "pump seal", "gland"),
    "gasket": ("gasket", "gskt", "flange joint"),
    "belt": ("belt", "belts", "vee belt", "v belts", "drive belt"),
    "chain": ("chain", "chn", "drive chain"),
    "sprocket": ("sprocket", "cog", "sprocket wheel"),
    "pulley": ("pulley", "sheave", "pully"),
    "coupling": ("coupling", "cplg", "spider", "coupler"),
    "motor": ("motor", "mtr", "drive motor", "e motor"),
    "gearbox": ("gearbox", "gbox", "box", "reducer"),
    "pump": ("pump", "pmp", "water pump"),
    "impeller": ("impeller", "impelller", "pump impeller"),
    "valve": ("valve", "vlv", "control valve", "cv"),
    "solenoid": ("solenoid", "sol coil", "coil"),
    "hose": ("hose", "hyd hose", "hydraulic line"),
    "filter": ("filter", "filters", "strainer", "fltr"),
    "nozzle": ("nozzle", "nozzles", "spray jet"),
    "cylinder": ("cylinder", "air ram", "cyl", "pneumatic ram"),
    "sensor": ("sensor", "prox", "prox switch", "sensr"),
    "encoder": ("encoder", "enc", "pulse encoder"),
    "thermocouple": ("thermocouple", "tc", "temp probe"),
    "contactor": ("contactor", "starter", "relay"),
    "cable": ("cable", "power lead", "wiring"),
    "light": ("light", "lamp", "beacon", "globe"),
    "roller": ("roller", "rollers", "idler"),
    "conveyor": ("conveyor", "conv", "belt line"),
    "guard": ("guard", "cover", "mesh guard"),
    "bushing": ("bush", "bushing", "bushes"),
    "oil": ("oil", "gearbox oil", "gear oil"),
    "grease": ("grease", "brg grease"),
}
_MACHINES = ("P-101", "P-204", "line 2", "line 3", "filler", "capper", "labeller", "CV-12", "CV-7",
             "mixer M3", "boiler feed", "chiller", "palletiser", "AHU-4", "press 2")
_TAILS = ("", "", "", " - ok now", " running ok", " as per PM", ", found worn", ", tested ok", " (urgent)")
_OUT_OF_CATALOGUE = (
    "cleaned up workshop", "attended safety meeting", "toolbox talk", "ordered spares for {m}",
    "waited for permit on {m}", "travel to site", "housekeeping in plant room", "trained new apprentice",
    "did paperwork", "painted handrails near {m}", "stocktake of stores", "collected parts from supplier",
)
_OBSERVATIONS = (
    "{o} noisy on {m}", "{o} leaking", "{m} tripped again", "{o} running hot", "{o} worn, monitor",
    "{m} vibration high", "{o} making noise",
)
_NOT_DONE = (
    "{o} to be {p} next shift", "need to {b} {o} on {m}", "{b} {o} tomorrow", "{o} needs {b}ing",
    "{o} requires {b} - parts on order",
)
_VAGUE = {"repair": ("sorted", "attended to", "dealt with"), "inspect": ("went over",), "adjust": ("played with",)}


@dataclass
class SyntheticConfig:
    jobs: int = 320
    seed: int = 2026
    p_multi: float = 0.15
    p_out_of_catalogue: float = 0.05
    p_observation: float = 0.04
    p_not_done: float = 0.04
    p_vague: float = 0.04
    p_typo: float = 0.15
    p_implicit_object: float = 0.06


def _typo(word: str, rng: random.Random) -> str:
    if len(word) < 5 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    kind = rng.choice(("swap", "drop", "double"))
    if kind == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    if kind == "drop":
        return word[:i] + word[i + 1 :]
    return word[:i] + word[i] + word[i:]


def _maybe_typo(text: str, rng: random.Random, p: float) -> Tuple[str, bool]:
    if rng.random() >= p:
        return text, False
    words = text.split(" ")
    idx = [i for i, w in enumerate(words) if len(w) >= 5 and w.isalpha()]
    if not idx:
        return text, False
    i = rng.choice(idx)
    words[i] = _typo(words[i], rng)
    return " ".join(words), True


def _phrase(act: str, obj: str, machine: str, rng: random.Random, implicit: bool = False) -> Tuple[str, Tuple[str, str]]:
    verb = rng.choice(_WORKER_PAST[act])
    noun = "it" if implicit else rng.choice(_WORKER_OBJ[obj])
    pattern = rng.choice(("{v} {o}", "{v} {o} on {m}", "{m} - {v} {o}", "{o} {v}", "{v} the {o}", "{m}: {v} {o}"))
    if implicit or verb in ("fitted new", "put in new"):
        pattern = rng.choice(("{v} {o}", "{m} - {v} {o}", "{v} {o} on {m}"))
    text = pattern.format(v=verb, o=noun, m=machine)
    return text, (verb, noun)


class SyntheticGenerator:
    def __init__(self, config: Optional[SyntheticConfig] = None):
        self.config = config or SyntheticConfig()
        self.catalogue = build_catalogue()
        self.by_pair: Dict[Tuple[str, str], str] = {}
        for e in self.catalogue:
            if not e.generic:
                obj = e.attributes["object"].split("|")[0]
                self.by_pair[(e.attributes["action"], obj)] = e.id

    def _task(self, rng: random.Random) -> Tuple[str, str]:
        obj = rng.choice(sorted(ALLOWED))
        act = rng.choice(ALLOWED[obj])
        return act, obj

    def generate(self) -> Dataset:
        cfg = self.config
        rng = random.Random(cfg.seed)
        requests: List[Request] = []
        for j in range(cfg.jobs):
            group = f"J{j:04d}"
            machine = rng.choice(_MACHINES)
            n_desc = rng.choice((1, 2, 2, 3, 3, 4, 5))
            for d in range(n_desc):
                rid = f"{group}-{d + 1}"
                u = rng.random()
                meta: Dict[str, object] = {"machine": machine}
                labels: Tuple[str, ...]
                c = cfg
                if u < c.p_out_of_catalogue:
                    text = rng.choice(_OUT_OF_CATALOGUE).format(m=machine)
                    labels, meta["kind"] = (), "out_of_catalogue"
                elif u < c.p_out_of_catalogue + c.p_observation:
                    act, obj = self._task(rng)
                    text = rng.choice(_OBSERVATIONS).format(o=rng.choice(_WORKER_OBJ[obj]), m=machine)
                    labels, meta["kind"] = (), "observation"
                elif u < c.p_out_of_catalogue + c.p_observation + c.p_not_done:
                    act, obj = self._task(rng)
                    b = rng.choice(_WORKER_BASE[act])
                    p = rng.choice(_WORKER_PAST[act])
                    text = rng.choice(_NOT_DONE).format(o=rng.choice(_WORKER_OBJ[obj]), m=machine, b=b, p=p)
                    labels, meta["kind"] = (), "not_done"
                elif u < c.p_out_of_catalogue + c.p_observation + c.p_not_done + c.p_vague:
                    act = rng.choice(sorted(_VAGUE))
                    candidates = [o for o, acts in ALLOWED.items() if act in acts]
                    obj = rng.choice(sorted(candidates))
                    verb = rng.choice(_VAGUE[act])
                    text = f"{verb} {rng.choice(_WORKER_OBJ[obj])} on {machine}"
                    labels, meta["kind"] = (self.by_pair[(act, obj)],), "vague"
                elif u < 1 - c.p_multi:
                    act, obj = self._task(rng)
                    implicit = rng.random() < c.p_implicit_object
                    text, used = _phrase(act, obj, machine, rng, implicit)
                    text += rng.choice(_TAILS)
                    labels = (self.by_pair[(act, obj)],)
                    meta["kind"] = "implicit" if implicit else "single"
                    meta["variants"] = list(used)
                else:
                    act1, obj1 = self._task(rng)
                    # second task: same object with another action, or another object
                    if len(ALLOWED[obj1]) > 1 and rng.random() < 0.5:
                        act2 = rng.choice([a for a in ALLOWED[obj1] if a != act1])
                        obj2 = obj1
                        second = rng.choice(_WORKER_PAST[act2])  # object left implicit
                    else:
                        act2, obj2 = self._task(rng)
                        while obj2 == obj1:
                            act2, obj2 = self._task(rng)
                        second, _ = _phrase(act2, obj2, machine, rng)
                    first, _ = _phrase(act1, obj1, machine, rng)
                    text = first + rng.choice((" and ", ", ", " + ", " then ")) + second
                    labels = tuple(dict.fromkeys((self.by_pair[(act1, obj1)], self.by_pair[(act2, obj2)])))
                    meta["kind"] = "multi"
                text, typo = _maybe_typo(text, rng, cfg.p_typo)
                meta["typo"] = typo
                requests.append(Request(rid, text, frozenset(labels), group, meta))
        ds = Dataset(
            name="synthetic",
            catalogue=self.catalogue,
            requests=requests,
            description="Invented maintenance catalogue and technician descriptions (seed %d)." % cfg.seed,
        )
        ds.validate()
        return ds


def generate(seed: int = 2026, jobs: int = 320) -> Dataset:
    return SyntheticGenerator(SyntheticConfig(jobs=jobs, seed=seed)).generate()
