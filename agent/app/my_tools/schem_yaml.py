"""
schem_yaml.py - draw a schemdraw schematic from a YAML netlist.

    python schem_yaml.py circuit.yaml -o circuit.svg
    python schem_yaml.py --list            # every element type you can use
    python schem_yaml.py --pins Opamp      # the pins (anchors) of one type

Or from Python:

    from schem_yaml import render
    render("circuit.yaml", "circuit.svg")

YAML structure
--------------
drawing:                      # optional, passed to Drawing.config()
  unit: 3
  fontsize: 12
layout:                       # optional, for components with no 'at'
  columns: 4                  # grid columns
  spacing: 5                  # grid step in drawing units

components:
  - id: R1                    # unique name
    type: Resistor            # schemdraw element class; other modules
                              # with a prefix: logic.And, dsp.Amp, flow.Box
    pins: [start, end]        # optional. A list of anchor names, or a map
                              # alias -> anchor, e.g. {"1": start, "2": end}.
                              # When given, nets may only use these pins
                              # (by alias or anchor name); 'at' may use any.
    params: {}                # optional, keyword arguments for the class
    at: [0, 0]                # optional: a point, or another pin "U1.out"
    anchor: start             # optional: which of THIS element's anchors
                              # sits at 'at'
    offset: [0, 0]            # optional, added to 'at'
    direction: right          # optional: right | left | up | down | <degrees>
    length: 3                 # optional (two-terminal elements only)
    label: "10k"              # optional: text, or {text, loc, ofst, ...}
    labels: []                # optional: several labels, same form as label
    flip: false               # optional
    reverse: false            # optional
    methods: []               # optional, any other element method:
                              # [{color: blue}, {scale: [0.8]}]

nets:
  - name: VOUT                # unique name
    connect: [R1.end, C1.start, U1.in2]   # pins: <component id>.<pin>
    symbol: Ground            # optional element placed at the first pin
    label: "Vout"             # optional text at the first pin
    shape: "-|"               # optional wire shape: - | -| |- z N c n
    k: 1                      # optional wire shape parameter
"""

from __future__ import annotations

import argparse
import inspect
import sys
from pathlib import Path

import yaml
import schemdraw
import schemdraw.elements as elm

EPS = 1e-6
DIRECTIONS = {"right", "left", "up", "down"}
PIN_SEP = "."
SUBMODULES = ("logic", "dsp", "flow", "elements")
BASE_CLASSES = {"Element", "Element2Term", "ElementDrawing",
                "ElementImage", "ElementCompound", "ElementInterface"}


class SchematicError(ValueError):
    """Raised for anything wrong in the YAML."""


# ---------------------------------------------------------------- element types

def _element_base():
    return elm.Element


def _module(name: str):
    if name == "elements":
        return elm
    import importlib
    try:
        return importlib.import_module(f"schemdraw.{name}")
    except ImportError:
        return None


def list_elements() -> list[str]:
    """Every element type name the YAML 'type' field accepts."""
    base = _element_base()
    names = []
    for modname in SUBMODULES:
        mod = _module(modname)
        if mod is None:
            continue
        prefix = "" if modname == "elements" else f"{modname}."
        for name, obj in vars(mod).items():
            if (inspect.isclass(obj) and issubclass(obj, base)
                    and not name.startswith("_")
                    and name not in BASE_CLASSES):
                names.append(prefix + name)
    return sorted(set(names))


def element_class(type_name: str):
    if PIN_SEP in type_name:
        modname, cls_name = type_name.split(PIN_SEP, 1)
    else:
        modname, cls_name = "elements", type_name
    mod = _module(modname)
    cls = getattr(mod, cls_name, None) if mod else None
    if not (inspect.isclass(cls) and issubclass(cls, _element_base())):
        raise SchematicError(
            f"unknown element type '{type_name}' "
            f"(run with --list to see every type)")
    return cls


def anchors_of(element) -> dict:
    """Absolute anchor positions of an element already added to a drawing."""
    found = dict(getattr(element, "absanchors", {}) or {})
    for name in getattr(element, "anchors", {}) or {}:
        if name not in found:
            found[name] = getattr(element, name)
    return found


def pins_of_type(type_name: str, params: dict | None = None) -> list[str]:
    """The anchor names an element type has, as placed with these params."""
    drawing = schemdraw.Drawing()
    element = element_class(type_name)(**(params or {}))
    drawing.add(element)
    return sorted(anchors_of(element))


# ------------------------------------------------------------------ helpers

def _point(value, where: str) -> tuple[float, float]:
    try:
        x, y = value[0], value[1]
        return float(x), float(y)
    except (TypeError, ValueError, IndexError, KeyError):
        raise SchematicError(f"{where}: expected a point [x, y], got {value!r}")


def _label_args(value, where: str) -> tuple[tuple, dict]:
    if isinstance(value, (str, int, float)):
        return (str(value),), {}
    if isinstance(value, dict) and "text" in value:
        kwargs = dict(value)
        text = kwargs.pop("text")
        if "ofst" in kwargs and isinstance(kwargs["ofst"], list):
            kwargs["ofst"] = tuple(kwargs["ofst"])
        return (str(text),), kwargs
    raise SchematicError(f"{where}: label must be text or {{text: ...}}")


def _split_pin(ref, where: str) -> tuple[str, str]:
    if not isinstance(ref, str) or PIN_SEP not in ref:
        raise SchematicError(
            f"{where}: '{ref}' is not a pin, write it as <component>.<pin>")
    comp, pin = ref.split(PIN_SEP, 1)
    return comp, pin


def _same(a, b) -> bool:
    return abs(a[0] - b[0]) < EPS and abs(a[1] - b[1]) < EPS


# --------------------------------------------------------------- the builder

class _Builder:
    def __init__(self, spec: dict):
        if not isinstance(spec, dict):
            raise SchematicError("the YAML top level must be a mapping")
        self.spec = spec
        self.drawing = schemdraw.Drawing()
        config = spec.get("drawing") or {}
        if config:
            self.drawing.config(**config)
        layout = spec.get("layout") or {}
        self.columns = int(layout.get("columns", 4))
        self.spacing = float(layout.get("spacing", 5))
        self.auto_index = 0
        self.components: dict[str, dict] = {}
        self.placed: dict[str, object] = {}
        self.pin_alias: dict[str, dict[str, str]] = {}

    # -- components

    def read_components(self):
        items = self.spec.get("components")
        if not isinstance(items, list) or not items:
            raise SchematicError("'components' must be a non-empty list")
        for i, comp in enumerate(items):
            where = f"components[{i}]"
            if not isinstance(comp, dict):
                raise SchematicError(f"{where}: must be a mapping")
            cid = comp.get("id")
            if not cid or not isinstance(cid, str) or PIN_SEP in cid:
                raise SchematicError(
                    f"{where}: needs an 'id' (text without '{PIN_SEP}')")
            if cid in self.components:
                raise SchematicError(f"{where}: duplicate id '{cid}'")
            if "type" not in comp:
                raise SchematicError(f"{cid}: needs a 'type'")
            element_class(comp["type"])   # fail early on unknown types
            self.components[cid] = comp

    def placement_order(self) -> list[str]:
        """Components whose 'at' is another pin come after that component."""
        order, state = [], {}

        def visit(cid, chain):
            if state.get(cid) == "done":
                return
            if state.get(cid) == "busy":
                raise SchematicError(
                    "placement loop: " + " -> ".join(chain + [cid]))
            state[cid] = "busy"
            at = self.components[cid].get("at")
            if isinstance(at, str):
                ref, _ = _split_pin(at, f"{cid}.at")
                if ref not in self.components:
                    raise SchematicError(
                        f"{cid}.at: unknown component '{ref}'")
                visit(ref, chain + [cid])
            state[cid] = "done"
            order.append(cid)

        for cid in self.components:
            visit(cid, [])
        return order

    def place_all(self):
        for cid in self.placement_order():
            self.place(cid, self.components[cid])

    def place(self, cid: str, comp: dict):
        params = comp.get("params") or {}
        if not isinstance(params, dict):
            raise SchematicError(f"{cid}.params: must be a mapping")
        try:
            element = element_class(comp["type"])(**params)
        except TypeError as exc:
            raise SchematicError(f"{cid}.params: {exc}")

        # where it goes
        at = comp.get("at")
        if isinstance(at, str):
            point = self.pin_point(at, f"{cid}.at", strict=False)
        elif at is not None:
            point = _point(at, f"{cid}.at")
        else:
            point = self.next_grid_point()
        if "offset" in comp:
            dx, dy = _point(comp["offset"], f"{cid}.offset")
            point = (point[0] + dx, point[1] + dy)
        element.at(point)

        if "anchor" in comp:
            element.anchor(comp["anchor"])

        direction = comp.get("direction")
        if direction is not None:
            if isinstance(direction, (int, float)):
                element.theta(float(direction))
            elif direction in DIRECTIONS:
                getattr(element, direction)()
            else:
                raise SchematicError(
                    f"{cid}.direction: use right/left/up/down or degrees")

        if "length" in comp:
            if not hasattr(element, "length"):
                raise SchematicError(f"{cid}.length: this type has no length")
            element.length(float(comp["length"]))

        labels = list(comp.get("labels") or [])
        if "label" in comp:
            labels.insert(0, comp["label"])
        for n, lab in enumerate(labels):
            args, kwargs = _label_args(lab, f"{cid}.labels[{n}]")
            element.label(*args, **kwargs)

        if comp.get("flip"):
            element.flip()
        if comp.get("reverse"):
            element.reverse()

        for n, call in enumerate(comp.get("methods") or []):
            self.call_method(element, call, f"{cid}.methods[{n}]")

        self.drawing.add(element)
        self.placed[cid] = element
        self.check_pins(cid, comp, element)

    def call_method(self, element, call, where: str):
        if not isinstance(call, dict) or len(call) != 1:
            raise SchematicError(f"{where}: write one method as {{name: args}}")
        (name, args), = call.items()
        if name.startswith("_") or not callable(getattr(element, name, None)):
            raise SchematicError(f"{where}: element has no method '{name}'")
        if args is None:
            getattr(element, name)()
        elif isinstance(args, dict):
            getattr(element, name)(**args)
        elif isinstance(args, list):
            getattr(element, name)(*args)
        else:
            getattr(element, name)(args)

    def next_grid_point(self) -> tuple[float, float]:
        row, col = divmod(self.auto_index, self.columns)
        self.auto_index += 1
        return col * self.spacing, -row * self.spacing

    # -- pins

    def check_pins(self, cid: str, comp: dict, element):
        real = set(anchors_of(element))
        pins = comp.get("pins")
        if pins is None:
            self.pin_alias[cid] = {name: name for name in real}
            return
        if isinstance(pins, list):
            alias = {str(p): str(p) for p in pins}
        elif isinstance(pins, dict):
            alias = {str(k): str(v) for k, v in pins.items()}
        else:
            raise SchematicError(f"{cid}.pins: must be a list or a mapping")
        missing = sorted(set(alias.values()) - real)
        if missing:
            raise SchematicError(
                f"{cid} ({comp['type']}) has no pin(s) {missing}; "
                f"its pins are {sorted(real)}")
        self.pin_alias[cid] = alias

    def pin_point(self, ref, where: str, strict: bool = True):
        """Position of '<component>.<pin>'. A pin may be an alias from
        'pins' or the anchor name it stands for. With strict=False (used
        for 'at'), any anchor of the element is accepted."""
        cid, pin = _split_pin(ref, where)
        if cid not in self.placed:
            raise SchematicError(f"{where}: unknown component '{cid}'")
        alias = self.pin_alias[cid]
        real = anchors_of(self.placed[cid])
        if pin in alias:
            anchor = alias[pin]
        elif pin in alias.values() or (not strict and pin in real):
            anchor = pin
        else:
            raise SchematicError(
                f"{where}: {cid} has no pin '{pin}' "
                f"(declared: {sorted(alias)})")
        return _point(real[anchor], where)

    # -- nets

    def wire_nets(self):
        nets = self.spec.get("nets") or []
        if not isinstance(nets, list):
            raise SchematicError("'nets' must be a list")
        names, used = set(), {}
        for i, net in enumerate(nets):
            where = f"nets[{i}]"
            if not isinstance(net, dict):
                raise SchematicError(f"{where}: must be a mapping")
            name = net.get("name", where)
            if name in names:
                raise SchematicError(f"{where}: duplicate net name '{name}'")
            names.add(name)
            refs = net.get("connect") or []
            if not isinstance(refs, list) or not refs:
                raise SchematicError(f"net {name}: 'connect' needs pins")
            for ref in refs:
                if ref in used:
                    raise SchematicError(
                        f"pin {ref} is in net {used[ref]} and net {name}")
                used[ref] = name
            points = [self.pin_point(r, f"net {name}") for r in refs]
            if len(refs) == 1 and "symbol" not in net and "label" not in net:
                raise SchematicError(
                    f"net {name}: one pin and no symbol or label "
                    "connects nothing")
            self.wire(points, net, name)

    def wire(self, points, net: dict, name: str):
        # one chain through the pins, left to right then top to bottom
        chain = sorted(points, key=lambda p: (p[0], -p[1]))
        shape = net.get("shape", "-|")
        ends = []
        for a in range(len(chain) - 1):
            p, q = chain[a], chain[a + 1]
            if _same(p, q):
                continue
            wire = elm.Wire(shape, k=net["k"]) if "k" in net else elm.Wire(shape)
            self.drawing.add(wire.at(p).to(q))
            ends += [p, q]
        # a dot wherever three or more conductors meet (pins + wire ends)
        spots = []
        for p in chain:
            if not any(_same(p, s) for s in spots):
                spots.append(p)
        for s in spots:
            count = (sum(_same(s, p) for p in chain)
                     + sum(_same(s, e) for e in ends))
            if count >= 3:
                self.drawing.add(elm.Dot().at(s))

        first = _point(points[0], name)
        if "symbol" in net:
            self.drawing.add(element_class(net["symbol"])().at(first))
        if "label" in net:
            args, kwargs = _label_args(net["label"], f"net {name}.label")
            self.drawing.add(elm.Dot(open=True).at(first).label(*args, **kwargs))


# --------------------------------------------------------------------- API

def load(source) -> dict:
    """YAML text, a path, or an already-parsed dict."""
    if isinstance(source, dict):
        return source
    text = str(source)
    path = Path(text)
    if "\n" not in text and path.suffix in {".yaml", ".yml"}:
        text = path.read_text(encoding="utf-8")
    return yaml.safe_load(text)


def build(source) -> "schemdraw.Drawing":
    """Build the drawing from YAML without saving it."""
    builder = _Builder(load(source))
    builder.read_components()
    builder.place_all()
    builder.wire_nets()
    return builder.drawing


def render(source, out: str | None = None) -> "schemdraw.Drawing":
    """Build the drawing and, if 'out' is given, save it (.svg, .png, .pdf)."""
    drawing = build(source)
    if out:
        drawing.save(out)
    return drawing


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("yaml", nargs="?", help="circuit YAML file")
    parser.add_argument("-o", "--out", default=None,
                        help="output file (.svg, .png, .pdf)")
    parser.add_argument("--list", action="store_true",
                        help="list every element type")
    parser.add_argument("--pins", metavar="TYPE",
                        help="list the pins (anchors) of one element type")
    args = parser.parse_args(argv)

    if args.list:
        print("\n".join(list_elements()))
        return 0
    if args.pins:
        print("\n".join(pins_of_type(args.pins)))
        return 0
    if not args.yaml:
        parser.error("give a YAML file, --list or --pins TYPE")
    out = args.out or str(Path(args.yaml).with_suffix(".svg"))
    try:
        render(args.yaml, out)
    except SchematicError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
