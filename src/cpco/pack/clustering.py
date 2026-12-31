"""Discover reusable circuit modules using connectivity and PCB placement."""

import math
import re
from collections import defaultdict
from collections.abc import Iterable
from itertools import combinations

from cpco.engines.geometry import bbox_intersects, component_local_bbox, component_world_bbox
from cpco.eprj3.geometry import bbox_from_points
from cpco.ir import (
    BBox2D, BoardIR, ComponentInstance, ComponentKeepout, ConstraintContract, DecouplingConstraint,
    DiffPairConstraint, LayerPolicyConstraint, ModuleGroupConstraint, NetClassConstraint,
    NeckDownPolicy, PadInstance, SpatialLockConstraint, WidthProfile,
)

from .models import BomItem, ModuleCandidate, PackPort, PortDirection, PortRole

_GROUND = re.compile(r"(?:^|[^A-Z0-9])(?:[ADP]?GND|VSS)(?:$|[^A-Z0-9])", re.I)
_POWER = re.compile(
    r"(?:^|[^A-Z0-9])(?:VCC|VDD(?:IO|A|D)?|VBUS|VBAT|VREF|VIN|VOUT|VEE|VIO|VSYS|VSUPPLY|"
    r"PWR|POWER|SUPPLY|\d+V\d*|V\d+)(?:$|[^A-Z0-9])", re.I,
)
_SPI = re.compile(r"(?:^|_)SPI\d*(?:_|$)|(?:^|_)(?:MISO|MOSI|SCLK)(?:_|$)", re.I)
_I2C = re.compile(r"(?:^|_)I2C\d*(?:_|$)|(?:^|_)(?:SDA|SCL)\d*(?:_|$)", re.I)
_USB_DIFF = re.compile(r"(?:^|_)USB\d*_?D(?:P|M|\+|-)(?:_|$)", re.I)
_UART = re.compile(r"UART|USART|(?:^|_)(?:TX|RX)\d*(?:_|$)", re.I)
_RESET = re.compile(r"(?:^|_)(?:NRST|RST|RESET|RESETN)(?:_|$)", re.I)
_DEBUG = re.compile(r"SWDIO|SWCLK|JTAG|(?:^|_)(?:TCK|TMS|TDI|TDO)(?:_|$)", re.I)
_ANALOG = re.compile(r"(?:^|_)(?:ADC|DAC|AIN|AOUT|ANALOG)\d*(?:_|$)", re.I)
_CLOCK = re.compile(r"(?:^|_)(?:CLK|CLOCK|OSC|XTAL)\d*(?:_|$)", re.I)
_CONTROL = re.compile(r"(?:^|_)(?:CS|INT|DRDY|EN|ENABLE|PWM)\d*(?:_|$)", re.I)
_INPUT_RAIL = re.compile(r"(?:^|_)(?:VIN|VBUS|VBAT|IN|INPUT)(?:_|$)", re.I)
_OUTPUT_RAIL = re.compile(r"(?:^|_)(?:VOUT|OUT|OUTPUT)(?:_|$)", re.I)
_REGULATOR = re.compile(
    r"LDO|\bTPS\d|AMS1117|ME6211|RT9013|MP1584|SY80|LM2596|LM1117|"
    r"XC6206|AP2112|DCDC|DC-DC|BUCK|BOOST|\bREG(?:ULATOR)?\b", re.I,
)
_BRIDGE = re.compile(r"CH340|CH343|CP210|FT232|PL2303|USB.*(?:UART|USART)|(?:UART|USART).*USB", re.I)
_ESD = re.compile(r"ESD|USBLC|SRV05|TVS", re.I)
_SENSOR = re.compile(r"LSM6|MPU|ICM|BMI|IMU|BMP|BME|MMC|QMC|HMC|BNO|ADXL|INA\d|SHT|TMP|MAG|BARO|GYRO|ACCEL", re.I)
_SENSITIVE_SENSOR = re.compile(
    r"BMP\d|BME\d|LPS\d|MS56|SPL06|DPS3\d|BARO|PRESSURE|ALTIMETER|"
    r"MMC\d|QMC\d|HMC\d|AK099|IST83|BMM\d|LIS3MDL|RM3100|MAGNETO|MAGNETIC SENSOR|\bMAG(?:NET)?\b", re.I,
)
_SENSOR_SIGNAL = re.compile(r"\b(?:BARO|MAG)_(?:INT|DRDY|CS|RST)\b", re.I)
_MCU = re.compile(r"STM32|GD32|ESP32|RP2040|ATMEGA|NRF|CH32|MSP430|\bPIC\d|\bLPC\d|\bMCU\b", re.I)

_PASSIVES = {"CAPACITOR", "RESISTOR", "INDUCTOR", "DIODE", "LED"}
_USB_ROLES = {"USB_CONNECTOR", "ESD", "USB_BRIDGE"}
_DECOUPLING_TARGETS = {
    "MCU", "IC", "SENSOR", "USB_BRIDGE", "POWER_REGULATOR", "ESD", "OSCILLATOR", "TRANSISTOR",
}
_CONNECTORS = {"CONNECTOR", "USB_CONNECTOR"}


def is_ground_net(net: str) -> bool:
    return bool(_GROUND.search(net))


def is_power_net(net: str) -> bool:
    return bool(_POWER.search(net)) and not is_ground_net(net)


def _nets(component: ComponentInstance) -> set[str]:
    return {pad.net for pad in component.pads if pad.net}


def classify_component(comp: ComponentInstance) -> str:
    """Infer a circuit role from the reference, library metadata, and pinout."""
    prefix = re.match(r"[A-Z]+", comp.designator.upper())
    prefix = prefix[0] if prefix else ""
    label = " ".join((comp.device_title, comp.value, comp.package))
    nets = _nets(comp)
    if prefix in {"R", "RN", "RT"}:
        return "RESISTOR"
    if prefix in {"C", "CP"}:
        return "CAPACITOR"
    if prefix in {"L", "FB"}:
        return "INDUCTOR"
    if prefix == "LED" or (prefix == "D" and re.search(r"\bLED(?:\d|\b|_)", label, re.I)):
        return "LED"
    if (prefix in {"ESD", "TVS"} or _ESD.search(label)
            or (prefix == "D" and any(_USB_DIFF.search(net) for net in nets))):
        return "ESD"
    if prefix == "D":
        return "DIODE"
    if prefix == "Q" or re.search(r"MOSFET|TRANSISTOR", label, re.I):
        return "TRANSISTOR"
    if prefix in {"SW", "K"} or re.search(r"TACT(?:ILE)? SWITCH|\bBUTTON\b|\bSW-(?:SMD|TH)", label, re.I):
        return "SWITCH"
    if prefix in {"OSC", "Y", "X", "XTAL"} or re.search(r"\bOSC(?:ILLATOR\b|-(?:SMD|TH))", label, re.I):
        return "OSCILLATOR"
    if _BRIDGE.search(label):
        return "USB_BRIDGE"
    if prefix == "USB" or re.search(r"TYPE[- ]?C|USB[- ]?[ABC]\b|MICRO[- ]?USB", label, re.I):
        return "USB_CONNECTOR"
    if prefix in {"J", "JP", "CN", "H", "P", "CON"} or re.search(r"HEADER|CONNECTOR|\bJACK\b|\bHDR[-_]", label, re.I):
        return "CONNECTOR"
    if _REGULATOR.search(label):
        return "POWER_REGULATOR"
    if _SENSOR.search(label) or _SENSITIVE_SENSOR.search(label):
        return "SENSOR"
    if _MCU.search(label) or (prefix in {"U", "IC"} and len(comp.pads) >= 20):
        return "MCU"
    if (prefix in {"U", "IC"} and 3 <= len(comp.pads) <= 8
            and sum(is_power_net(net) for net in nets) >= 2
            and any(is_ground_net(net) for net in nets)):
        return "POWER_REGULATOR"
    return "IC"


_CRYSTAL_LABEL = re.compile(
    r"CRYSTAL|XTAL|RESONATOR|OSCILLATOR|(?:^|[^A-Z])OSC(?![A-Z])|晶振|谐振器|\d+(?:\.\d+)?\s*[MK]HZ", re.I,
)
_OSCILLATOR_NET = re.compile(r"(?:^|[^A-Z])(?:OSC|XTAL|HSE|LSE|CLK[_-]?(?:IN|OUT))", re.I)


def _needs_clock_keepout(part: ComponentInstance, role: str) -> bool:
    """Exclude loading and termination parts even when connected to clock nets."""
    if role not in {"OSCILLATOR", "IC"} or not 2 <= len(part.pads) <= 6:
        return False
    label = " ".join((part.device_title, part.value, part.package))
    if re.search(r"RESISTOR|CAPACITOR|CONNECTOR|HEADER", label, re.I):
        return False
    if _CRYSTAL_LABEL.search(label):
        return True
    # Unrecognized parts also fall back to IC in classify_component.
    return (len(part.pads) <= 4 and not re.match(r"(?:U|IC)\d", part.designator, re.I)
            and any(_OSCILLATOR_NET.search(net) for net in _nets(part)))


def _needs_via_keepout(part: ComponentInstance, role: str) -> bool:
    """Identify pressure and magnetic sensors, excluding shared-net peripherals."""
    if role not in {"SENSOR", "IC"} or len(part.pads) < 4:
        return False
    label = " ".join((part.device_title, part.value, part.package))
    if _MCU.search(label) or re.search(r"RESISTOR|CAPACITOR|INDUCTOR|CONNECTOR|HEADER|PASSIVE", label, re.I):
        return False
    return bool(_SENSITIVE_SENSOR.search(label) or any(_SENSOR_SIGNAL.search(n) for n in _nets(part)))


def _via_intersects_body(part: ComponentInstance, board: BoardIR) -> bool:
    """Test the full via land against the projected courtyard, including corner clips."""
    bounds = component_local_bbox(part)
    xs, ys = zip(*(_world_xy(part, x, y)
                   for x in (bounds.min_x_mm, bounds.max_x_mm)
                   for y in (bounds.min_y_mm, bounds.max_y_mm)))
    left, right, bottom, top = min(xs), max(xs), min(ys), max(ys)
    return any(math.hypot(max(left - v.x_mm, v.x_mm - right, 0),
                          max(bottom - v.y_mm, v.y_mm - top, 0)) <= v.diameter_mm / 2
               for v in board.vias)


def _distance(a: ComponentInstance, b: ComponentInstance) -> float:
    return math.hypot(a.x_mm - b.x_mm, a.y_mm - b.y_mm)


def _same_group(a: ComponentInstance, b: ComponentInstance) -> bool:
    return a.group_id not in {"", "0"} and a.group_id == b.group_id


def _world_xy(component: ComponentInstance, x: float, y: float) -> tuple[float, float]:
    if component.layer == "BOTTOM":
        x = -x
    angle = math.radians(component.angle_deg)
    cos_a, sin_a = math.cos(angle), math.sin(angle)
    return component.x_mm + x * cos_a - y * sin_a, component.y_mm + x * sin_a + y * cos_a


def relative_pose(component: ComponentInstance, anchor: ComponentInstance) -> tuple[float, float, float]:
    """Return the placement template offset in the board's coordinate frame."""
    return component.x_mm - anchor.x_mm, component.y_mm - anchor.y_mm, (component.angle_deg - anchor.angle_deg) % 360


def make_decoupling(
    cap: ComponentInstance, target: ComponentInstance, net: str, *, unplaced: bool = False,
) -> DecouplingConstraint:
    cap_points = [_world_xy(cap, pad.rel_x_mm, pad.rel_y_mm) for pad in cap.pads if pad.net == net]
    if not cap_points:
        cap_points = [(cap.x_mm, cap.y_mm)]
    distance, pin = min((
        (min(math.dist(point, _world_xy(target, pad.rel_x_mm, pad.rel_y_mm)) for point in cap_points),
         pad.pad_number)
        for pad in target.pads if pad.net == net
    ), default=(_distance(cap, target), ""))
    return DecouplingConstraint(
        cap_ref=cap.designator, target_ic=target.designator, target_pin=pin, power_net=net,
        max_dist_mm=2.5 if unplaced else round(max(2.5, min(6.0, distance + 0.5)), 2),
    )


def _power_outputs(nets: Iterable[str]) -> set[str]:
    powers = {net for net in nets if is_power_net(net)}
    explicit = {net for net in powers if _OUTPUT_RAIL.search(net)}
    return explicit or (powers - {net for net in powers if _INPUT_RAIL.search(net)})


def _pad_corridor_mm(pad: PadInstance, pads: list[PadInstance]) -> float:
    """Minimum centered span between foreign lands in the component's local axes."""
    span = math.inf
    for other in pads:
        if other.net == pad.net or (pad.layer_id != other.layer_id and 11 not in (pad.layer_id, other.layer_id)):
            continue
        dx = abs(other.rel_x_mm - pad.rel_x_mm) - other.width_mm / 2
        dy = abs(other.rel_y_mm - pad.rel_y_mm) - other.height_mm / 2
        # Mirror the nearest edge for centered entry, including one-sided rows.
        if dy <= pad.height_mm / 2:
            span = min(span, 2 * dx)
        if dx <= pad.width_mm / 2:
            span = min(span, 2 * dy)
    return max(0.0, span)


def _power_rule(board: BoardIR, nets: set[str]) -> NetClassConstraint:
    floor, clearance = board.default_track_width_mm, board.default_clearance_mm
    # Aim for twice the default without excluding existing rule-compliant trunks.
    evidence = (t.width_mm for t in board.tracks if t.net in nets and t.width_mm >= floor)
    nominal = min(2 * floor, min(evidence, default=math.inf))
    tight = any(
        min(p.width_mm, p.height_mm) < nominal
        or _pad_corridor_mm(p, comp.pads) < nominal + 2 * clearance
        for comp in board.components for p in comp.pads if p.net in nets
    )
    profile = WidthProfile(
        nominal_width_mm=nominal,
        neck_down=NeckDownPolicy(min_width_mm=floor, min_clearance_mm=clearance, max_length_mm=1.25),
    ) if tight else None
    return NetClassConstraint(name="power", nets=sorted(nets), width_mm=nominal,
                              clearance_mm=clearance, width_profile=profile)


class _Connectivity:
    def __init__(self, board: BoardIR):
        self.board = board
        self.use_schematic_coords = False
        self.parts = {part.designator: part for part in board.components}
        self.roles = {ref: classify_component(part) for ref, part in self.parts.items()}
        self.nets = {ref: _nets(part) for ref, part in self.parts.items()}
        self.users: dict[str, set[str]] = defaultdict(set)
        for ref, nets in self.nets.items():
            for net in nets:
                self.users[net].add(ref)
        self.diff: dict[str, PortRole] = {
            net: role for pair in board.diff_pairs
            for net, role in ((pair.positive_net, "diff_pair_p"), (pair.negative_net, "diff_pair_n"))
        }
        self.buses = {net for net, users in self.users.items()
                      if not net.startswith("$") and not is_power_net(net) and not is_ground_net(net)
                      and net not in self.diff and not _USB_DIFF.search(net)
                      and sum(self.roles[ref] not in _PASSIVES for ref in users) >= 4}
        threshold = max(4, math.ceil(len(self.parts) * .25))
        self.rails = {net for net, users in self.users.items() if is_power_net(net) or (
            len(users) >= threshold and net not in self.diff and not net.startswith("$")
            and not any(pattern.search(net) for pattern in (
                _GROUND, _SPI, _I2C, _USB_DIFF, _UART, _RESET, _DEBUG, _ANALOG, _CLOCK, _CONTROL,
            ))
        )}
        self.grounds = {net for net in self.users if is_ground_net(net)}
        # The orchestrator merges classes by name, so all modules need identical rules.
        self.power_rule = _power_rule(board, self.rails | self.grounds)
        self.private = self.users.keys() - self.rails - self.grounds - self.buses

    def nearest(self, ref: str, candidates: Iterable[str]) -> str | None:
        part = self.parts[ref]

        def rank(other: str):
            candidate = self.parts[other]
            if (self.use_schematic_coords and part.sch_sheet and part.sch_sheet == candidate.sch_sheet
                    and part.sch_x is not None and part.sch_y is not None
                    and candidate.sch_x is not None and candidate.sch_y is not None):
                distance = math.hypot(part.sch_x - candidate.sch_x, part.sch_y - candidate.sch_y)
                if math.isfinite(distance):
                    return (0, distance, other)
            return (1 if _same_group(part, candidate) else 2, _distance(part, candidate), other)

        return min(candidates, key=rank, default=None)

    def decoupling_rail(self, ref: str) -> str | None:
        nets = self.nets[ref]
        if (self.roles[ref] == "CAPACITOR" and len(self.parts[ref].pads) == len(nets) == 2
                and nets & self.grounds):
            return next(iter(nets & self.rails), None)
        return None

    def connected_groups(self, refs: set[str], nets: set[str]) -> Iterable[set[str]]:
        remaining = set(refs)
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            group = {first}
            pending = [first]
            while pending:
                ref = pending.pop()
                neighbors = {other for net in self.nets[ref] & nets for other in self.users[net]} & remaining
                group.update(neighbors)
                remaining.difference_update(neighbors)
                pending.extend(neighbors)
            yield group


def _seed_groups(links: _Connectivity) -> dict[str, str]:
    roles = links.roles
    usb = {ref for ref, role in roles.items() if role in _USB_ROLES}
    usb_nets = set(links.diff) | {net for net in links.users if _USB_DIFF.search(net)}
    usb_rank = {"USB_CONNECTOR": 0, "USB_BRIDGE": 1, "ESD": 2}
    owners = {}
    for group in links.connected_groups(usb, usb_nets):
        anchor = min(group, key=lambda ref: (usb_rank[roles[ref]], ref))
        owners.update(dict.fromkeys(group, anchor))
    mcu_refs = {ref for ref, role in roles.items() if role == "MCU"}
    peripheral_nets = {
        "OSCILLATOR": links.users.keys() - links.rails - links.grounds,
        "SWITCH": {net for net in links.users if _RESET.search(net)},
        "CONNECTOR": {net for net in links.users if _DEBUG.search(net)},
    }
    for ref, role in roles.items():
        if role in peripheral_nets:
            nets = links.nets[ref] & peripheral_nets[role]
            matches = {mcu for mcu in mcu_refs if nets & links.nets[mcu]}
            if anchor := links.nearest(ref, matches):
                owners[ref] = anchor
        if role not in _PASSIVES:
            owners.setdefault(ref, ref)
    return owners


def _absorb_passives(links: _Connectivity, owners: dict[str, str]) -> None:
    # A power indicator and series resistor belong to the regulator supplying them.
    regulators = {ref: _power_outputs(links.nets[ref]) for ref, role in links.roles.items()
                  if role == "POWER_REGULATOR"}
    for led, role in links.roles.items():
        if role != "LED" or not links.nets[led] & links.grounds:
            continue
        for net in sorted(links.nets[led] & links.private):
            if len(links.users[net]) != 2:
                continue
            resistor, = links.users[net] - {led}
            if links.roles[resistor] != "RESISTOR" or resistor in owners:
                continue
            candidates = {reg for reg, outputs in regulators.items() if links.nets[resistor] & outputs}
            grouped = {reg for reg in candidates if _same_group(links.parts[resistor], links.parts[reg])
                       or _same_group(links.parts[led], links.parts[reg])}
            if reg := links.nearest(led, grouped or candidates):
                owners[led] = owners[resistor] = reg
                break

    # Pull-ups on shared I2C nets are assigned without crossing other bus signals.
    for ref in sorted(links.parts.keys() - owners.keys()):
        rails = links.nets[ref] & links.rails
        bus = {net for net in links.nets[ref] if _I2C.search(net)}
        if links.roles[ref] != "RESISTOR" or not rails or not bus:
            continue
        attached = {other for net in bus for other in links.users[net] if other in owners
                    and links.roles[other] in {"MCU", "SENSOR", "IC", "CONNECTOR"}}
        candidates = {other for other in attached if links.nets[other] & rails} or attached
        if target := links.nearest(ref, candidates):
            owners[ref] = owners[target]

    # Grow private subcircuits outward from their seeds, one connection at a time.
    decouplers = {ref: net for ref in links.parts.keys() - owners.keys() if (net := links.decoupling_rail(ref))}
    while unassigned := links.parts.keys() - owners.keys() - decouplers.keys():
        added = {}
        for ref in sorted(unassigned):
            nets = links.nets[ref] & links.private
            attached = {other for net in nets for other in links.users[net] if other in owners}
            drivers = {other for other in attached if links.roles[other] == "TRANSISTOR"
                       and any(_CONTROL.search(net) for net in links.nets[other] & nets)}
            if target := links.nearest(ref, drivers or attached):
                added[ref] = owners[target]
        if not added:
            break
        owners.update(added)

    # An already assigned member on the rail can identify the source PCB group.
    for ref, net in sorted(decouplers.items()):
        rail_members = links.users[net] & owners.keys()
        same_groups = {owners[other] for other in rail_members
                       if links.roles[other] != "CAPACITOR" and _same_group(links.parts[ref], links.parts[other])}
        active = {other for other in rail_members if links.roles[other] in _DECOUPLING_TARGETS}
        preferred = {other for other in active if owners[other] in same_groups}
        candidates = active if links.use_schematic_coords else preferred or active
        if target := links.nearest(ref, candidates):
            owners[ref] = owners[target]

    for group in links.connected_groups(links.parts.keys() - owners.keys(), links.private):
        owners.update(dict.fromkeys(group, min(group)))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _module_identity(links: _Connectivity, anchor: str, members: set[str]) -> tuple[str, str, str]:
    part = links.parts[anchor]
    role = links.roles[anchor]
    model = (part.device_title or part.value or part.package).split("_")[0]
    model_slug = _slug(model)
    if role in _USB_ROLES:
        bridge = next((links.parts[ref] for ref in sorted(members) if links.roles[ref] == "USB_BRIDGE"), None)
        if bridge is not None:
            model = bridge.device_title or bridge.value or bridge.designator
            return "usb-uart-" + _slug(model), "interface", f"USB-to-UART · {model}"
        return "usb-interface", "interface", "USB interface"
    if role == "POWER_REGULATOR":
        label = f"{part.device_title} {part.value}"
        switcher = re.search(r"DCDC|DC-DC|BUCK|BOOST|MP1584|SY80|LM2596", label, re.I)
        kind = "switching" if switcher else "ldo"
        return f"power-{kind}-{model_slug}".rstrip("-"), "power", f"{kind.upper()} power supply · {model or anchor}"
    if role in _PASSIVES:
        name = "Passive network" if len(members) > 1 else role.capitalize()
        return _slug(name), "passive", f"{name} · {anchor}"
    kind, category, title = {
        "MCU": ("mcu", "mcu", "MCU core"),
        "SENSOR": ("sensor", "sensor", "Sensor"),
        "TRANSISTOR": ("driver", "driver", "Transistor driver"),
        "CONNECTOR": ("connector", "interface", "Connector"),
        "SWITCH": ("switch", "peripheral", "Switch"),
        "OSCILLATOR": ("oscillator", "peripheral", "Oscillator"),
        "IC": ("ic", "peripheral", "Integrated circuit"),
    }[role]
    return f"{kind}-{model_slug}".rstrip("-"), category, f"{title} · {model or anchor}"


def _port(links: _Connectivity, net: str, refs: set[str], outputs: set[str]) -> PackPort:
    direction: PortDirection = "bidi"
    role: PortRole
    if net in links.grounds:
        role, direction = "ground", "power"
    elif net in links.rails:
        role, direction = ("power_out" if net in outputs else "power_in"), "power"
    elif net in links.diff:
        role = links.diff[net]
    elif _USB_DIFF.search(net):
        role = "diff_pair_p" if re.search(r"D(?:P|\+)(?:_|$)", net, re.I) else "diff_pair_n"
    elif _SPI.search(net):
        role = "bus_spi"
    elif _I2C.search(net):
        role = "bus_i2c"
    elif _UART.search(net):
        role = "uart"
    elif _ANALOG.search(net):
        role = "analog"
    elif _CLOCK.search(net):
        role = "clock"
    elif _CONTROL.search(net) or _RESET.search(net) or _DEBUG.search(net):
        role = "control"
    else:
        role = "signal"
    return PackPort(net=net, role=role, direction=direction, connected_members=sorted(refs))


def _bounds(parts: Iterable[ComponentInstance]) -> BBox2D | None:
    points = []
    for part in parts:
        if box := part.courtyard_bbox:
            points.extend(_world_xy(part, x, y) for x in (box.min_x_mm, box.max_x_mm)
                          for y in (box.min_y_mm, box.max_y_mm))
        else:
            points.append((part.x_mm, part.y_mm))
    return bbox_from_points(points)


def mating_axis(part: ComponentInstance) -> tuple[int, int] | None:
    """Local opening points away from the contact row. Ignore shell tabs when possible."""
    body = part.courtyard_bbox
    if not body or not part.pads:
        return None
    contacts = [p for p in part.pads if p.layer_id in (1, 2) and not getattr(p, "is_through_hole", False)]
    contacts = contacts or part.pads
    offsets = []
    for axis in ("x", "y"):
        lo, hi = (getattr(body, f"{end}_{axis}_mm") for end in ("min", "max"))
        row = sum(getattr(p, f"rel_{axis}_mm") for p in contacts) / len(contacts)
        offsets.append(((lo + hi) / 2 - row) / max(hi - lo, 1e-6))
    # Symmetric headers and top-actuated switches do not identify a lateral mouth.
    index = max(range(2), key=lambda i: abs(offsets[i]))
    if abs(offsets[index]) < .10:
        return None
    direction = 1 if offsets[index] > 0 else -1
    return (direction, 0) if index == 0 else (0, direction)


def _edge_lock(part: ComponentInstance, bounds: BBox2D, *, unplaced: bool = False) -> SpatialLockConstraint | None:
    x, y = part.x_mm, part.y_mm
    nearest_x = min(max(x, bounds.min_x_mm), bounds.max_x_mm)
    nearest_y = min(max(y, bounds.min_y_mm), bounds.max_y_mm)
    edge, distance = min([
        ("LEFT", math.hypot(x - bounds.min_x_mm, y - nearest_y)),
        ("RIGHT", math.hypot(x - bounds.max_x_mm, y - nearest_y)),
        ("TOP", math.hypot(x - nearest_x, y - bounds.max_y_mm)),
        ("BOTTOM", math.hypot(x - nearest_x, y - bounds.min_y_mm)),
    ], key=lambda entry: entry[1])
    body = part.courtyard_bbox
    xs, ys = zip(*(_world_xy(part, u, v) for u in (body.min_x_mm, body.max_x_mm)
                   for v in (body.min_y_mm, body.max_y_mm))) if body else ([x], [y])
    gaps = {"LEFT": min(xs) - bounds.min_x_mm, "RIGHT": bounds.max_x_mm - max(xs),
            "BOTTOM": min(ys) - bounds.min_y_mm, "TOP": bounds.max_y_mm - max(ys)}
    axis = mating_axis(part)
    # A grid import gives no evidence of a symmetric part's intended edge,
    # nor of deliberate overhang. Only infer a directional mating face.
    if unplaced and not axis:
        return None
    if axis:
        edge = min(gaps, key=gaps.get)
        distance = gaps[edge]
    if unplaced or distance <= 6.0:
        depth = 0.
        if axis:
            depth = body.max_x_mm - body.min_x_mm if axis[0] else body.max_y_mm - body.min_y_mm
        return SpatialLockConstraint(comp_ref=part.designator, lock_type="board_edge", edge=edge,
                                     facing="OUTWARD", mating_clearance_mm=depth,
                                     allow_courtyard_overhang=not unplaced and -3.5 <= gaps[edge] < -1e-4)
    return None


def _constraints(
    links: _Connectivity, pack_id: str, members: set[str], core: list[str], anchor: str,
    *, unplaced: bool = False,
) -> ConstraintContract:
    refs = sorted(members)
    parts = links.parts
    contract = ConstraintContract(name=pack_id, module_groups=[ModuleGroupConstraint(
        pack_id=pack_id, members=refs,
        template_offsets_mm={ref: relative_pose(parts[ref], parts[anchor]) for ref in refs},
        core_locked_members=core,
    )])
    if all(parts[ref].layer == "TOP" for ref in refs):
        policy = "top_only" if all(part.layer == "TOP" for part in parts.values()) else "prefer_top"
    else:
        policy = "both"
    contract.layer_policy = LayerPolicyConstraint(policy=policy)
    for ref in refs:
        if _needs_clock_keepout(parts[ref], links.roles[ref]):
            contract.component_keepouts.append(ComponentKeepout(
                comp_ref=ref or parts[ref].id, reason="crystal_copper_keepout",
            ))
        if (_needs_via_keepout(parts[ref], links.roles[ref])
                and (unplaced or not links.board.vias or not _via_intersects_body(parts[ref], links.board))):
            contract.component_keepouts.append(ComponentKeepout(
                comp_ref=ref or parts[ref].id, layer_ids=[12], prohibit_types=["VIA"],
                margin_mm=0.0, reason="sensor_underbody_via_keepout",
            ))
        if net := links.decoupling_rail(ref):
            target = links.nearest(ref, (other for other in links.users[net] & members
                                        if links.roles[other] in _DECOUPLING_TARGETS))
            if target:
                contract.decoupling.append(make_decoupling(parts[ref], parts[target], net, unplaced=unplaced))
        if links.board.board_outline_bbox and links.roles[ref] in _CONNECTORS | {"SWITCH"}:
            if lock := _edge_lock(parts[ref], links.board.board_outline_bbox, unplaced=unplaced):
                contract.spatial_locks.append(lock)
    flow_rank = {role: 0 for role in _CONNECTORS} | {role: 1 for role in _PASSIVES | {"ESD"}}
    for pair in sorted(links.board.diff_pairs, key=lambda pair: pair.name):
        positive = links.users[pair.positive_net] & members
        negative = links.users[pair.negative_net] & members
        if positive and negative and len(positive | negative) >= 2:
            flow = sorted(positive | negative, key=lambda ref: (flow_rank.get(links.roles[ref], 2), ref))
            contract.diff_pairs.append(DiffPairConstraint(
                name=pair.name, positive_net=pair.positive_net, negative_net=pair.negative_net,
                flow_chain=flow,
            ))
    touched = set().union(*(links.nets[ref] for ref in refs))
    power = sorted(touched & (links.rails | links.grounds))
    differential = sorted(touched & links.diff.keys())
    if power:
        contract.net_classes.append(links.power_rule.model_copy(deep=True, update={"nets": power}))
    if differential:
        contract.net_classes.append(NetClassConstraint(
            name="differential", nets=differential, width_mm=links.board.default_track_width_mm,
            clearance_mm=links.board.default_clearance_mm,
        ))
    return contract


def _module(
    links: _Connectivity, anchor: str, members: set[str], *, existing: ModuleCandidate | None = None,
    unplaced: bool = False,
) -> ModuleCandidate:
    refs = sorted(members)
    parts = links.parts
    core = sorted(ref for ref in refs if links.roles[ref] not in _PASSIVES and ref != anchor)
    if links.roles[anchor] not in _PASSIVES:
        core.insert(0, anchor)
    if existing is None:
        prefix, category, title = _module_identity(links, anchor, members)
        pack_id = f"{prefix}-{_slug(anchor) or 'module'}"
        description = f"{title}，包含 {len(members)} 个器件。"
        existing = ModuleCandidate(
            pack_id=pack_id, display_name=title, description=description, category=category, members=refs,
            default_mode="elastic" if unplaced and len(refs) > 1 else "rigid",
        )
    outputs = set().union(*(_power_outputs(links.nets[ref]) for ref in refs
                            if links.roles[ref] == "POWER_REGULATOR"))
    ports = []
    internal = []
    for net in sorted(set().union(*(links.nets[ref] for ref in refs))):
        if links.users[net] - members or net in links.rails or net in links.grounds or net in links.buses:
            ports.append(_port(links, net, links.users[net] & members, outputs))
        else:
            internal.append(net)
    contract = _constraints(links, existing.pack_id, members, core, anchor, unplaced=unplaced)
    contract.module_groups[0].mode = existing.default_mode
    return existing.model_copy(update={
        "members": refs, "core_members": core, "ports": ports, "internal_nets": internal,
        "constraints": contract, "bbox_mm": _bounds(parts[ref] for ref in refs),
        "bom": [BomItem(designator=ref, package=parts[ref].package, value=parts[ref].value,
                        device_title=parts[ref].device_title, role=links.roles[ref]) for ref in refs],
    })


def _placement_is_unplaced(links: _Connectivity, groups: Iterable[set[str]]) -> bool:
    """Detect off-board imports, board-wide collisions or scattered unrouted groups."""
    boxes = {ref: component_world_bbox(c, c) for ref, c in links.parts.items()}
    outline = links.board.board_outline_bbox
    if not links.board.tracks and outline is not None:
        # Native schematic imports can form a tidy grid entirely outside the outline.
        outside = sum(not bbox_intersects(body, outline) for body in boxes.values())
        if outside >= 2 and outside * 4 >= len(boxes):
            return True
    # An isolated intra-module collision is repaired by relaxing just that
    # group in derive_default_contract. Preserve neighbouring compact packs.
    groups = list(groups)
    owner = {ref: index for index, members in enumerate(groups) for ref in members}
    common = set(boxes)
    for a, b in combinations(boxes, 2):
        if links.parts[a].layer == links.parts[b].layer and bbox_intersects(boxes[a], boxes[b], -1e-6):
            common.intersection_update((a, b))
            if not common or (not links.board.tracks and owner[a] != owner[b]):
                return True
    if links.board.tracks:
        return False

    # A single sparse module can be intentional (e.g. a remote interface).
    # Require repeated envelopes with less than 10% courtyard occupancy.
    sparse = 0
    for refs in groups:
        if len(refs) < 2:
            continue
        parts = [boxes[ref] for ref in refs]
        width = max(p.max_x_mm for p in parts) - min(p.min_x_mm for p in parts)
        height = max(p.max_y_mm for p in parts) - min(p.min_y_mm for p in parts)
        occupied = sum((p.max_x_mm - p.min_x_mm) * (p.max_y_mm - p.min_y_mm) for p in parts)
        if 0 < occupied < .1 * width * height:
            sparse += 1
            if sparse >= 2:
                return True
    return False


def _group_components(links: _Connectivity) -> dict[str, set[str]]:
    owners = _seed_groups(links)
    _absorb_passives(links, owners)
    groups = defaultdict(set)
    for ref, anchor in owners.items():
        groups[anchor].add(ref)
    return groups


def discover_modules(board: BoardIR, *, for_placement: bool = False) -> list[ModuleCandidate]:
    """Partition all components into deterministic, nonoverlapping hardware packs."""
    links = _Connectivity(board)
    # One provisional group detects off-board imports and widespread overlap
    # without treating an isolated intra-group collision as a blank board.
    has_sheets = not board.tracks and any(p.sch_sheet for p in board.components)
    links.use_schematic_coords = has_sheets and _placement_is_unplaced(links, [set(links.parts)])
    groups = _group_components(links)
    # Cross-group collisions and repeated sparse groups need actual ownership.
    unplaced = links.use_schematic_coords or (
        (for_placement or has_sheets) and _placement_is_unplaced(links, groups.values())
    )
    if unplaced and has_sheets and not links.use_schematic_coords:
        links.use_schematic_coords = True
        groups = _group_components(links)
    return sorted((_module(links, anchor, members, unplaced=unplaced)
                   for anchor, members in groups.items()), key=lambda m: m.pack_id)


def rebuild_module(board: BoardIR, candidate: ModuleCandidate, members: Iterable[str]) -> ModuleCandidate:
    """Recompute the electrical boundary and constraints after changing a selection."""
    links = _Connectivity(board)
    refs = set(members)
    if unknown := refs - links.parts.keys():
        raise ValueError(f"{candidate.pack_id}: unknown members: {', '.join(sorted(unknown))}")
    if not refs:
        raise ValueError(f"{candidate.pack_id}: expected at least one member")
    anchor = next((ref for ref in candidate.core_members if ref in refs), None)
    if anchor is None:
        active = refs - {ref for ref in refs if links.roles[ref] in _PASSIVES}
        anchor = min(active or refs)
    return _module(links, anchor, refs, existing=candidate)
