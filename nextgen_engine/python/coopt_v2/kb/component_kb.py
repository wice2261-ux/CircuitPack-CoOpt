"""Versioned component knowledge base (KB) with SHA-256 digest and provenance."""

from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import ConfigDict, Field

from ..protocol.base import ProtocolModel

KBConfidence = Literal["datasheet_verified", "vendor_typical", "estimated"]

_PKG_SEP_RE = re.compile(r"[^a-z0-9]+")


def _norm_key(value: str | None) -> str:
    return (value or "").strip().lower()


def _norm_pkg(value: str | None) -> str:
    return _PKG_SEP_RE.sub("", _norm_key(value))


def _pkg_tokens(value: str | None) -> set[str]:
    return {tok for tok in _PKG_SEP_RE.split(_norm_key(value)) if tok}


def _attr(comp: Any, name: str) -> Any:
    if isinstance(comp, dict):
        return comp.get(name)
    return getattr(comp, name, None)


class ComponentKBEntry(ProtocolModel):
    """Single versioned entry describing generic package or specific part facts."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    entry_id: str
    lcsc_part: str = ""
    manufacturer_part: str = ""
    package: str = ""
    symbol_title: str = ""
    category: str = ""
    body_height_mm: float | None = Field(default=None, ge=0)
    power_dissipation_w: float | None = Field(default=None, ge=0)
    theta_ja_c_per_w: float | None = Field(default=None, gt=0)
    theta_jb_c_per_w: float | None = Field(default=None, gt=0)
    max_junction_temp_c: float | None = None
    pin_roles: dict[str, str] = Field(default_factory=dict)
    recommended_decoupling_mm: float | None = Field(default=None, gt=0)
    step_model_ref: str = ""
    polarity_pin: str = ""
    source: str = "curated_builtin"
    confidence: KBConfidence = "vendor_typical"
    notes: str = ""


class ComponentKBLookup(ProtocolModel):
    """Traceable result of looking up a component in a versioned KB."""

    matched: bool
    entry: ComponentKBEntry | None = None
    matched_by: str = ""
    kb_version: str = ""
    kb_digest: str = ""
    confidence: str = ""


_ENRICH_FIELDS = (
    "body_height_mm",
    "power_dissipation_w",
    "theta_ja_c_per_w",
    "theta_jb_c_per_w",
    "max_junction_temp_c",
    "pin_roles",
    "recommended_decoupling_mm",
    "step_model_ref",
    "polarity_pin",
    "category",
)


class ComponentKnowledgeBase(ProtocolModel):
    """Immutable, content-digested component knowledge base with JSON persistence."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kb_schema_version: Literal["1.0"] = "1.0"
    kb_version: str = "2027.1"
    description: str = ""
    entries: list[ComponentKBEntry] = Field(default_factory=list)

    @property
    def kb_digest(self) -> str:
        """Deterministic SHA-256 content digest across schema, version, and entries."""
        payload = {
            "kb_schema_version": self.kb_schema_version,
            "kb_version": self.kb_version,
            "entries": sorted(
                (entry.model_dump(mode="json") for entry in self.entries),
                key=lambda item: item["entry_id"],
            ),
        }
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return f"sha256:{sha256(canonical.encode('utf-8')).hexdigest()[:20]}"

    @classmethod
    def from_json_file(cls, path: str | Path) -> "ComponentKnowledgeBase":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def to_json_file(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return target

    def lookup(self, comp: Any) -> ComponentKBLookup:
        """Deterministic lookup priority: lcsc_part > manufacturer_part > package > symbol_title."""
        digest = self.kb_digest
        lcsc = _norm_key(_attr(comp, "lcsc_part"))
        mpn = _norm_key(_attr(comp, "manufacturer_part"))
        pkg_raw = _attr(comp, "package") or ""
        pkg_norm = _norm_pkg(pkg_raw)
        pkg_toks = _pkg_tokens(pkg_raw)
        symbol = _norm_key(_attr(comp, "symbol_title"))

        def _hit(entry: ComponentKBEntry, matched_by: str) -> ComponentKBLookup:
            return ComponentKBLookup(
                matched=True,
                entry=entry,
                matched_by=matched_by,
                kb_version=self.kb_version,
                kb_digest=digest,
                confidence=entry.confidence,
            )

        # 1. Exact case-insensitive LCSC part match.
        if lcsc:
            for entry in self.entries:
                if entry.lcsc_part and _norm_key(entry.lcsc_part) == lcsc:
                    return _hit(entry, "lcsc_part")

        # 2. Exact case-insensitive manufacturer part match.
        if mpn:
            for entry in self.entries:
                if entry.manufacturer_part and _norm_key(entry.manufacturer_part) == mpn:
                    return _hit(entry, "manufacturer_part")

        # 3. Normalized package match: prefer exact, then longest token/substring match.
        if pkg_norm:
            exact_pkg = [entry for entry in self.entries if entry.package and _norm_pkg(entry.package) == pkg_norm]
            if exact_pkg:
                return _hit(sorted(exact_pkg, key=lambda e: e.entry_id)[0], "package_exact")

            # Substring or token containment, preferring longest normalized package string.
            candidates: list[tuple[int, str, ComponentKBEntry]] = []
            for entry in self.entries:
                if not entry.package:
                    continue
                epkg = _norm_pkg(entry.package)
                if not epkg:
                    continue
                etoks = _pkg_tokens(entry.package)
                # Ensure e.g. "0402" doesn't match inside a completely unrelated long number unless boundary-safe.
                if (etoks and etoks <= pkg_toks) or (len(epkg) >= 4 and epkg in pkg_norm):
                    candidates.append((len(epkg), entry.entry_id, entry))
            if candidates:
                candidates.sort(key=lambda item: (-item[0], item[1]))
                return _hit(candidates[0][2], "package_normalized")

        # 4. Exact case-insensitive symbol_title match.
        if symbol:
            for entry in self.entries:
                if entry.symbol_title and _norm_key(entry.symbol_title) == symbol:
                    return _hit(entry, "symbol_title")

        return ComponentKBLookup(
            matched=False,
            entry=None,
            matched_by="",
            kb_version=self.kb_version,
            kb_digest=digest,
            confidence="",
        )

    def enrich_component_facts(self, comp: Any) -> dict[str, Any]:
        """Return non-overwriting enriched facts with full provenance.

        Native board-level attributes (such as ``comp.body_height_mm``) always win
        over KB defaults and report ``source="board_native"``.
        """
        lookup = self.lookup(comp)
        kb_source = f"kb:{self.kb_version}"
        facts: dict[str, Any] = {}
        provenance: dict[str, dict[str, Any]] = {}

        for field in _ENRICH_FIELDS:
            native_val = _attr(comp, field)
            has_native = native_val is not None and native_val != "" and native_val != {}
            if has_native:
                facts[field] = native_val
                provenance[field] = {
                    "source": "board_native",
                    "confidence": "native",
                }
            elif lookup.matched and lookup.entry is not None:
                kb_val = getattr(lookup.entry, field)
                if kb_val is not None and kb_val != "" and kb_val != {}:
                    facts[field] = kb_val
                    provenance[field] = {
                        "source": kb_source,
                        "entry_id": lookup.entry.entry_id,
                        "kb_version": self.kb_version,
                        "kb_digest": lookup.kb_digest,
                        "matched_by": lookup.matched_by,
                        "confidence": lookup.confidence,
                    }

        return {
            "matched": lookup.matched,
            "kb_version": self.kb_version,
            "kb_digest": lookup.kb_digest,
            "matched_by": lookup.matched_by,
            "entry_id": lookup.entry.entry_id if lookup.entry is not None else "",
            "confidence": lookup.confidence,
            "facts": facts,
            "provenance": provenance,
        }


def default_component_kb() -> ComponentKnowledgeBase:
    """Return the built-in curated KB of standard generic JEDEC/IPC packages."""
    return ComponentKnowledgeBase(
        kb_schema_version="1.0",
        kb_version="2027.1",
        description="Generic JEDEC/IPC standard SMD package typical dimensions and thermal characteristics.",
        entries=[
            ComponentKBEntry(
                entry_id="pkg:0402",
                package="0402",
                category="passive_smd",
                body_height_mm=0.55,
                power_dissipation_w=0.0625,
                recommended_decoupling_mm=2.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="EIA 0402 / IPC 1005 metric chip passive typical max seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:0603",
                package="0603",
                category="passive_smd",
                body_height_mm=0.90,
                power_dissipation_w=0.10,
                recommended_decoupling_mm=2.5,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="EIA 0603 / IPC 1608 metric chip passive typical max seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:0805",
                package="0805",
                category="passive_smd",
                body_height_mm=1.35,
                power_dissipation_w=0.125,
                recommended_decoupling_mm=3.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="EIA 0805 / IPC 2012 metric chip passive typical max seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:1206",
                package="1206",
                category="passive_smd",
                body_height_mm=1.70,
                power_dissipation_w=0.25,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="EIA 1206 / IPC 3216 metric chip passive typical max seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:SOT-23",
                package="SOT-23",
                category="discrete_semiconductor",
                body_height_mm=1.15,
                theta_ja_c_per_w=350.0,
                max_junction_temp_c=150.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="JEDEC TO-236AB (SOT-23-3) typical seated height and FR4 thermal resistance.",
            ),
            ComponentKBEntry(
                entry_id="pkg:SOT-23-5",
                package="SOT-23-5",
                category="ic_regulator_or_logic",
                body_height_mm=1.45,
                theta_ja_c_per_w=230.0,
                max_junction_temp_c=125.0,
                recommended_decoupling_mm=2.5,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="JEDEC MO-178AA (SOT-23-5 / SC-74A) typical seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:SOIC-8",
                package="SOIC-8",
                category="ic",
                body_height_mm=1.75,
                theta_ja_c_per_w=120.0,
                theta_jb_c_per_w=45.0,
                max_junction_temp_c=150.0,
                recommended_decoupling_mm=3.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="JEDEC MS-012AA (SOIC-8 narrow) typical max seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:QFN-24",
                package="QFN-24",
                category="ic",
                body_height_mm=0.90,
                theta_ja_c_per_w=45.0,
                theta_jb_c_per_w=18.0,
                max_junction_temp_c=125.0,
                recommended_decoupling_mm=2.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="JEDEC MO-220 (QFN-24 4x4 mm exposed pad) typical seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:QFN-32",
                package="QFN-32",
                category="ic",
                body_height_mm=0.90,
                theta_ja_c_per_w=38.0,
                theta_jb_c_per_w=14.0,
                max_junction_temp_c=125.0,
                recommended_decoupling_mm=2.0,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="JEDEC MO-220 (QFN-32 5x5 mm exposed pad) typical seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:LGA-14",
                package="LGA-14",
                category="sensor_ic",
                body_height_mm=0.90,
                theta_ja_c_per_w=100.0,
                max_junction_temp_c=85.0,
                recommended_decoupling_mm=2.5,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="Typical low-profile LGA-14 package seated height.",
            ),
            ComponentKBEntry(
                entry_id="pkg:USB-C",
                package="USB-C",
                category="connector",
                body_height_mm=3.26,
                source="curated_builtin",
                confidence="vendor_typical",
                notes="Standard mid/top-mount 16/24-pin USB Type-C receptacle typical height.",
            ),
        ],
    )
