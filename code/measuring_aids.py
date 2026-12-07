"""Step 6 - recommend a measuring aid for each characteristic.

Rule engine keyed on feature type, size, tolerance band and material.
Soft / deformable materials (nylon, rubber) bias toward NON-CONTACT methods
because contact gauging deforms the part and corrupts the reading.
"""
from __future__ import annotations
from .config import Characteristic, Settings

SOFT = ("nylon", "rubber", "tpe", "tpu", "silicone", "pp", "pe", "elastomer")


def recommend(chars: list[Characteristic], settings: Settings) -> list[Characteristic]:
    soft = any(s in settings.material.lower() for s in SOFT)

    for c in chars:
        band = c.band
        if c.feature == "diameter":
            if soft:
                c.instrument = "Optical comparator / Vision CMM (non-contact)"
                c.instrument_note = ("Non-contact preferred: soft part deforms "
                                     "under caliper/micrometer pressure.")
            elif band <= 0.001:
                c.instrument = "CMM / air ring gauge"
            else:
                c.instrument = "Bore/snap gauge or caliper"
        elif band <= 0.002:
            c.instrument = "Micrometer (0.0001\") or optical comparator"
        elif c.nominal < 0.250:
            c.instrument = "Optical comparator / pin gauge"
            if soft:
                c.instrument_note = "Non-contact recommended for soft material."
        else:
            c.instrument = "Vernier caliper"
        if not c.instrument_note:
            c.instrument_note = "-"
    return chars
