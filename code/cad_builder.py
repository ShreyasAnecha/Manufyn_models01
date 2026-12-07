"""Step 7 - reconstruct a 3D model from the extracted dimensions.

`build_step()` is the production path: it drives the cadquery (OpenCASCADE)
kernel to produce a true parametric B-rep STEP file - the format CAD systems
import natively.

`build_stl()` is a dependency-free fallback that meshes the principal solid
(the annular ring) so a 3D result can always be produced and previewed, even
where no CAD kernel is installed.  Same dimensions, triangulated instead of
analytic.
"""
from __future__ import annotations
import struct
import math
import numpy as np
from .config import Characteristic


def _named(chars):
    """name(lowercase) -> nominal, for fuzzy lookups."""
    return {c.name.lower(): c.nominal for c in chars}


def _kw(by: dict, *keys):
    """First nominal whose name contains ALL of `keys` (case-insensitive)."""
    for name, val in by.items():
        if all(k in name for k in keys):
            return val
    return None


def _thickness(by: dict, lins: list, fallback: float):
    """Find an axial-thickness dim by name across common labels; else fallback.

    Looks for any of thickness / thick / thk / height / ht / depth / deep. This
    is vocabulary-based, not part-specific, so it works whatever the drawing
    happens to call the dimension. Returns (value, was_named).
    """
    for key in ("thickness", "thick", "thk", "height", "depth", "deep"):
        v = _kw(by, key)
        if v:
            return v, True
    # honest fallback: a thin-wall estimate, clearly flagged as approximate
    return fallback, False


def params_from_chars(chars: list[Characteristic]) -> dict:
    """Map characteristics to RING-family geometry parameters, generically.

    OD/ID come from the two largest diameters (reliable on any ring drawing).
    Thickness is taken from any thickness-like named dim (thickness/thk/height/
    depth...); otherwise it is ESTIMATED as a thin wall and flagged approx.
    A cap/lug feature is added only when the extractor labelled cap-like dims
    (tab/cap/lug/boss/ear + width/thick/length...), since a protruding feature
    cannot be inferred from raw values alone. Names are matched by KEYWORD, not
    by exact string, so any drawing's labelling works - nothing is part-specific.
    """
    by = _named(chars)
    dias = sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)
    lins = sorted(c.nominal for c in chars
                  if not (c.is_diameter or c.feature == "diameter"))

    od = _kw(by, "od") or _kw(by, "outer", "dia") or (dias[0] if dias else 2.0)
    idia = (_kw(by, "id") or _kw(by, "inner", "dia")
            or (dias[1] if len(dias) > 1 else od * 0.8))

    thin_wall = round(max((od - idia) / 2 * 0.20, 0.01), 4)
    thickness, named = _thickness(by, lins, thin_wall)

    # cap/lug: match feature families by keyword group, any naming convention
    cap_terms = ("tab", "cap", "lug", "boss", "ear", "tang", "flange")

    def cap(*qualifier):
        for t in cap_terms:
            v = _kw(by, t, *qualifier)
            if v:
                return v
        return 0.0

    return {
        "kind": "ring",
        "od": od, "id": idia, "thickness": thickness,
        "approx_thickness": not named,
        "cap_width": cap("width"),
        "cap_radial": cap("thick") or cap("radial"),
        "cap_project": (_kw(by, "total", "length") or _kw(by, "overall")
                        or _kw(by, "project") or cap("length") or 0.0),
        "cap_lip": (_kw(by, "step") or _kw(by, "lip") or _kw(by, "shoulder")
                    or 0.0),
    }


def params_from_disc(chars: list[Characteristic]) -> dict:
    """SOLID-of-revolution family: one diameter -> disc / shaft / pin / spacer.

    od   = the (largest) diameter
    length = an axial length/thickness/height dim if named, else estimated
    """
    by = _named(chars)
    dias = sorted([c.nominal for c in chars
                   if c.is_diameter or c.feature == "diameter"], reverse=True)
    lins = sorted(c.nominal for c in chars
                  if not (c.is_diameter or c.feature == "diameter"))
    od = dias[0] if dias else (max(lins) if lins else 2.0)

    length = (_kw(by, "length") or _kw(by, "thick") or _kw(by, "height")
              or _kw(by, "depth"))
    approx = length is None
    if length is None:
        length = max(lins) if lins else round(od * 0.5, 4)  # estimate
    return {"kind": "disc", "od": od, "length": length,
            "approx_thickness": approx}


def params_from_plate(chars: list[Characteristic]) -> dict:
    """PRISMATIC family: no diameters -> rectangular plate / block / bar.

    length/width/thickness from the named dims when available, else the three
    largest linear values (largest->length, next->width, smallest->thickness).
    """
    by = _named(chars)
    lins = sorted((c.nominal for c in chars
                   if not (c.is_diameter or c.feature == "diameter")),
                  reverse=True)
    length = _kw(by, "length") or (lins[0] if lins else 1.0)
    width = _kw(by, "width") or (lins[1] if len(lins) > 1 else length * 0.6)
    thickness = (_kw(by, "thick") or _kw(by, "thk") or _kw(by, "height")
                 or _kw(by, "depth"))
    approx = thickness is None
    if thickness is None:
        thickness = lins[-1] if lins else round(length * 0.1, 4)
    return {"kind": "plate", "length": length, "width": width,
            "thickness": thickness, "approx_thickness": approx}


def _has_cap(p) -> bool:
    return p.get("cap_width", 0) > 0 and p.get("cap_project", 0) > 0


# ---------------------------------------------------------------- cadquery (STEP)
def build_step(params: dict, path: str) -> str:
    """True parametric B-rep STEP. Requires `pip install cadquery`.

    Dispatches on params['kind'] so every supported part family (ring, disc,
    plate) produces a real STEP solid - not just the ring.
    """
    import cadquery as cq  # noqa: imported lazily

    kind = params.get("kind", "ring")

    if kind == "disc":
        result = cq.Workplane("XY").circle(params["od"] / 2).extrude(
            params["length"])
    elif kind == "plate":
        result = (cq.Workplane("XY")
                  .box(params["length"], params["width"], params["thickness"],
                       centered=(True, True, False)))
    else:  # ring (default)
        od, idia, t = params["od"], params["id"], params["thickness"]
        ro = od / 2.0
        ring = cq.Workplane("XY").circle(ro).circle(idia / 2).extrude(t)
        if not _has_cap(params):
            result = ring
        else:
            cw, cr, cp, cl = (params["cap_width"], params["cap_radial"],
                              params["cap_project"], params["cap_lip"])
            post = (cq.Workplane("XY").center(0, ro - cr / 2)
                    .box(cw, cr, t + cp, centered=(True, True, False)))
            lip = (cq.Workplane("XY").workplane(offset=t + cp - cl)
                   .center(0, ro - cr / 2)
                   .box(cw, cr * 2.2, cl, centered=(True, True, False)))
            result = ring.union(post).union(lip)

    result.val().exportStep(path)
    return path


# --------------------------------------------------------- kernel-free STL mesh
def _annulus_mesh(ro, ri, z0, z1, n=240):
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    co, si = np.cos(ang), np.sin(ang)
    ob = np.c_[ro * co, ro * si, np.full(n, z0)]
    ot = np.c_[ro * co, ro * si, np.full(n, z1)]
    ib = np.c_[ri * co, ri * si, np.full(n, z0)]
    it = np.c_[ri * co, ri * si, np.full(n, z1)]
    tris = []

    def quad(a, b, c, d):
        tris.append((a, b, c)); tris.append((a, c, d))

    for i in range(n):
        j = (i + 1) % n
        quad(ob[i], ob[j], ot[j], ot[i])     # outer wall
        quad(ib[j], ib[i], it[i], it[j])     # inner wall
        quad(ot[i], ot[j], it[j], it[i])     # top
        quad(ob[j], ob[i], ib[i], ib[j])     # bottom
    return tris


def _box_mesh(xc, yc, zc, dx, dy, dz):
    """Axis-aligned box centred at (xc,yc,zc) with full sizes dx,dy,dz."""
    x0, x1 = xc - dx / 2, xc + dx / 2
    y0, y1 = yc - dy / 2, yc + dy / 2
    z0, z1 = zc - dz / 2, zc + dz / 2
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4),
             (2, 3, 7, 6), (1, 2, 6, 5), (0, 4, 7, 3)]
    tris = []
    for a, b, c, d in faces:
        tris.append((v[a], v[b], v[c])); tris.append((v[a], v[c], v[d]))
    return tris


def build_stl(params: dict, path: str, n=240) -> tuple:
    """Mesh the part and write a binary STL. Dispatches on params['kind'] so
    ring, disc and plate families all produce a valid mesh + preview."""
    kind = params.get("kind", "ring")

    if kind == "disc":
        # solid cylinder = annulus with zero inner radius
        tris = _annulus_mesh(params["od"] / 2, 0.0, 0, params["length"], n)
    elif kind == "plate":
        L, W, t = params["length"], params["width"], params["thickness"]
        tris = _box_mesh(0, 0, t / 2, L, W, t)
    else:  # ring (default)
        ro, ri, t = params["od"] / 2, params["id"] / 2, params["thickness"]
        tris = _annulus_mesh(ro, ri, 0, t, n)
        if _has_cap(params):
            cw, cr, cp, cl = (params["cap_width"], params["cap_radial"],
                              params["cap_project"], params["cap_lip"])
            yc = ro - cr / 2               # cap sits on the outer rim, top (+Y)
            tris += _box_mesh(0, yc, (t + cp) / 2, cw, cr, t + cp)
            tris += _box_mesh(0, yc, (t + cp) - cl / 2, cw, cr * 2.2, cl)
    tris = np.array(tris, dtype=np.float32)

    with open(path, "wb") as f:
        f.write(b"\0" * 80)
        f.write(struct.pack("<I", len(tris)))
        for tri in tris:
            v1, v2, v3 = tri
            nrm = np.cross(v2 - v1, v3 - v1)
            ln = np.linalg.norm(nrm)
            nrm = nrm / ln if ln else nrm
            f.write(struct.pack("<3f", *nrm))
            for v in tri:
                f.write(struct.pack("<3f", *v))
            f.write(struct.pack("<H", 0))
    return path, tris


def render_png(tris, path: str, title: str = "") -> str:
    """Render the mesh to a PNG preview: plan, side, and iso views."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    pts = tris.reshape(-1, 3)
    mn, mx = pts.min(0), pts.max(0)
    ctr, rng = (mn + mx) / 2, (mx - mn).max() / 2

    fig = plt.figure(figsize=(13.5, 4.6))
    views = [(90, -90, "Plan (down axis)"),
             (2, 0, "Side view (compare to drawing)"),
             (26, -72, "Isometric")]
    for k, (elev, azim, lab) in enumerate(views, 1):
        ax = fig.add_subplot(1, 3, k, projection="3d")
        ax.add_collection3d(Poly3DCollection(
            tris, facecolor="#9FB7D4", edgecolor="#3B5572",
            linewidths=0.1, alpha=0.97))
        for s, c in zip("xyz", ctr):
            getattr(ax, f"set_{s}lim")(c - rng, c + rng)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path