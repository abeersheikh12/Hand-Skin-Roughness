"""
analysis.py
Surface roughness analysis for the project
"Close-Range 3D Photogrammetric Skin Micro-Texture Analysis & Smart Recommendation System"
Abeer Sheikh (FA24-BRG-005), Digital Photogrammetry, Department of Remote Sensing and GIS.

Method (same as CloudCompare, Tools > Other > Compute geometric features > Roughness):
  For every point, a least-squares plane is fitted to its neighbours inside a sphere of
  radius r (0.5 mm), the point itself excluded. Roughness = distance from the point to
  that plane.
  SRI (um)  = RMS of roughness x 1000
  TV (um^2) = RMS^2 - mean^2   (variance of roughness)
  SHI       = 100 x [1 - (w x SRI/SRI_max + (1 - w) x TV/TV_max)], limited to 0-100
  SC%       = (SRI_before - SRI_after) / SRI_before x 100   (positive = smoother after)
"""
import io
import re

import numpy as np
import pandas as pd

# ------------------------------------------------------------------ settings
SETTINGS = {
    "radius_mm": 0.5,   # roughness kernel radius
    "sri_max": 80.0,    # um, reference "very rough" level (P80 sandpaper = 81.7 um)
    "tv_max": 6400.0,   # um^2, = sri_max^2
    "w_sri": 0.6,       # weight of SRI in SHI (TV weight = 1 - w_sri)
    "noise_um": 8.6,    # system noise floor = flat reference SRI
}

ZONES = {
    "Z1": "Knuckles (hand side)",
    "Z2": "Finger base",
    "Z3": "Middle of hand",
    "Z4": "Wrist side",
    "Z5": "Thumb side",
}

CLASSES = [  # (minimum SHI, class, colour)
    (80, "Smooth", "#2e7d32"),
    (60, "Mild", "#f9a825"),
    (40, "Moderate", "#ef6c00"),
    (0, "Severe", "#c62828"),
]

RECOMMENDATIONS = {
    "Smooth": "Skin texture is healthy. Use a light daily lotion and SPF 30+ sunscreen on the hands outdoors.",
    "Mild": "Slight dryness. Use a hydrating lotion with hyaluronic acid or glycerin twice a day, especially after washing the hands.",
    "Moderate": "Noticeable dryness. Use a rich cream with ceramides or shea butter after every hand wash, and a thicker layer at night.",
    "Severe": "High roughness. Use a thick emollient (petrolatum, or urea 5-10%) at night with cotton gloves. See a dermatologist if there is cracking or itching.",
}

# ------------------------------------------------------------------ measured results
# Values read from the CloudCompare console (Compute stat. params on Roughness(0.5)),
# 6 Dec 2026. (rms in mm, mean in mm, number of points)
PROJECT_RESULTS = {
    ("Z1", "Before"): (0.0365459, 0.0287003, 169972),
    ("Z2", "Before"): (0.0377222, 0.0288998, 75165),
    ("Z3", "Before"): (0.0343253, 0.0271476, 114868),
    ("Z4", "Before"): (0.0485849, 0.0382636, 69182),
    ("Z5", "Before"): (0.0532996, 0.0424768, 103847),
    ("Z1", "After"): (0.0446784, 0.0351214, 194315),
    ("Z2", "After"): (0.0410032, 0.0317531, 109945),
    ("Z3", "After"): (0.0546072, 0.0404998, 131976),
    ("Z4", "After"): (0.0381367, 0.0282730, 91495),
    ("Z5", "After"): (0.0450352, 0.0343705, 154286),
}

VALIDATION = [  # sample, approx. grain size (um), rms (mm), mean (mm), points
    ("P80", 200, 0.0817135, 0.0662416, 227369),
    ("P120", 125, 0.0707489, 0.0570274, 225346),
    ("P220", 68, 0.0383139, 0.0302203, 228138),
    ("P400", 35, 0.0406013, 0.0317352, 204861),
    ("Flat paper", 0, 0.00859421, 0.00446092, 330240),
]

UNIT_TO_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0}
MAX_POINTS = 200_000


# ------------------------------------------------------------------ metrics
def classify(shi):
    for low, name, colour in CLASSES:
        if shi >= low:
            return name, colour
    return CLASSES[-1][1], CLASSES[-1][2]


def metrics_from_stats(rms_mm, mean_mm, n_points, s=SETTINGS):
    sri = rms_mm * 1000.0
    mean_um = mean_mm * 1000.0
    tv = max(sri ** 2 - mean_um ** 2, 0.0)
    shi = 100.0 * (1.0 - (s["w_sri"] * sri / s["sri_max"] + (1 - s["w_sri"]) * tv / s["tv_max"]))
    shi = float(np.clip(shi, 0.0, 100.0))
    name, colour = classify(shi)
    return {"SRI": sri, "Mean": mean_um, "TV": tv, "SHI": shi,
            "Class": name, "Colour": colour, "Points": int(n_points)}


def metrics_from_roughness(rough_mm, s=SETTINGS):
    r = np.abs(np.asarray(rough_mm, dtype=np.float64))
    r = r[np.isfinite(r)]
    if r.size == 0:
        raise ValueError("No valid roughness values.")
    return metrics_from_stats(float(np.sqrt(np.mean(r ** 2))), float(np.mean(r)), r.size, s)


def smoothness_change(sri_before, sri_after):
    return (sri_before - sri_after) / sri_before * 100.0


# ------------------------------------------------------------------ roughness
def local_roughness(xyz, radius=0.5, chunk=4000):
    """Distance of each point to the least-squares plane of its neighbours
    within `radius` (point itself excluded). Points with < 3 neighbours get NaN."""
    from scipy.spatial import cKDTree

    xyz = np.asarray(xyz, dtype=np.float64)
    tree = cKDTree(xyz)
    out = np.full(len(xyz), np.nan)
    for start in range(0, len(xyz), chunk):
        idx = np.arange(start, min(start + chunk, len(xyz)))
        m = len(idx)
        nbrs = tree.query_ball_point(xyz[idx], r=radius, workers=-1)
        counts = np.fromiter((len(a) for a in nbrs), dtype=np.int64, count=m)
        if counts.sum() == 0:
            continue
        flat = np.fromiter((j for a in nbrs for j in a), dtype=np.int64, count=int(counts.sum()))
        owner = np.repeat(np.arange(m), counts)
        keep = flat != idx[owner]
        flat, owner = flat[keep], owner[keep]
        q = xyz[flat] - xyz[idx][owner]          # neighbours relative to the query point
        n = np.bincount(owner, minlength=m).astype(np.float64)
        s1 = np.stack([np.bincount(owner, q[:, k], minlength=m) for k in range(3)], axis=1)
        s2 = np.empty((m, 3, 3))
        for a in range(3):
            for b in range(a, 3):
                v = np.bincount(owner, q[:, a] * q[:, b], minlength=m)
                s2[:, a, b] = v
                s2[:, b, a] = v
        ok = n >= 3
        if not ok.any():
            continue
        c = s1[ok] / n[ok, None]                                   # neighbour centroid
        cov = s2[ok] / n[ok, None, None] - c[:, :, None] * c[:, None, :]
        _, vecs = np.linalg.eigh(cov)
        normal = vecs[:, :, 0]                                     # smallest eigenvalue
        out[idx[ok]] = np.abs(np.einsum("ij,ij->i", normal, c))    # |n . (p - centroid)|, p = 0
    return out


# ------------------------------------------------------------------ reading files
def parse_name(filename):
    """'Z1_Before.ply' -> ('Z1', 'Before'); returns (None, None) if not found."""
    name = filename.lower()
    z = re.search(r"z\s*_?([1-5])", name)
    s = re.search(r"(before|after)", name)
    if not z or not s:
        return None, None
    return f"Z{z.group(1)}", s.group(1).capitalize()


def read_ply(data):
    from plyfile import PlyData

    ply = PlyData.read(io.BytesIO(data))
    v = ply["vertex"].data
    names = v.dtype.names
    xyz = np.column_stack([v["x"], v["y"], v["z"]]).astype(np.float64)
    rgb = None
    if all(c in names for c in ("red", "green", "blue")):
        rgb = np.column_stack([v["red"], v["green"], v["blue"]]).astype(np.uint8)
    rough = None
    for n in names:
        if "rough" in n.lower():
            rough = np.asarray(v[n], dtype=np.float64)
            break
    return xyz, rgb, rough


def read_table(data):
    df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", comment="/")
    cols = [str(c) for c in df.columns]
    rough_col = next((c for c in cols if "rough" in c.lower()), None)
    numeric_header = all(re.fullmatch(r"[-+0-9.eE]+", c.strip()) for c in cols)
    if numeric_header:  # no header row
        df = pd.read_csv(io.BytesIO(data), sep=None, engine="python", header=None)
        rough_col = None
    num = df.select_dtypes("number")
    xyz = num.iloc[:, :3].to_numpy(np.float64) if num.shape[1] >= 3 else None
    rough = df[rough_col].to_numpy(np.float64) if rough_col else None
    if xyz is None and rough is None and num.shape[1] == 1:
        rough = num.iloc[:, 0].to_numpy(np.float64)
    return xyz, None, rough


def analyse_file(filename, data, unit="mm", radius=SETTINGS["radius_mm"]):
    """Returns dict with metrics, roughness values (mm), points for the 3D view and the source."""
    ext = filename.lower().rsplit(".", 1)[-1]
    xyz, rgb, rough = read_ply(data) if ext == "ply" else read_table(data)
    f = UNIT_TO_MM[unit]
    if xyz is not None:
        xyz = xyz * f
    if rough is not None:
        rough = np.abs(rough) * f
        source = "Roughness field saved by CloudCompare"
    else:
        if xyz is None:
            raise ValueError("The file has no 3D points.")
        if len(xyz) > MAX_POINTS:
            sel = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
            xyz = xyz[sel]
            rgb = rgb[sel] if rgb is not None else None
        rough = local_roughness(xyz, radius)
        source = f"Computed by this website (radius {radius:g} mm)"
    return {"metrics": metrics_from_roughness(rough), "rough": rough,
            "xyz": xyz, "rgb": rgb, "source": source}


# ------------------------------------------------------------------ tables
def results_table(res):
    """res: {(zone, state): metrics dict}"""
    rows = []
    for z, area in ZONES.items():
        b, a = res.get((z, "Before")), res.get((z, "After"))
        if not b and not a:
            continue
        row = {"Zone": z, "Area": area,
               "SRI Before (µm)": b["SRI"] if b else np.nan,
               "SRI After (µm)": a["SRI"] if a else np.nan,
               "SHI Before": b["SHI"] if b else np.nan,
               "SHI After": a["SHI"] if a else np.nan,
               "Class Before": b["Class"] if b else "",
               "Class After": a["Class"] if a else ""}
        if b and a:
            row["Change (µm)"] = a["SRI"] - b["SRI"]
            row["SC%"] = smoothness_change(b["SRI"], a["SRI"])
            row["Above noise?"] = "Yes" if abs(row["Change (µm)"]) > SETTINGS["noise_um"] else "No"
        rows.append(row)
    return pd.DataFrame(rows)


def write_ply(path, xyz, rgb=None, extra=None, extra_name="scalar_Roughness_(0.5)"):
    """Small ASCII PLY writer (used for the test files)."""
    with open(path, "w") as fh:
        fh.write(f"ply\nformat ascii 1.0\nelement vertex {len(xyz)}\n")
        fh.write("property float x\nproperty float y\nproperty float z\n")
        if rgb is not None:
            fh.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        if extra is not None:
            fh.write(f"property float {extra_name}\n")
        fh.write("end_header\n")
        for i in range(len(xyz)):
            parts = [f"{xyz[i, 0]:.5f}", f"{xyz[i, 1]:.5f}", f"{xyz[i, 2]:.6f}"]
            if rgb is not None:
                parts += [str(int(c)) for c in rgb[i]]
            if extra is not None:
                parts.append(f"{extra[i]:.6f}")
            fh.write(" ".join(parts) + "\n")
