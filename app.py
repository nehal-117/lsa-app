import io, json, re, tempfile, zipfile
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import shapely
import streamlit as st
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from pyproj import Transformer
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from streamlit_folium import st_folium

UTM, FEDDAN = 32636, 4200.83
CLASSES = ["N2", "N1", "S3", "S2", "S1"]
COLORS = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a7837"]
SATELLITE = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
             "World_Imagery/MapServer/tile/{z}/{y}/{x}")
ENGLISH = {
    "lat": ["lat", "latitude"], "lon": ["lon", "long", "longitude"],
    "x": ["x_utm", "x", "easting"], "y": ["y_utm", "y", "northing"],
    "ece": ["ece_ds_m", "ece", "salinity"], "wt": ["wt_cm", "water_table"],
    "canal": ["canal_dist_m", "canal_distance"], "temp": ["temp_c", "temperature"],
    "clay": ["clay_pct", "clay"], "depth": ["soil_depth_cm", "soil_depth"],
    "ph": ["ph", "soil_ph"], "yes": ["yes", "y", "true", "1", "10"],
}
HEADERS = ["crop", "criterion", "a", "b", "c", "d", "weight",
           "knockout", "include", "advice"]
ALIAS_FILE = Path(__file__).with_name("column_aliases.json")
EXTRA = json.loads(ALIAS_FILE.read_text(encoding="utf-8")) if ALIAS_FILE.exists() else {}


def norm(text):
    return re.sub(r"[\W_]+", "", str(text).lower())


def aliases(key):
    return {norm(v) for v in ENGLISH.get(key, []) + EXTRA.get(key, []) + [key]}


def canonical(name):
    keys = ["ece", "wt", "canal", "temp", "clay", "depth", "ph"]
    return next((k for k in keys if norm(name) in aliases(k)), norm(name))


def read_table(file, sheet, strict=False):
    file.seek(0)
    if file.name.lower().endswith("csv"):
        try:
            return pd.read_csv(file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="cp1256")
    book = pd.ExcelFile(file)
    found = next((n for n in book.sheet_names if norm(n) in aliases(sheet)), None)
    if found is None:
        if strict:
            return None
        found = book.sheet_names[0]
    return book.parse(found)


def number(value):
    if value is None or pd.isna(value) or str(value).strip() == "":
        return None
    return float(value)


def flag(value, default):
    if value is None or pd.isna(value):
        return default
    return norm(value) in aliases("yes")


def valid_shape(a, b, c, d):
    if (a is None) != (b is None) or (c is None) != (d is None):
        return False
    if a is None and c is None:
        return False
    if (a is not None and a >= b) or (c is not None and c >= d):
        return False
    return b is None or c is None or b <= c


def make_item(label, a, b, c, d, weight, critical, use, advice):
    if not valid_shape(a, b, c, d):
        raise ValueError(f"{label}: use a<b<=c<d, filled in pairs.")
    nums = [v for v in (a, b, c, d) if v is not None]
    span = (max(nums) - min(nums)) or max(abs(nums[0]), 1)
    return {"key": canonical(label), "label": label, "a": a, "b": b, "c": c, "d": d,
            "w": weight, "critical": critical, "use": use, "advice": advice,
            "lo": min(nums) - span if min(nums) < 0 else 0.0, "hi": max(nums) + span}


def clean_requirements(df):
    rename = {col: h for col in df.columns for h in HEADERS if norm(col) in aliases(h)}
    df = df.rename(columns=rename)
    missing = [h for h in ["criterion", "a", "b", "c", "d"] if h not in df.columns]
    if missing:
        raise ValueError(f"Requirements table is missing columns: {missing}")
    if "crop" not in df.columns:
        df["crop"] = "Default"
    df["crop"] = df["crop"].ffill().fillna("Default").astype(str).str.strip()
    return df.dropna(subset=["criterion"])


def parse_crop(df, crop):
    items = []
    for _, row in df[df["crop"] == crop].iterrows():
        advice = row.get("advice")
        items.append(make_item(
            str(row["criterion"]).strip(), *(number(row[p]) for p in "abcd"),
            number(row.get("weight")), flag(row.get("knockout"), False),
            flag(row.get("include"), True), "" if pd.isna(advice) else str(advice)))
    if len({i["key"] for i in items}) != len(items):
        raise ValueError("A criterion is repeated for this crop.")
    weights = [i["w"] for i in items]
    if all(w is None for w in weights):
        weights = [1.0] * len(items)
    if any(w is None or w < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("Fill all weights with positive numbers, or leave all blank.")
    for item, w in zip(items, weights):
        item["w"] = w / sum(weights)
    return items


def requirements_book(rows):
    buf = io.BytesIO()
    readings = ["Lat", "Lon", "ECe_dS_m", "WT_cm", "Canal_Dist_m", "Temp_C",
                "Clay_Pct", "Soil_Depth_cm", "pH"]
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(columns=readings).to_excel(writer, sheet_name="Readings", index=False)
        pd.DataFrame(rows, columns=HEADERS).to_excel(
            writer, sheet_name="Requirements", index=False)
    return buf.getvalue()


def cotton_trial():
    values = [
        ["ECe_dS_m", None, None, 7.7, 27, .320, "yes", "Leach salts and improve drainage."],
        ["WT_cm", 50, 120, None, None, .202, "yes", "Improve subsurface drainage."],
        ["Canal_Dist_m", None, None, 500, 3000, .188, "yes", "Assess water supply."],
        ["Temp_C", 20, 24, 28, 34, .120, "no", "Adjust the sowing date."],
        ["Clay_Pct", 5, 20, 50, 75, .075, "no", "Adjust irrigation intervals."],
        ["Soil_Depth_cm", 30, 80, None, None, .055, "no", "Check for hardpans."],
        ["pH", 5.5, 6.5, 8.2, 9.2, .040, "no", "Amend based on a soil test."],
    ]
    return [["Cotton", n, a, b, c, d, w, k, "yes", adv]
            for n, a, b, c, d, w, k, adv in values]


def read_vector(file):
    if file.name.lower().endswith(".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            zipfile.ZipFile(file).extractall(tmp)
            shp = next(Path(tmp).rglob("*.shp"), None)
            if shp is None:
                raise ValueError("No .shp file inside the ZIP.")
            gdf = gpd.read_file(shp)
    else:
        gdf = gpd.read_file(io.BytesIO(file.getvalue()))
    if gdf.crs is None:
        st.warning(f"{file.name} has no CRS; assuming EPSG:4326.")
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(UTM).geometry.union_all()


def fuzzy(x, a, b, c, d):
    mu = np.ones_like(x)
    if a is not None:
        mu = np.minimum(mu, np.clip((x - a) / (b - a), 0, 1))
    if c is not None:
        mu = np.minimum(mu, np.clip((d - x) / (d - c), 0, 1))
    return np.where(np.isnan(x), np.nan, mu)


def idw(xy, values, targets):
    ok = np.isfinite(values)
    if ok.sum() < 3:
        raise ValueError("Each criterion needs at least 3 valid points.")
    dist, idx = cKDTree(xy[ok]).query(targets, k=min(12, ok.sum()))
    weights = 1 / np.maximum(dist, 1e-6) ** 2
    return (weights * values[ok][idx]).sum(1) / weights.sum(1)


def ahp(matrix):
    n = len(matrix)
    full = np.triu(matrix, 1) + np.eye(n)
    rows, cols = np.tril_indices(n, -1)
    full[rows, cols] = 1 / full[cols, rows]
    values, vectors = np.linalg.eig(full)
    i = np.argmax(values.real)
    w = np.abs(vectors[:, i].real)
    ri = [0, 0, 0, .58, .9, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49,
          1.51, 1.48, 1.56, 1.57, 1.59]
    cr = (values[i].real - n) / (n - 1) / ri[n] if n > 2 else 0
    return w / w.sum(), cr


def base_map():
    fmap = folium.Map(location=[26.8, 30.8], zoom_start=6, tiles=None)
    folium.TileLayer(SATELLITE, attr="Esri", name="Satellite").add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="Streets", show=False).add_to(fmap)
    return fmap


def make_figure(r, geom):
    fig = Figure(figsize=(8.27, 8))
    ax = fig.subplots()
    rows, cols = r["cls"].shape
    extent = [r["x0"], r["x0"] + cols * r["res"], r["y0"] - rows * r["res"], r["y0"]]
    ax.imshow(np.ma.masked_less(r["cls"], 0), cmap=ListedColormap(COLORS),
              vmin=-.5, vmax=4.5, extent=extent, interpolation="nearest")
    for part in getattr(geom, "geoms", [geom]):
        ax.plot(*part.exterior.xy, color="black", lw=1)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(CLASSES, COLORS)][::-1],
              loc="upper left", bbox_to_anchor=(1, 1))
    ax.annotate("N", xy=(.95, .97), xytext=(.95, .87), xycoords="axes fraction",
                ha="center", arrowprops={"arrowstyle": "->"})
    ax.set(title="Land Suitability Map (UTM 36N)", xlabel="Easting (m)",
           ylabel="Northing (m)", aspect="equal")
    ax.ticklabel_format(style="plain")
    return fig


def to_png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=250, bbox_inches="tight")
    return buf.getvalue()


def make_pdf(r, geom, areas, weights, advice, crop):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(make_figure(r, geom), bbox_inches="tight")
        for title, df in [("Area by class", areas), ("Weights", weights)]:
            fig = Figure(figsize=(8.27, 11.69))
            ax = fig.subplots()
            ax.axis("off")
            ax.set_title(f"{crop}: {title}")
            ax.table(cellText=df.round(3).values, colLabels=df.columns, loc="upper center")
            pdf.savefig(fig)
        fig = Figure(figsize=(8.27, 11.69))
        fig.text(.08, .93, "Recommendations", fontsize=14)
        fig.text(.08, .89, "\n\n".join(advice), va="top", wrap=True, fontsize=10)
        pdf.savefig(fig)
    return buf.getvalue()


def make_tif(r):
    data = np.stack([r["si"], r["cls"], r["lim"]]).astype("float32")
    data[:, r["cls"] < 0] = -9999
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", count=3, dtype="float32", nodata=-9999,
                      height=data.shape[1], width=data.shape[2], crs=f"EPSG:{UTM}",
                      transform=from_origin(r["x0"], r["y0"], r["res"], r["res"])) as dst:
            dst.write(data)
            dst.descriptions = ("SI", "Class 0=N2..4=S1", "Limiting factor")
        return mem.read()


st.set_page_config(page_title="Land Suitability Analysis", layout="wide")
S = st.session_state
S.setdefault("nonce", 0)
S.setdefault("ver", 0)
S.setdefault("crit", [])


def key(name):
    return f"{name}_{S.nonce}_{S.ver}"


def bind(widget_key, value):
    if widget_key not in S:
        S[widget_key] = value
    return widget_key


def reset():
    nonce = S.nonce + 1
    S.clear()
    S.nonce = nonce


def add_criterion():
    try:
        name = S[key("new_name")].strip()
        values = [number(v) for v in S[key("new_bp")].split(",")]
        a, b, c, d = values
        item = make_item(name, a, b, c, d, .05, False, True, "")
        if not item["key"] or item["key"] in [i["key"] for i in S.crit]:
            raise ValueError
        S.crit.append(item)
    except ValueError:
        S.add_error = "Use a unique name and a,b,c,d (e.g. ,,5,10)."


with st.sidebar:
    st.header("Data input")
    table = st.file_uploader("Field readings", ["xlsx", "csv"], key=f"tbl_{S.nonce}")
    req_file = st.file_uploader("Crop requirements (or a sheet in the readings file)",
                                ["xlsx", "csv"], key=f"req_{S.nonce}")
    st.download_button("Download Excel template", requirements_book(cotton_trial()),
                       "lsa_template.xlsx")
    aoi = st.file_uploader("AOI (.zip / .geojson)", ["zip", "geojson"], key=f"aoi_{S.nonce}")
    canals = st.file_uploader("Canals override (optional)", ["zip", "geojson"],
                              key=f"can_{S.nonce}")
    temp_tif = st.file_uploader("Temperature GeoTIFF override (optional)", ["tif", "tiff"],
                                key=f"tmp_{S.nonce}")
    res = st.number_input("Cell size (m)", 5, 500, 10, key=f"res_{S.nonce}")

    st.header("Crop and criteria")
    crop, requirements = None, None
    try:
        source = req_file or table
        if source:
            raw_req = read_table(source, "requirements", strict=req_file is None) \
                if req_file or source.name.lower().endswith("xlsx") else None
            if raw_req is not None:
                requirements = clean_requirements(raw_req)
        if requirements is not None:
            crop = st.selectbox("Crop", list(requirements["crop"].unique()),
                                key=f"crop_{S.nonce}_{source.file_id}")
            signature = (source.file_id, crop)
            if S.get("signature") != signature:
                S.crit = parse_crop(requirements, crop)
                S.signature = signature
                S.ver += 1
        else:
            S.crit = []
            S.pop("signature", None)
    except Exception as error:
        S.crit, crop = [], None
        S.pop("signature", None)
        st.error(f"Requirements error: {error}")

    active = []
    for i, item in enumerate(S.crit):
        k = item["key"]
        with st.expander(item["label"]):
            item["use"] = st.checkbox("Include", key=bind(key(f"use_{k}"), item["use"]))
            item["critical"] = st.checkbox(
                "Knock-out", key=bind(key(f"ko_{k}"), item["critical"]))
            item["w"] = st.slider("Weight", 0.0, 1.0, step=.001, format="%.3f",
                                  key=bind(key(f"w_{k}"), float(item["w"])))
            for p in "abcd":
                if item[p] is not None:
                    item[p] = st.slider(p, float(item["lo"]), float(item["hi"]),
                                        key=bind(key(f"{p}_{k}"), float(item[p])))
            if st.button("Delete criterion", key=key(f"del_{k}")):
                S.crit.pop(i)
                S.ver += 1
                st.rerun()
        if item["use"]:
            active.append(item)
    if crop:
        with st.expander("Add criterion"):
            st.text_input("Name", key=key("new_name"))
            st.text_input("Breakpoints a,b,c,d", key=key("new_bp"))
            st.button("Add", on_click=add_criterion)
            if "add_error" in S:
                st.error(S.pop("add_error"))

main, side = st.columns([4, 1])
with side:
    st.subheader("Manage")
    st.button("Delete / Reset Session", on_click=reset)

with main:
    st.title("Land Suitability Analysis")
    if not table or not active:
        st.info("Upload field readings and crop requirements.")
        st_folium(base_map(), height=600, use_container_width=True,
                  returned_objects=[], key=f"base_{S.nonce}")
        st.stop()
    st.caption(f"Crop: {crop}")
    try:
        df = read_table(table, "readings")
        columns = ["-"] + list(df.columns)

        def pick(k, label):
            names = aliases(k) | {norm(label)}
            found = next((c for c in df.columns if norm(c) in names), "-")
            return st.selectbox(label, columns, columns.index(found),
                                key=f"map_{k}_{table.file_id}_{S.nonce}")

        with st.expander("Column mapping"):
            coords = {k: pick(k, k.upper()) for k in ["lat", "lon", "x", "y"]}
            mapping = {c["key"]: pick(c["key"], c["label"]) for c in active}

        report = []
        for field, column in {**coords, **mapping}.items():
            if column != "-":
                values = pd.to_numeric(df[column], errors="coerce")
                report.append({"Field": field, "Column": str(column),
                               "Valid": int(values.count()),
                               "Missing %": round(values.isna().mean() * 100, 1),
                               "Min": values.min(), "Max": values.max()})
        with st.expander("Data quality report"):
            st.dataframe(pd.DataFrame(report), hide_index=True)

        geographic = "-" not in (coords["lat"], coords["lon"])
        names = ("lon", "lat") if geographic else ("x", "y")
        if "-" in [coords[n] for n in names]:
            raise ValueError("Map Lat/Lon or X/Y columns.")
        pts = np.column_stack([pd.to_numeric(df[coords[n]], errors="coerce") for n in names])
        keep = np.isfinite(pts).all(1)
        df, pts = df[keep], pts[keep]
        if len(pts) < 3:
            raise ValueError("At least 3 points with coordinates are required.")
        if geographic:
            pts = np.column_stack(Transformer.from_crs(4326, UTM, always_xy=True)
                                  .transform(pts[:, 0], pts[:, 1]))

        geom = (read_vector(aoi) if aoi
                else shapely.MultiPoint(pts).convex_hull.buffer(50))
        xmin, ymin, xmax, ymax = geom.bounds
        step = max(res, np.sqrt((xmax - xmin) * (ymax - ymin) / 3e6))
        if step > res:
            st.warning(f"Large area: cell size raised to {step:.0f} m.")
        xs = np.arange(xmin + step / 2, xmax, step)
        ys = np.arange(ymax - step / 2, ymin, -step)
        X, Y = np.meshgrid(xs, ys)
        inside = shapely.contains_xy(geom, X, Y)
        cells = np.column_stack((X[inside], Y[inside]))

        mus = []
        for c in active:
            k = c["key"]
            if not valid_shape(*(c[p] for p in "abcd")):
                raise ValueError(f"{c['label']}: breakpoints must be a<b<=c<d.")
            if k == "canal" and canals:
                lines = shapely.segmentize(read_vector(canals), step)
                values = cKDTree(shapely.get_coordinates(lines)).query(cells)[0]
            elif k == "temp" and temp_tif:
                with MemoryFile(temp_tif.getvalue()) as mem, mem.open() as src:
                    tx, ty = Transformer.from_crs(UTM, src.crs, always_xy=True).transform(
                        cells[:, 0], cells[:, 1])
                    sampled = np.ma.stack(list(src.sample(zip(tx, ty), masked=True)))
                    values = sampled[:, 0].astype(float).filled(np.nan)
            else:
                if mapping[k] == "-":
                    raise ValueError(f"Map a column for {c['label']}, or exclude it.")
                values = idw(pts, pd.to_numeric(df[mapping[k]], errors="coerce")
                             .to_numpy(float), cells)
            mus.append(fuzzy(values, *(c[p] for p in "abcd")))

        w = np.array([c["w"] for c in active])
        if w.sum() == 0:
            raise ValueError("Weights cannot all be zero.")
        w = w / w.sum()
        mu = np.array(mus)
        valid = np.isfinite(mu).all(0)
        if not valid.any():
            raise ValueError("No valid cells inside the boundary.")
        mu = np.where(valid, mu, 1)
        si = np.exp(w @ np.log(np.maximum(mu, .01))) * 100
        critical = np.array([c["critical"] for c in active])
        si = np.where((mu[critical] < .2).any(0), np.minimum(si, 59.9), si)
        cls = np.digitize(si, [20, 40, 60, 80])
        lim = np.where(mu.min(0) < .999, mu.argmin(0) + 1, 0)

        def grid(values):
            out = np.full(X.shape, -1.0)
            out[inside] = np.where(valid, values, -1)
            return out

        r = {"si": grid(si), "cls": grid(cls).astype(int), "lim": grid(lim).astype(int),
             "x0": xmin, "y0": ymax, "res": step}
    except Exception as error:
        st.error(f"Analysis failed: {error}")
        st.stop()

    total = valid.sum()
    counts = np.bincount(cls[valid], minlength=5)
    areas = pd.DataFrame({"Class": CLASSES, "Feddan": counts * step ** 2 / FEDDAN,
                          "Hectare": counts * step ** 2 / 1e4,
                          "Percent": counts / total * 100}).iloc[::-1]
    labels = ["None"] + [c["label"] for c in active]
    sub = pd.DataFrame({"Class": np.array(CLASSES)[cls[valid]],
                        "Limiting factor": np.array(labels)[lim[valid]]})
    sub = sub.value_counts().reset_index(name="cells")
    sub["Feddan"] = sub.pop("cells") * step ** 2 / FEDDAN

    k1, k2, k3 = st.columns(3)
    k1.metric("Area (feddan)", f"{total * step ** 2 / FEDDAN:,.1f}")
    k2.metric("Mean SI", f"{si[valid].mean():.1f}")
    k3.metric("Suitable S1+S2", f"{counts[3:].sum() / total:.1%}")

    opacity = st.slider("Opacity", 0.0, 1.0, .7)
    to_ll = Transformer.from_crs(UTM, 4326, always_xy=True)
    to_utm = Transformer.from_crs(4326, UTM, always_xy=True)
    boundary = gpd.GeoSeries([geom], crs=UTM).to_crs(4326)
    west, south, east, north = boundary.total_bounds
    lon, lat = np.meshgrid(np.linspace(west, east, 800), np.linspace(north, south, 800))
    px_, py_ = to_utm.transform(lon, lat)
    col = ((px_ - xmin) // step).astype(int)
    row = ((ymax - py_) // step).astype(int)
    ok = (col >= 0) & (col < len(xs)) & (row >= 0) & (row < len(ys))
    view = np.full(lon.shape, -1)
    view[ok] = r["cls"][row[ok], col[ok]]
    palette = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255] for h in COLORS]
                       + [[0, 0, 0, 0]], dtype=np.uint8)

    legend = " &nbsp; ".join(f"<span style='color:{c}'>&#9632;</span> {n}"
                             for n, c in zip(CLASSES[::-1], COLORS[::-1]))
    fmap = base_map()
    folium.raster_layers.ImageOverlay(palette[view], [[south, west], [north, east]],
                                      opacity=opacity, mercator_project=True,
                                      name="Suitability").add_to(fmap)
    folium.GeoJson(boundary.__geo_interface__, name="Boundary",
                   style_function=lambda _: {"color": "red", "fill": False}).add_to(fmap)
    for x, y in zip(*to_ll.transform(pts[:, 0], pts[:, 1])):
        folium.CircleMarker([y, x], radius=2, color="white").add_to(fmap)
    fmap.fit_bounds([[south, west], [north, east]])
    folium.LayerControl().add_to(fmap)
    clicked = st_folium(fmap, height=600, use_container_width=True,
                        returned_objects=["last_clicked"], key=f"map_view_{S.nonce}")
    st.markdown(legend, unsafe_allow_html=True)

    if clicked and clicked.get("last_clicked"):
        p = clicked["last_clicked"]
        x, y = to_utm.transform(p["lng"], p["lat"])
        i, j = int((ymax - y) // step), int((x - xmin) // step)
        if 0 <= i < len(ys) and 0 <= j < len(xs) and r["cls"][i, j] >= 0:
            st.info(f"SI {r['si'][i, j]:.1f} | {CLASSES[r['cls'][i, j]]} | "
                    f"Limiting factor: {labels[r['lim'][i, j]]}")

    st.dataframe(areas.round(2), hide_index=True)
    c1, c2 = st.columns(2)
    colors = dict(zip(CLASSES, COLORS))
    c1.plotly_chart(px.pie(areas, names="Class", values="Feddan", color="Class",
                           color_discrete_map=colors))
    c2.plotly_chart(px.bar(areas, x="Class", y="Feddan", text_auto=".1f", color="Class",
                           color_discrete_map=colors))
    st.subheader("Subclasses")
    st.dataframe(sub.round(2), hide_index=True)

    st.subheader("Recommendations")
    share = np.bincount(lim[valid], minlength=len(labels)) / total
    advice = [f"{labels[i]} ({share[i]:.0%} of area): "
              + (active[i - 1]["advice"] or "Field assessment is recommended.")
              for i in np.argsort(share)[::-1] if i and share[i] >= .05]
    advice = advice or ["No dominant limiting factor."]
    for line in advice:
        st.write(f"- {line}")

    with st.expander("Advanced: AHP pairwise matrix"):
        st.caption("Edit values above the diagonal (Saaty 1/9 to 9).")
        short = [c["label"] for c in active]
        ratio = np.where(w > 0, w, .001)
        start = pd.DataFrame(ratio[:, None] / ratio[None, :], index=short, columns=short)
        if len(active) <= 15:
            matrix = st.data_editor(start, key=key("ahp" + "".join(short))).to_numpy(float)
            if (matrix[np.triu_indices(len(active), 1)] > 0).all():
                new_w, cr = ahp(matrix)
                st.write(f"CR = {cr:.3f}")

                def apply_weights(items=active, values=new_w):
                    for item, value in zip(items, values):
                        item["w"] = float(value)
                    S.ver += 1

                st.button("Apply weights", disabled=cr >= .1, on_click=apply_weights)
            else:
                st.error("All values must be positive.")

weights = pd.DataFrame({"Criterion": [c["label"] for c in active], "Weight": w})
current = [[crop, c["label"], c["a"], c["b"], c["c"], c["d"], c["w"],
            "yes" if c["critical"] else "no", "yes" if c["use"] else "no", c["advice"]]
           for c in S.crit]
with side:
    st.subheader("Save As")
    st.download_button("Requirements (xlsx)", requirements_book(current),
                       "requirements.xlsx")
    st.download_button("GeoTIFF", make_tif(r), "suitability.tif")
    st.download_button("Areas CSV", areas.to_csv(index=False), "areas.csv")
    st.download_button("HTML map", fmap.get_root().render(), "map.html")
    if st.button("Export map (PNG)"):
        st.download_button("Download PNG", to_png(make_figure(r, geom)), "map.png")
    if st.button("Generate PDF Report"):
        st.download_button("Download PDF",
                           make_pdf(r, geom, areas, weights, advice, crop), "report.pdf")
