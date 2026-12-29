import io, json, re, tempfile, zipfile
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import rasterio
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
# key, label, a, b, c, d, weight, critical, slider_min, slider_max
DEFAULTS = [
    ["ece", "Salinity ECe (dS/m)", None, None, 7.7, 27.0, .320, True, 0, 40],
    ["wt", "Water table (cm)", 50, 120, None, None, .202, True, 0, 300],
    ["canal", "Canal distance (m)", None, None, 500, 3000, .188, True, 0, 6000],
    ["temp", "Summer temp (C)", 20, 24, 28, 34, .120, False, 10, 50],
    ["clay", "Clay (%)", 5, 20, 50, 75, .075, False, 0, 100],
    ["depth", "Soil depth (cm)", 30, 80, None, None, .055, False, 0, 200],
    ["ph", "Soil pH", 5.5, 6.5, 8.2, 9.2, .040, False, 3, 11],
]
FIELDS = ["key", "label", "a", "b", "c", "d", "w", "critical", "lo", "hi"]
ENGLISH = {
    "lat": ["lat", "latitude"], "lon": ["lon", "long", "longitude"],
    "x": ["x_utm", "x", "easting"], "y": ["y_utm", "y", "northing"],
    "ece": ["ece_ds_m", "ece", "salinity"], "wt": ["wt_cm", "water_table"],
    "canal": ["canal_dist_m", "canal_distance"], "temp": ["temp_c", "temperature"],
    "clay": ["clay_pct", "clay"], "depth": ["soil_depth_cm", "soil_depth"],
    "ph": ["ph", "soil_ph"],
}
ADVICE = {
    "ece": "Apply leaching with adequate drainage; test water quality.",
    "wt": "Improve subsurface drainage and avoid over-irrigation.",
    "canal": "Line or extend canals, or assess a supplementary water source.",
    "temp": "Adjust sowing date and irrigation scheduling to limit heat stress.",
    "clay": "Adjust irrigation intervals; add organic matter.",
    "depth": "Check for hardpans; consider subsoiling.",
    "ph": "Apply amendments based on a soil test (e.g. sulfur or gypsum).",
}


def norm(text):
    return re.sub(r"[\W_]+", "", str(text).lower())


def aliases(key, label):
    path = Path(__file__).with_name("column_aliases.json")
    extra = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {norm(v) for v in ENGLISH.get(key, []) + extra.get(key, []) + [key, label]}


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
    upper = np.triu(matrix, 1)
    full = upper + np.eye(n)
    rows, cols = np.tril_indices(n, -1)
    full[rows, cols] = 1 / upper[cols, rows]
    values, vectors = np.linalg.eig(full)
    i = np.argmax(values.real)
    w = np.abs(vectors[:, i].real)
    ri = [0, 0, 0, .58, .9, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49,
          1.51, 1.48, 1.56, 1.57, 1.59]
    cr = (values[i].real - n) / (n - 1) / ri[n] if n > 2 else 0
    return w / w.sum(), cr


def make_figure(r, geom):
    fig = Figure(figsize=(8.27, 8))
    ax = fig.subplots()
    x0, y0 = r["x0"], r["y0"]
    rows, cols = r["cls"].shape
    extent = [x0, x0 + cols * r["res"], y0 - rows * r["res"], y0]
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
    fig.tight_layout()
    return fig


def to_bytes(fig, fmt):
    buf = io.BytesIO()
    fig.savefig(buf, format=fmt, dpi=250, bbox_inches="tight")
    return buf.getvalue()


def make_pdf(r, geom, areas, weights, advice, crop):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(make_figure(r, geom))
        for title, df in [("Area by class", areas), ("AHP weights", weights)]:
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


st.set_page_config(page_title="Cotton LSA", layout="wide")
S = st.session_state
S.setdefault("nonce", 0)
S.setdefault("ver", 0)
S.setdefault("crit", [dict(zip(FIELDS, row)) for row in DEFAULTS])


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


def load_preset(widget):
    if S[widget]:
        data = json.load(S[widget])
        S.crit, S.crop = data["criteria"], data["crop"]
        S.ver += 1


def add_criterion():
    try:
        name = S[key("new_name")].strip()
        a, b, c, d = [float(v) if v.strip() else None
                      for v in S[key("new_bp")].split(",")]
        nums = [v for v in (a, b, c, d) if v is not None]
        slug = norm(name)
        if (not slug or not nums or (a is None) != (b is None)
                or (c is None) != (d is None) or nums != sorted(set(nums))
                or slug in [item["key"] for item in S.crit]):
            raise ValueError
        span = (max(nums) - min(nums)) or max(abs(nums[0]), 1)
        low = min(0, min(nums) - span) if min(nums) < 0 else 0
        S.crit.append(dict(zip(FIELDS, [slug, name, a, b, c, d, .05, False,
                                        low, max(nums) + span])))
    except ValueError:
        S.add_error = "Use a unique name and increasing a,b,c,d (e.g. ,,5,10)."


with st.sidebar:
    st.header("Data input")
    table = st.file_uploader("Field readings", ["xlsx", "csv"], key=f"tbl_{S.nonce}")
    aoi = st.file_uploader("AOI (.zip / .geojson)", ["zip", "geojson"], key=f"aoi_{S.nonce}")
    canals = st.file_uploader("Canals override (optional)", ["zip", "geojson"],
                              key=f"can_{S.nonce}")
    temp_tif = st.file_uploader("Temperature GeoTIFF override (optional)", ["tif", "tiff"],
                                key=f"tmp_{S.nonce}")
    res = st.number_input("Cell size (m)", 5, 500, 10, key=f"res_{S.nonce}")

    st.header("Criteria")
    crop = st.text_input("Crop preset name",
                         key=bind(key("crop"), S.get("crop", "Egyptian Cotton")))
    S.crop = crop
    st.file_uploader("Load preset", ["json"], key=key("preset"),
                     on_change=load_preset, args=(key("preset"),))
    active = []
    for i, item in enumerate(S.crit):
        k = item["key"]
        with st.expander(item["label"]):
            item["use"] = st.checkbox(
                "Include", key=bind(key(f"use_{k}"), item.get("use", True)))
            item["critical"] = st.checkbox(
                "Knock-out", key=bind(key(f"ko_{k}"), bool(item["critical"])))
            item["w"] = st.slider(
                "Weight", 0.0, 1.0, step=.001, format="%.3f",
                key=bind(key(f"w_{k}"), float(item["w"])))
            for p in "abcd":
                if item[p] is not None:
                    item[p] = st.slider(
                        p, float(item["lo"]), float(item["hi"]),
                        key=bind(key(f"{p}_{k}"), float(item[p])))
            if st.button("Delete criterion", key=key(f"del_{k}")):
                S.crit.pop(i)
                S.ver += 1
                st.rerun()
        if item["use"]:
            active.append(item)
    with st.expander("Add criterion"):
        st.text_input("Name", key=key("new_name"))
        st.text_input("Breakpoints a,b,c,d", key=key("new_bp"))
        st.button("Add", on_click=add_criterion)
        if "add_error" in S:
            st.error(S.pop("add_error"))
    st.download_button("Save preset", json.dumps({"crop": crop, "criteria": S.crit}),
                       "preset.json")
    st.button("Re-run Analysis")

main, side = st.columns([4, 1])
with side:
    st.subheader("Manage")
    st.button("Delete / Reset Session", on_click=reset)

with main:
    st.title(f"Land Suitability Analysis: {crop}")
    if not table or not active:
        st.info("Upload field readings and include at least one criterion.")
        st.stop()
    try:
        table.seek(0)
        if table.name.lower().endswith("csv"):
            try:
                df = pd.read_csv(table, encoding="utf-8-sig")
            except UnicodeDecodeError:
                table.seek(0)
                df = pd.read_csv(table, encoding="cp1256")
        else:
            df = pd.read_excel(table)
        columns = ["-"] + list(df.columns)

        def pick(k, label):
            found = next((c for c in df.columns if norm(c) in aliases(k, label)), "-")
            return st.selectbox(label, columns, columns.index(found),
                                key=f"map_{k}_{table.name}_{S.nonce}")

        with st.expander("Column mapping"):
            coords = {k: pick(k, k.upper()) for k in ["lat", "lon", "x", "y"]}
            mapping = {c["key"]: pick(c["key"], c["label"]) for c in active}

        report = []
        for field, column in {**coords, **mapping}.items():
            if column != "-":
                values = pd.to_numeric(df[column], errors="coerce")
                report.append({"Field": field, "Column": column,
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

        raw, mus = [], []
        for c in active:
            k = c["key"]
            points = [c[p] for p in "abcd" if c[p] is not None]
            if points != sorted(set(points)):
                raise ValueError(f"{c['label']}: breakpoints must increase (a<b<=c<d).")
            if k == "canal" and canals:
                lines = shapely.segmentize(read_vector(canals), step)
                values = cKDTree(shapely.get_coordinates(lines)).query(cells)[0]
            elif k == "temp" and temp_tif:
                with MemoryFile(temp_tif.getvalue()) as mem, mem.open() as src:
                    tx, ty = Transformer.from_crs(UTM, src.crs, always_xy=True).transform(
                        cells[:, 0], cells[:, 1])
                    values = np.array([v[0] for v in src.sample(
                        zip(tx, ty), masked=True)], dtype=object)
                    values = np.array([np.nan if np.ma.is_masked(v) else v
                                       for v in values], dtype=float)
            else:
                if mapping[k] == "-":
                    raise ValueError(f"Map a column for {c['label']}, or exclude it.")
                values = idw(pts, pd.to_numeric(df[mapping[k]], errors="coerce").to_numpy(float),
                             cells)
            raw.append(values)
            mus.append(fuzzy(values, *(c[p] for p in "abcd")))

        w = np.array([c["w"] for c in active])
        if w.sum() == 0:
            raise ValueError("Weights cannot all be zero.")
        w = w / w.sum()
        mu = np.array(mus)
        valid = np.isfinite(mu).all(0)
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
    if total == 0:
        st.error("No valid cells inside the boundary.")
        st.stop()
    area = total * step ** 2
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
    k1.metric("Area (feddan)", f"{area / FEDDAN:,.1f}")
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

    fmap = folium.Map(tiles=None)
    folium.TileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/"
                     "World_Imagery/MapServer/tile/{z}/{y}/{x}",
                     attr="Esri", name="Satellite").add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="Streets", show=False).add_to(fmap)
    folium.raster_layers.ImageOverlay(palette[view], [[south, west], [north, east]],
                                      opacity=opacity, mercator_project=True,
                                      name="Suitability").add_to(fmap)
    folium.GeoJson(boundary.__geo_interface__, name="Boundary",
                   style_function=lambda _: {"color": "red", "fill": False}).add_to(fmap)
    for x, y in zip(*to_ll.transform(pts[:, 0], pts[:, 1])):
        folium.CircleMarker([y, x], radius=2, color="white").add_to(fmap)
    legend = "".join(f"<span style='color:{c}'>&#9632;</span> {n}<br>"
                     for n, c in zip(CLASSES[::-1], COLORS[::-1]))
    fmap.get_root().html.add_child(folium.Element(
        "<div style='position:fixed;bottom:30px;left:20px;z-index:9999;"
        f"background:white;color:black;padding:8px'>{legend}</div>"))
    fmap.fit_bounds([[south, west], [north, east]])
    folium.LayerControl().add_to(fmap)
    clicked = st_folium(fmap, height=600, use_container_width=True,
                        returned_objects=["last_clicked"], key=f"map_view_{S.nonce}")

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
              + ADVICE.get(active[i - 1]["key"], "Field assessment is recommended.")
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
            edited = st.data_editor(start, key=key("ahp" + "".join(short)))
            matrix = edited.to_numpy(float)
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
with side:
    st.subheader("Save As")
    st.download_button("GeoTIFF", make_tif(r), "suitability.tif")
    st.download_button("Areas CSV", areas.to_csv(index=False), "areas.csv")
    st.download_button("HTML map", fmap.get_root().render(), "map.html")
    if st.button("Export map (PNG)"):
        st.download_button("Download PNG",
                           to_bytes(make_figure(r, geom), "png"), "map.png")
    if st.button("Generate PDF Report"):
        st.download_button("Download PDF",
                           make_pdf(r, geom, areas, weights, advice, crop), "report.pdf")