import io, json, re, tempfile, zipfile
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import shapely
import streamlit as st
from folium.plugins import Draw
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
HERE = Path(__file__).parent


def load_json(name):
    path = HERE / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


EXTRA, TR = load_json("column_aliases.json"), load_json("translations.json")
ENGLISH = {
    "lat": ["latitude"], "lon": ["long", "longitude"],
    "x": ["x_utm", "easting"], "y": ["y_utm", "northing"],
    "ece": ["ece_ds_m", "salinity"], "wt": ["wt_cm", "water_table"],
    "canal": ["canal_dist_m"], "temp": ["temp_c"], "clay": ["clay_pct"],
    "depth": ["soil_depth_cm"], "ph": ["soil_ph"], "yes": ["y", "true", "1", "10"],
}
HEADERS = ["crop", "criterion", "a", "b", "c", "d", "weight",
           "knockout", "include", "advice", "advice_ar"]


def norm(text):
    return re.sub(r"[\W_]+", "", str(text).lower())


def aliases(key):
    return {norm(v) for v in ENGLISH.get(key, []) + EXTRA.get(key, []) + [key]}


def canonical(name):
    keys = ["ece", "wt", "canal", "temp", "clay", "depth", "ph"]
    return next((k for k in keys if norm(name) in aliases(k)), norm(name))


def t(text):
    return TR.get(text, text) if st.session_state.lang == "ar" else text


def read_table(file, sheet):
    file.seek(0)
    if file.name.lower().endswith("csv"):
        try:
            return pd.read_csv(file, encoding="utf-8-sig")
        except UnicodeDecodeError:
            file.seek(0)
            return pd.read_csv(file, encoding="cp1256")
    book = pd.ExcelFile(file)
    found = next((n for n in book.sheet_names if norm(n) in aliases(sheet)), None)
    return book.parse(found or book.sheet_names[0])


def parse_crop(df, crop):
    items = []
    for _, row in df[df["crop"] == crop].iterrows():
        a, b, c, d = (float(row[p]) if pd.notna(row[p]) else None for p in "abcd")
        if c is None:
            c = d = b
        if a is None:
            a = b = min(0.0, c)
        if not (a <= b <= c <= d) or (a == b and c == d):
            raise ValueError(f"{row['criterion']}: a<=b<=c<=d")

        def text(col, default=""):
            return str(row[col]) if col in row and pd.notna(row[col]) else default

        items.append({
            "key": canonical(row["criterion"]), "label": str(row["criterion"]).strip(),
            "a": a, "b": b, "c": c, "d": d, "w": float(text("weight", "1")),
            "critical": norm(text("knockout")) in aliases("yes"),
            "use": norm(text("include", "yes")) in aliases("yes"),
            "advice": text("advice"), "advice_ar": text("advice_ar")})
    total = sum(i["w"] for i in items)
    if total <= 0 or len({i["key"] for i in items}) != len(items):
        raise ValueError("Check weights and repeated criteria.")
    for item in items:
        item["w"] /= total
    return items


def workbook(rows):
    buf = io.BytesIO()
    cols = ["Lat", "Lon", "ECe_dS_m", "WT_cm", "Canal_Dist_m", "Temp_C",
            "Clay_Pct", "Soil_Depth_cm", "pH"]
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(columns=cols).to_excel(writer, sheet_name="Readings", index=False)
        pd.DataFrame(rows, columns=HEADERS).to_excel(
            writer, sheet_name="Requirements", index=False)
    return buf.getvalue()


def trial_rows():
    values = [("ECe_dS_m", 0, 0, 7.7, 27, .320, "yes"),
              ("WT_cm", 50, 120, 300, 300, .202, "yes"),
              ("Canal_Dist_m", 0, 0, 500, 3000, .188, "yes"),
              ("Temp_C", 20, 24, 28, 34, .120, "no"),
              ("Clay_Pct", 5, 20, 50, 75, .075, "no"),
              ("Soil_Depth_cm", 30, 80, 200, 200, .055, "no"),
              ("pH", 5.5, 6.5, 8.2, 9.2, .040, "no")]
    return [["Cotton", *v, "yes", "", ""] for v in values]


def read_vector(file):
    if file.name.lower().endswith(".zip"):
        with tempfile.TemporaryDirectory() as tmp:
            zipfile.ZipFile(file).extractall(tmp)
            gdf = gpd.read_file(next(Path(tmp).rglob("*.shp")))
    else:
        gdf = gpd.read_file(io.BytesIO(file.getvalue()))
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(UTM)


def fuzzy(x, a, b, c, d):
    mu = np.ones_like(x)
    if b > a:
        mu = np.minimum(mu, np.clip((x - a) / (b - a), 0, 1))
    if d > c:
        mu = np.minimum(mu, np.clip((d - x) / (d - c), 0, 1))
    return mu


def idw(xy, values, targets):
    ok = np.isfinite(values)
    if ok.sum() < 3:
        raise ValueError("Each criterion needs at least 3 valid points.")
    dist, idx = cKDTree(xy[ok]).query(targets, k=min(12, ok.sum()))
    w = 1 / np.maximum(dist, 1e-6) ** 2
    return (w * values[ok][idx]).sum(1) / w.sum(1)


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


def figure(cls, extent, geom):
    fig = Figure(figsize=(8.27, 8))
    ax = fig.subplots()
    ax.imshow(np.ma.masked_less(cls, 0), cmap=ListedColormap(COLORS),
              vmin=-.5, vmax=4.5, extent=extent, interpolation="nearest")
    for part in getattr(geom, "geoms", [geom]):
        ax.plot(*part.exterior.xy, color="black", lw=1)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(CLASSES, COLORS)],
              loc="upper left", bbox_to_anchor=(1, 1))
    ax.set(title="Land Suitability Map (UTM 36N)", aspect="equal")
    ax.ticklabel_format(style="plain")
    return fig


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=250, bbox_inches="tight")
    return buf.getvalue()


def pdf_report(fig, tables, advice):
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
        for title, df in tables:
            page = Figure(figsize=(11.69, 8.27))
            ax = page.subplots()
            ax.axis("off")
            ax.set_title(title)
            tab = ax.table(cellText=df.astype(str).values, colLabels=df.columns,
                           loc="upper center")
            tab.auto_set_column_width(range(len(df.columns)))
            pdf.savefig(page, bbox_inches="tight")
        page = Figure(figsize=(8.27, 11.69))
        page.text(.08, .93, "Recommendations\n\n" + "\n\n".join(advice),
                  va="top", wrap=True)
        pdf.savefig(page)
    return buf.getvalue()


def tif(layers, x0, y0, step):
    data = np.stack(layers).astype("float32")
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", count=len(layers), dtype="float32", nodata=-1,
                      height=data.shape[1], width=data.shape[2], crs=f"EPSG:{UTM}",
                      transform=from_origin(x0, y0, step, step)) as dst:
            dst.write(data)
        return mem.read()


st.set_page_config(page_title="Land Suitability Analysis", layout="wide")
S = st.session_state
for name, value in {"nonce": 0, "ver": 0, "draw_id": 0, "lang": "en",
                    "crit": [], "drawn": []}.items():
    S.setdefault(name, value)


def key(name):
    return f"{name}_{S.nonce}_{S.ver}"


def bind(widget_key, value):
    if widget_key not in S:
        S[widget_key] = value
    return widget_key


def reset():
    nonce, lang = S.nonce + 1, S.lang
    S.clear()
    S.nonce, S.lang = nonce, lang


def switch_language():
    S.lang = "ar" if S.lang == "en" else "en"
    S.ver += 1


def clear_drawing():
    S.drawn = []
    S.draw_id += 1


def upload(title, types, name):
    st.write(t(title))
    return st.file_uploader(title, types, key=f"{name}_{S.nonce}",
                            label_visibility="collapsed")


def show_name(item):
    return t(item["key"]) if S.lang == "ar" and item["key"] in TR else item["label"]


if S.lang == "ar":
    st.markdown("<style>.stMarkdown,h1,h2,h3,label,[data-testid='stCaptionContainer']"
                "{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)

with st.sidebar:
    st.button("English" if S.lang == "ar" else "العربية", on_click=switch_language)
    st.header(t("Data input"))
    table = upload("Field readings", ["xlsx", "csv"], "tbl")
    req_file = upload("Crop requirements (optional separate file)", ["xlsx", "csv"], "req")
    st.download_button(t("Download Excel template"), workbook(trial_rows()),
                       "lsa_template.xlsx")
    res = st.number_input(t("Cell size (m)"), 5, 500, 10, key=f"res_{S.nonce}")

    st.header(t("Study area"))
    modes = {"all": "All points", "draw": "Draw on map", "file": "Zones file"}
    mode = st.radio("mode", list(modes), format_func=lambda m: t(modes[m]),
                    key=f"mode_{S.nonce}", label_visibility="collapsed")
    zones, chosen = None, []
    if mode == "file":
        zfile = upload("Zones (.zip / .geojson)", ["zip", "geojson"], "aoi")
        if zfile:
            try:
                zones = read_vector(zfile)
                cols = [c for c in zones.columns if c != "geometry"]
                if cols:
                    col = st.selectbox(t("Zone name column"), cols)
                    names = zones[col].astype(str)
                else:
                    names = pd.Series(zones.index.astype(str), index=zones.index)
                chosen = st.multiselect(t("Select zones (empty = all)"), names.unique())
                if chosen:
                    zones = zones[names.isin(chosen)]
            except Exception as error:
                st.error(error)
    if mode == "draw":
        st.button(t("Clear drawing"), on_click=clear_drawing)

    st.header(t("Crop and criteria"))
    crop = None
    source = req_file or table
    if source and (req_file or source.name.lower().endswith("xlsx")):
        try:
            req = read_table(source, "requirements")
            req = req.rename(columns={c: h for c in req.columns for h in HEADERS
                                      if norm(c) in aliases(h)})
            if "crop" not in req:
                req["crop"] = "Default"
            req["crop"] = req["crop"].ffill().fillna("Default").astype(str)
            req = req.dropna(subset=["criterion"])
            crops = list(req["crop"].unique())
            index = crops.index(S.crop) if S.get("crop") in crops else 0
            crop = st.selectbox(t("Crop"), crops, index, key=key("crop_box"))
            S.crop = crop
            if S.get("signature") != (source.file_id, crop):
                S.crit = parse_crop(req, crop)
                S.signature = (source.file_id, crop)
                S.ver += 1
        except Exception as error:
            S.crit, crop = [], None
            S.pop("signature", None)
            st.error(f"Requirements: {error}")
    else:
        S.crit = []
        S.pop("signature", None)

    for item in S.crit:
        k = item["key"]
        with st.expander(show_name(item)):
            item["use"] = st.checkbox(t("Include"), key=bind(key(f"use_{k}"), item["use"]))
            item["critical"] = st.checkbox(
                t("Knock-out"), key=bind(key(f"ko_{k}"), item["critical"]))
            item["w"] = st.slider(t("Weight"), 0.0, 1.0, step=.001, format="%.3f",
                                  key=bind(key(f"w_{k}"), float(item["w"])))
            for col, p in zip(st.columns(2) * 2, "abcd"):
                item[p] = col.number_input(p, key=bind(key(f"{p}_{k}"), float(item[p])))
    active = [i for i in S.crit if i["use"]]

main, side = st.columns([4, 1])
with side:
    st.subheader(t("Manage"))
    st.button(t("Delete / Reset Session"), on_click=reset)

with main:
    st.title(t("Land Suitability Analysis"))
    slot = st.container()
    fmap = folium.Map(location=[26.8, 30.8], zoom_start=6, tiles=None)
    folium.TileLayer(SATELLITE, attr="Esri", name="Satellite").add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="Streets", show=False).add_to(fmap)
    if mode == "draw":
        Draw(draw_options={"polyline": False, "circle": False, "marker": False,
                           "circlemarker": False}).add_to(fmap)

    result = None
    if table and active:
        try:
            df = read_table(table, "readings")
            columns = ["-"] + list(df.columns)

            def pick(k, label):
                names = aliases(k) | {norm(label)}
                found = next((c for c in df.columns if norm(c) in names), "-")
                return st.selectbox(label, columns, columns.index(found),
                                    key=f"map_{k}_{table.file_id}")

            with slot.expander(t("Column mapping")):
                coords = {k: pick(k, k.upper()) for k in ["lat", "lon", "x", "y"]}
                mapping = {c["key"]: pick(c["key"], c["label"]) for c in active}
            missing = [c["label"] for c in active if mapping[c["key"]] == "-"]
            if missing:
                raise ValueError(f"Map or exclude: {', '.join(missing)}")
            with slot.expander(t("Data quality report")):
                st.dataframe(df[list(mapping.values())]
                             .apply(pd.to_numeric, errors="coerce").describe().T)

            geographic = "-" not in (coords["lat"], coords["lon"])
            names = ("lon", "lat") if geographic else ("x", "y")
            pts = np.column_stack(
                [pd.to_numeric(df[coords[n]], errors="coerce") for n in names])
            keep = np.isfinite(pts).all(1)
            df, pts = df[keep], pts[keep]
            if geographic:
                pts = np.column_stack(Transformer.from_crs(4326, UTM, always_xy=True)
                                      .transform(pts[:, 0], pts[:, 1]))
            hull = shapely.MultiPoint(pts).convex_hull.buffer(50)

            if mode == "draw" and S.drawn:
                shapes = [shapely.geometry.shape(g) for g in S.drawn]
                geom = gpd.GeoSeries(shapes, crs=4326).to_crs(UTM).union_all()
            elif mode == "file" and zones is not None:
                geom = zones.geometry.union_all()
            else:
                geom = hull
            if geom.difference(hull.buffer(500)).area > .1 * geom.area:
                slot.warning(t("Part of the area is far from the points; "
                               "results there are extrapolated."))

            xmin, ymin, xmax, ymax = geom.bounds
            step = max(res, np.sqrt((xmax - xmin) * (ymax - ymin) / 2e6))
            xs = np.arange(xmin + step / 2, xmax, step)
            ys = np.arange(ymax - step / 2, ymin, -step)
            X, Y = np.meshgrid(xs, ys)
            inside = shapely.contains_xy(geom, X, Y)
            if not inside.any():
                raise ValueError("The area is smaller than one cell.")
            cells = np.column_stack((X[inside], Y[inside]))

            raw = np.array([idw(pts, pd.to_numeric(df[mapping[c["key"]]], errors="coerce")
                                .to_numpy(float), cells) for c in active])
            if any(not (c["a"] <= c["b"] <= c["c"] <= c["d"]) for c in active):
                raise ValueError("Breakpoints must be a<=b<=c<=d.")
            mu = np.array([fuzzy(v, c["a"], c["b"], c["c"], c["d"])
                           for v, c in zip(raw, active)])
            w = np.array([c["w"] for c in active])
            if w.sum() <= 0:
                raise ValueError("Weights cannot all be zero.")
            w = w / w.sum()
            si = np.exp(w @ np.log(np.maximum(mu, .01))) * 100
            critical = np.array([c["critical"] for c in active])
            si = np.where((mu[critical] < .2).any(0), np.minimum(si, 59.9), si)
            cls = np.digitize(si, [20, 40, 60, 80])
            lim = np.where(mu.min(0) < .999, mu.argmin(0) + 1, 0)

            def grid(values):
                out = np.full(X.shape, -1.0)
                out[inside] = values
                return out

            g_si, g_cls, g_lim = grid(si), grid(cls).astype(int), grid(lim).astype(int)
            result = True
        except Exception as error:
            slot.error(f"Analysis failed: {error}")
    else:
        slot.info(t("Upload field readings and crop requirements."))

    if result:
        to_utm = Transformer.from_crs(4326, UTM, always_xy=True)
        boundary = gpd.GeoSeries([geom], crs=UTM).to_crs(4326)
        west, south, east, north = boundary.total_bounds
        lon, lat = np.meshgrid(np.linspace(west, east, 800),
                               np.linspace(north, south, 800))
        px_, py_ = to_utm.transform(lon, lat)
        col = ((px_ - xmin) // step).astype(int)
        row = ((ymax - py_) // step).astype(int)
        ok = (col >= 0) & (col < len(xs)) & (row >= 0) & (row < len(ys))
        view = np.full(lon.shape, -1)
        view[ok] = g_cls[row[ok], col[ok]]
        palette = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255]
                            for h in COLORS] + [[0, 0, 0, 0]], dtype=np.uint8)
        opacity = slot.slider(t("Opacity"), 0.0, 1.0, .7)
        folium.raster_layers.ImageOverlay(
            palette[view], [[south, west], [north, east]], opacity=opacity,
            mercator_project=True, name="Suitability").add_to(fmap)
        folium.GeoJson(boundary.__geo_interface__, name="Boundary",
                       style_function=lambda _: {"color": "red", "fill": False}
                       ).add_to(fmap)
        fmap.fit_bounds([[south, west], [north, east]])

    folium.LayerControl().add_to(fmap)
    event = st_folium(fmap, height=600, use_container_width=True,
                      returned_objects=["last_clicked", "last_active_drawing"],
                      key=f"map_{S.nonce}_{S.draw_id}") or {}
    drawing = event.get("last_active_drawing")
    if mode == "draw" and drawing and drawing["geometry"]["type"] == "Polygon" \
            and drawing["geometry"] not in S.drawn:
        S.drawn.append(drawing["geometry"])
        st.rerun()
    if not result:
        st.stop()

    st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>&#9632;</span> {n}"
                                for n, c in zip(CLASSES[::-1], COLORS[::-1])),
                unsafe_allow_html=True)
    if event.get("last_clicked"):
        p = event["last_clicked"]
        x, y = to_utm.transform(p["lng"], p["lat"])
        i, j = int((ymax - y) // step), int((x - xmin) // step)
        if 0 <= i < len(ys) and 0 <= j < len(xs) and g_cls[i, j] >= 0:
            factor = show_name(active[g_lim[i, j] - 1]) if g_lim[i, j] else "-"
            st.info(f"SI {g_si[i, j]:.1f} | {CLASSES[g_cls[i, j]]} | {factor}")

    counts = np.bincount(cls, minlength=5)
    areas = pd.DataFrame({"Class": CLASSES, "Feddan": counts * step ** 2 / FEDDAN,
                          "Hectare": counts * step ** 2 / 1e4,
                          "Percent": counts / len(cls) * 100}).iloc[::-1].round(2)
    k1, k2, k3 = st.columns(3)
    k1.metric(t("Area (feddan)"), f"{len(cls) * step ** 2 / FEDDAN:,.1f}")
    k2.metric(t("Mean SI"), f"{si.mean():.1f}")
    k3.metric(t("Suitable S1+S2"), f"{counts[3:].sum() / len(cls):.1%}")
    st.dataframe(areas.rename(columns=t), hide_index=True)
    colors = dict(zip(CLASSES, COLORS))
    c1, c2 = st.columns(2)
    c1.plotly_chart(px.pie(areas, names="Class", values="Feddan", color="Class",
                           color_discrete_map=colors))
    c2.plotly_chart(px.bar(areas, x="Class", y="Feddan", color="Class",
                           color_discrete_map=colors))

    def factor_table(tr, name):
        def reason(i, m, means):
            c = active[i]
            if c["b"] > c["a"] and c["d"] > c["c"]:
                best = f"{c['b']:g} - {c['c']:g}"
            elif c["d"] > c["c"]:
                best = f"<= {c['c']:g}"
            else:
                best = f">= {c['b']:g}"
            return (f"{name(c)}: {tr('average')} {raw[i, m].mean():.1f}, "
                    f"{tr('optimum')} {best}, {tr('score')} {means[i]:.2f}")

        rows = []
        for code in range(4, -1, -1):
            m = cls == code
            if not m.any():
                continue
            means = mu[:, m].mean(1)
            top = np.flatnonzero(means >= means.max() - .005)
            low = means.argmin()
            weak = means[low] < .999
            rows.append({
                tr("Class"): CLASSES[code],
                tr("Feddan"): round(m.sum() * step ** 2 / FEDDAN, 2),
                tr("Strongest factor"): ", ".join(name(active[i]) for i in top),
                tr("Why strongest"): " | ".join(reason(i, m, means) for i in top),
                tr("Weakest factor"): name(active[low]) if weak else "-",
                tr("Why weakest"): reason(low, m, means) if weak else "-"})
        return pd.DataFrame(rows)

    st.subheader(t("Strongest and weakest factors by class"))
    st.table(factor_table(t, show_name))

    st.subheader(t("Recommendations"))
    share = np.bincount(lim, minlength=len(active) + 1) / len(lim)
    main_limits = [i for i in np.argsort(share)[::-1] if i and share[i] >= .05]
    for i in main_limits:
        c = active[i - 1]
        note = c["advice_ar"] if S.lang == "ar" else c["advice"]
        st.write(f"- {show_name(c)} ({share[i]:.0%}): "
                 f"{note or t('Field assessment is recommended.')}")
    if not main_limits:
        st.write(t("No dominant limiting factor."))

    with st.expander(t("Advanced: AHP pairwise matrix")):
        labels = [c["label"] for c in active]
        ratio = np.maximum(w, .001)
        start = pd.DataFrame(ratio[:, None] / ratio[None, :], labels, labels)
        matrix = st.data_editor(start, key=key("ahp" + "".join(labels))).to_numpy(float)
        if 1 < len(active) <= 15 and (matrix > 0).all():
            new_w, cr = ahp(matrix)
            st.write(f"CR = {cr:.3f}")

            def apply_weights(items=active, values=new_w):
                for item, value in zip(items, values):
                    item["w"] = float(value)
                S.ver += 1

            st.button(t("Apply weights"), disabled=cr >= .1, on_click=apply_weights)

extent = [xmin, xmin + len(xs) * step, ymax - len(ys) * step, ymax]
with side:
    st.subheader(t("Save As"))
    st.download_button("GeoTIFF", tif([g_si, g_cls, g_lim], xmin, ymax, step),
                       "suitability.tif")
    st.download_button(t("Areas CSV"), areas.to_csv(index=False), "areas.csv")
    st.download_button(t("Factors CSV"),
                       factor_table(t, show_name).to_csv(index=False)
                       .encode("utf-8-sig"), "factors.csv")
    st.download_button(t("Study area (GeoJSON)"), boundary.to_json(), "area.geojson")
    st.download_button(t("Points in area (CSV)"),
                       df[shapely.contains_xy(geom, pts[:, 0], pts[:, 1])]
                       .to_csv(index=False).encode("utf-8-sig"), "points.csv")
    st.download_button(t("HTML map"), fmap.get_root().render(), "map.html")
    st.download_button(t("Requirements (xlsx)"), workbook(
        [[crop, c["label"], c["a"], c["b"], c["c"], c["d"], c["w"],
          "yes" if c["critical"] else "no", "yes" if c["use"] else "no",
          c["advice"], c["advice_ar"]] for c in S.crit]), "requirements.xlsx")
    if st.button(t("Export map (PNG)")):
        st.download_button("PNG", png(figure(g_cls, extent, geom)), "map.png")
    if st.button(t("Generate PDF Report")):
        english = factor_table(str, lambda c: c["label"])
        summary = english.drop(columns=["Why strongest", "Why weakest"])
        notes = [f"{r['Class']}: {r['Why weakest']}" for _, r in english.iterrows()]
        notes += [f"{active[i - 1]['label']}: {active[i - 1]['advice']}"
                  for i in main_limits]
        weights = pd.DataFrame({"Criterion": [c["label"] for c in active],
                                "Weight": w.round(3)})
        st.download_button("PDF", pdf_report(
            figure(g_cls, extent, geom),
            [(f"{crop}: area", areas), ("Factors", summary), ("Weights", weights)],
            notes), "report.pdf")
