import io, json, re, tempfile, zipfile
from pathlib import Path

import folium
import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import streamlit as st
from folium.plugins import Draw
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import ListedColormap, to_rgba
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from rasterio.io import MemoryFile
from rasterio.transform import from_origin
from scipy.spatial import cKDTree
from streamlit_folium import st_folium

CLASSES = ["N2", "N1", "S3", "S2", "S1"]
COLORS = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a7837"]
CRIT = ["crop", "criterion", "a", "b", "c", "d", "weight", "knockout",
        "include", "source", "advice", "advice_ar"]
VECTOR = ["zip", "geojson", "gpkg", "kml"]
TR_FILE = Path(__file__).with_name("translations.json")
TR = json.loads(TR_FILE.read_text(encoding="utf-8")) if TR_FILE.exists() else {}
SAT = ("https://server.arcgisonline.com/ArcGIS/rest/services/"
       "World_Imagery/MapServer/tile/{z}/{y}/{x}")


def norm(x):
    return re.sub(r"[\W_]+", "", str(x).lower())


def t(text):
    return TR.get(text, text) if S.lang == "ar" else text


def read_vector(f):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / Path(f.name).name
        path.write_bytes(f.getvalue())
        if path.suffix.lower() == ".zip":
            zipfile.ZipFile(path).extractall(tmp)
            path = next(Path(tmp).rglob("*.shp"))
        g = gpd.read_file(path)
    return (g.set_crs(4326) if g.crs is None else g).to_crs(4326)


def read_input(f):
    """Return (readings, criteria); either one may be None."""
    ext = f.name.lower().rsplit(".", 1)[-1]
    if ext in VECTOR:
        g = read_vector(f)
        p = g.geometry.representative_point()
        df = pd.DataFrame(g.drop(columns="geometry"))
        return df.assign(Lat=p.y, Lon=p.x), None
    if ext == "csv":
        sheets = {"data": pd.read_csv(f, encoding="utf-8-sig")}
    else:
        sheets = pd.read_excel(f, sheet_name=None)
    readings, criteria = None, None
    for df in sheets.values():
        cols = {norm(c): c for c in df.columns}
        if "criterion" in cols:
            df = df.rename(columns={cols[norm(h)]: h for h in CRIT if norm(h) in cols})
            criteria = df.reindex(columns=CRIT)
        elif len(df) and readings is None:
            readings = df
    return readings, criteria


def tidy(df):
    df = df.reindex(columns=CRIT).copy()
    for c in ["a", "b", "c", "d", "weight"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["crop", "criterion", "source", "advice", "advice_ar"]:
        df[c] = df[c].fillna("").astype(str)
    df["crop"] = df["crop"].replace("", np.nan).ffill().fillna("Crop")
    for c, default in [("knockout", False), ("include", True)]:
        df[c] = [default if pd.isna(v) else norm(v) in ("yes", "true", "1", "10")
                 for v in df[c]]
        df[c] = df[c].astype(bool)
    return df


def demo():
    rng = np.random.default_rng(1)
    rules = [("ECe_dS_m", 0, 0, 7.7, 27, .32, True, 2, 22),
             ("WT_cm", 50, 120, None, None, .25, True, 60, 180),
             ("Clay_Pct", 5, 20, 50, 75, .18, False, 8, 60),
             ("Soil_Depth_cm", 30, 80, None, None, .15, False, 45, 140),
             ("pH", 5.5, 6.5, 8.2, 9.2, .10, False, 7, 9)]
    x, y = np.meshgrid(np.linspace(30.30, 30.34, 5), np.linspace(30.22, 30.25, 5))
    df = pd.DataFrame({"Lat": y.ravel(), "Lon": x.ravel()})
    for name, *_, low, high in rules:
        df[name] = rng.uniform(low, high, 25).round(1)
    crit = [["Cotton (demo)", n, a, b, c, d, w, k, True, "assumed", "", ""]
            for n, a, b, c, d, w, k, *_ in rules]
    return df, pd.DataFrame(crit, columns=CRIT)


def fuzzy(x, a, b, c, d):
    mu = np.ones_like(x)
    if b is not None and a is not None and b > a:
        mu = np.minimum(mu, np.clip((x - a) / (b - a), 0, 1))
    if c is not None and d is not None and d > c:
        mu = np.minimum(mu, np.clip((d - x) / (d - c), 0, 1))
    return mu


def analyse(pts, values, rules, area, res):
    """pts: projected Nx2. Returns a result dict."""
    xmin, ymin, xmax, ymax = area.bounds
    step = max(res, np.sqrt((xmax - xmin) * (ymax - ymin) / 1e6))
    xs, ys = np.arange(xmin + step / 2, xmax, step), np.arange(ymax - step / 2, ymin, -step)
    X, Y = np.meshgrid(xs, ys)
    inside = shapely.contains_xy(area, X, Y)
    if not inside.any():
        raise ValueError("The area is smaller than one cell.")
    cells = np.column_stack((X[inside], Y[inside]))
    raw, mu = [], []
    for r, v in zip(rules, values):
        ok = np.isfinite(v)
        if ok.sum() < 3:
            raise ValueError(f"{r['criterion']}: at least 3 valid readings are needed.")
        limits = [None if pd.isna(r[p]) else r[p] for p in "abcd"]
        given = [p for p in limits if p is not None]
        if not given or given != sorted(given):
            raise ValueError(f"{r['criterion']}: a<=b<=c<=d is required.")
        dist, idx = cKDTree(pts[ok]).query(cells, k=min(12, ok.sum()))
        w = 1 / np.maximum(dist, 1e-6) ** 2
        raw.append((w * v[ok][idx]).sum(1) / w.sum(1))
        mu.append(fuzzy(raw[-1], *limits))
    mu, raw = np.array(mu), np.array(raw)
    w = np.nan_to_num(np.array([r["weight"] for r in rules], float))
    if w.sum() <= 0:
        raise ValueError("Enter positive weights.")
    w = w / w.sum()
    si = np.exp(w @ np.log(np.maximum(mu, .01))) * 100
    ko = np.array([r["knockout"] for r in rules], bool)
    si = np.where((mu[ko] < .2).any(0), np.minimum(si, 59.9), si)
    cls = np.digitize(si, [20, 40, 60, 80])
    lim = np.where(mu.min(0) < .999, mu.argmin(0) + 1, 0)
    strong = (mu + w[:, None] * 1e-6).argmax(0) + 1
    return dict(inside=inside, si=si, cls=cls, lim=lim, strong=strong, mu=mu, raw=raw, w=w,
                step=step, x0=xmin, y0=ymax)


def grid(r, v):
    out = np.full(r["inside"].shape, -1.0)
    out[r["inside"]] = v
    return out


def layer_style(r, layer, n):
    if layer == "Class":
        return grid(r, r["cls"]), ListedColormap(COLORS), 0, 4
    if layer == "Suitability index":
        return grid(r, r["si"]), "RdYlGn", 0, 100
    key = "lim" if layer == "Limiting factor" else "strong"
    return grid(r, r[key]), "tab20", 0, 19


def figure(r, crs_name):
    fig = Figure(figsize=(8, 7))
    ax = fig.subplots()
    z = r["inside"].shape
    ext = [r["x0"], r["x0"] + z[1] * r["step"], r["y0"] - z[0] * r["step"], r["y0"]]
    ax.imshow(np.ma.masked_less(grid(r, r["cls"]), 0), cmap=ListedColormap(COLORS),
              vmin=0, vmax=4, extent=ext, interpolation="nearest")
    ax.legend(handles=[Patch(color=c, label=n) for n, c in zip(CLASSES, COLORS)][::-1],
              loc="upper left", bbox_to_anchor=(1, 1))
    ax.set_title(f"Land suitability ({crs_name})")
    return fig


def exports(r, crs, tables, notes):
    png, pdf = io.BytesIO(), io.BytesIO()
    fig = figure(r, crs.name)
    fig.savefig(png, format="png", dpi=200, bbox_inches="tight")
    with PdfPages(pdf) as pages:
        pages.savefig(fig, bbox_inches="tight")
        for title, df in tables:
            page = Figure(figsize=(11.7, 8.3))
            ax = page.subplots()
            ax.axis("off")
            ax.set_title(title)
            tab = ax.table(cellText=df.astype(str).values, colLabels=df.columns,
                           loc="upper center")
            tab.auto_set_column_width(range(len(df.columns)))
            pages.savefig(page, bbox_inches="tight")
        page = Figure(figsize=(8.3, 11.7))
        page.text(.08, .94, "Recommendations\n\n" + "\n\n".join(notes), va="top", wrap=True)
        pages.savefig(page)
    return png.getvalue(), pdf.getvalue()


def geotiff(r, crs):
    data = np.stack([grid(r, r[k]) for k in ("si", "cls", "lim", "strong")]).astype("float32")
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", count=4, dtype="float32", nodata=-1, crs=crs,
                      height=data.shape[1], width=data.shape[2],
                      transform=from_origin(r["x0"], r["y0"], r["step"], r["step"])) as dst:
            dst.write(data)
        return mem.read()


st.set_page_config(page_title="Land Suitability Analysis", layout="wide")
S = st.session_state
for name, value in dict(lang="en", v=0, n=0, drawn=[], seen=None, demo=False,
                        readings=pd.DataFrame(columns=["Lat", "Lon"], dtype=float),
                        criteria=tidy(pd.DataFrame(columns=CRIT))).items():
    S.setdefault(name, value)


def show(name):
    return TR.get(norm(name), name) if S.lang == "ar" else name


def save(frame):
    S.readings, S.criteria = S.now[0], frame
    S.v += 1


def change(row, field, widget):
    frame = tidy(S.now[1])
    frame.loc[row, field] = S[widget]
    save(frame)


def delete(row):
    save(tidy(S.now[1]).drop(row))


def add_criterion():
    frame = tidy(S.now[1])
    name = S[f"newname{S.n}"].strip()
    if name:
        row = dict(crop=S.get(f"crop{S.n}") or "Crop", criterion=name, a=0, b=0,
                   c=50, d=100, weight=.1, knockout=False, include=True,
                   source="assumed", advice="", advice_ar="")
        save(pd.concat([frame, pd.DataFrame([row])], ignore_index=True))
        S[f"newname{S.n}"] = ""


def apply_ahp(rows, weights):
    frame = tidy(S.now[1])
    frame.loc[rows, "weight"] = weights
    save(frame)


def criteria_panel(frame, crop):
    st.header(t("Criteria"))
    helps = {"a": "Score starts rising from 0", "b": "Start of optimum (score 1)",
             "c": "End of optimum", "d": "Score returns to 0"}
    for i, r in frame[(frame["crop"] == crop) & (frame["criterion"] != "")].iterrows():
        def args(field, value):
            widget = f"s{S.n}_{S.v}_{i}_{field}_{value}"
            return dict(key=widget, value=value, on_change=change, args=(i, field, widget))

        with st.expander(show(r["criterion"])):
            st.checkbox(t("Include"), **args("include", bool(r["include"])))
            st.checkbox(t("Knock-out"), **args("knockout", bool(r["knockout"])))
            weight = 0.0 if pd.isna(r["weight"]) else float(r["weight"])
            st.slider(t("Weight"), 0.0, max(1.0, weight), step=.001, format="%.3f",
                      **args("weight", weight))
            limits = [float(r[p]) for p in "abcd" if pd.notna(r[p])]
            if limits:
                low = min(0.0, min(limits) * 1.5)
                high = max(max(limits) * 1.6, low + 1)
                for p in "abcd":
                    if pd.notna(r[p]):
                        st.slider(p, low, high, help=t(helps[p]), **args(p, float(r[p])))
            st.button(t("Delete criterion"), key=f"del{S.n}_{i}", on_click=delete, args=(i,))
    with st.expander(t("Add criterion")):
        st.text_input(t("Name"), key=f"newname{S.n}")
        st.button(t("Add"), key="add_btn", on_click=add_criterion)


def ahp_table(rules, rows):
    st.caption(t("Edit only the cells above the diagonal (Saaty 1/9 to 9)."))
    n = len(rules)
    if not 2 <= n <= 15:
        st.info(t("AHP needs 2 to 15 criteria."))
        return
    names = [show(r["criterion"]) for r in rules]
    w = np.nan_to_num(np.array([r["weight"] for r in rules], float))
    w = np.maximum(w, .001)
    start = pd.DataFrame(w[:, None] / w[None, :], names, names).round(3)
    token = "_".join(f"{x:.4f}" for x in w)
    matrix = st.data_editor(start, key=f"ahp{S.n}_{S.v}_{token}").to_numpy(float)
    upper = np.triu(matrix, 1)
    if not (upper[np.triu_indices(n, 1)] > 0).all():
        st.error(t("All values must be positive."))
        return
    full = upper + np.eye(n)
    low = np.tril_indices(n, -1)
    full[low] = 1 / full.T[low]
    values, vectors = np.linalg.eig(full)
    k = np.argmax(values.real)
    new = np.abs(vectors[:, k].real)
    new = new / new.sum()
    ri = [0, 0, 0, .58, .9, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49, 1.51, 1.48, 1.56,
          1.57, 1.59]
    cr = max(0, (values[k].real - n) / (n - 1) / ri[n]) if n > 2 else 0
    st.dataframe(pd.DataFrame({t("Criterion"): names, t("Weight"): new.round(3)}),
                 hide_index=True)
    st.metric(t("Consistency ratio (CR < 0.10)"), f"{cr:.3f}")
    st.button(t("Apply weights"), key="ahp_btn", disabled=cr >= .1,
              on_click=apply_ahp, args=(rows, new))


def about():
    st.subheader(t("Developed by"))
    st.markdown("**Nehal Ali**\n\n"
                "[LinkedIn](https://www.linkedin.com/in/nehal-ali11/)\n\n"
                "[nehalalialjelany@gmail.com](mailto:nehalalialjelany@gmail.com)")


def switch_language():
    S.lang = "ar" if S.lang == "en" else "en"
    S.readings, S.criteria = S.now
    S.v += 1


def load_demo():
    S.readings, S.criteria = demo()
    S.demo, S.drawn = True, []
    S.v += 1


def reset():
    keep = S.lang, S.n + 1
    S.clear()
    S.lang, S.n = keep


CSS = """<style>
.hero{background:linear-gradient(120deg,#0f766e,#166534);color:white;padding:18px 24px;
border-radius:14px;margin-bottom:14px}
.hero h1{color:white;font-size:28px;margin:0;padding:0}
.hero p{margin:4px 0 0;opacity:.85}
[data-testid="stMetric"],[data-testid="stExpander"]{border:1px solid rgba(128,128,128,.25);
border-radius:12px}
[data-testid="stMetric"]{padding:12px 16px}
.stButton button,.stDownloadButton button{border-radius:10px;width:100%}
.block-container{padding-top:3rem}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)
if S.lang == "ar":
    st.markdown("<style>.stMarkdown,h1,h2,h3,label,.hero,[data-testid='stCaptionContainer']"
                "{direction:rtl;text-align:right}</style>", unsafe_allow_html=True)
    if not TR:
        st.error(f"translations.json was not found at: {TR_FILE}")

with st.sidebar:
    st.button("English" if S.lang == "ar" else "العربية", on_click=switch_language,
              key="lang_btn")
    st.header(t("Data input"))
    st.caption(t("Readings and criteria: Excel, CSV or vector file"))
    files = st.file_uploader("files", ["xlsx", "csv"] + VECTOR, True,
                             key=f"up{S.n}", label_visibility="collapsed")
    sig = tuple(f.file_id for f in files)
    if files and sig != S.seen:
        try:
            parts = [read_input(f) for f in files]
            readings = [p[0] for p in parts if p[0] is not None]
            criteria = [p[1] for p in parts if p[1] is not None]
            if readings:
                S.readings = pd.concat(readings, ignore_index=True)
                S.demo = False
            if criteria:
                S.criteria = tidy(pd.concat(criteria, ignore_index=True))
            S.v += 1
        except Exception as e:
            st.error(f"{e}")
        S.seen = sig
    st.button(t("Load demo data"), on_click=load_demo, key="demo_btn")
    st.header(t("Study area"))
    area_file = st.file_uploader("area", VECTOR, key=f"area{S.n}",
                                 label_visibility="collapsed")
    st.caption(t("Or draw a polygon on the map. Empty = area around the points."))
    if st.button(t("Clear drawing"), key="clear_btn"):
        S.drawn = []
    res = st.number_input(t("Cell size (m)"), 1, 1000, 10, key=f"res{S.n}")
    st.button(t("Delete / Reset"), on_click=reset, key="reset_btn")

st.markdown(f"<div class='hero'><h1>{t('Land Suitability Analysis')}</h1>"
            f"<p>{t('GIS decision support for agricultural land')}</p></div>",
            unsafe_allow_html=True)
center, right = st.columns([3, 1])

with center:
    map_tab, data_tab, ahp_tab, table_tab, help_tab, about_tab = st.tabs(
        [t("Map"), t("Readings and criteria"), t("AHP matrix"), t("Results tables"),
         t("How to use"), t("About")])

with data_tab:
    st.caption(t("Edit cells or add rows. Criterion names must match reading columns."))
    st.subheader(t("Field readings"))
    readings = st.data_editor(S.readings, num_rows="dynamic", key=f"r{S.n}_{S.v}")
    new_col = st.text_input(t("Add a reading column"), key=f"col{S.n}_{S.v}")
    if new_col and new_col not in readings:
        S.readings = readings.assign(**{new_col: np.nan})
        S.criteria = S.now[1] if "now" in S else S.criteria
        S.v += 1
        st.rerun()
    st.subheader(t("Crop criteria"))
    criteria = st.data_editor(
        S.criteria, num_rows="dynamic", key=f"c{S.n}_{S.v}",
        column_config={
            **{c: st.column_config.Column(t(c)) for c in CRIT},
            "knockout": st.column_config.CheckboxColumn(t("knockout"), default=False),
            "include": st.column_config.CheckboxColumn(t("include"), default=True),
            "source": st.column_config.SelectboxColumn(
                t("source"), options=["measured", "reference", "assumed"], default="assumed")})
    S.now = (readings, criteria)
    criteria = tidy(criteria)

with help_tab:
    st.markdown(t("HELP") if S.lang == "ar" else "1. Upload readings and criteria, or type them in the data tab.\n2. Upload or draw the area.\n3. Choose the crop and cell size.\n4. Review and save.")

result, error, area, pts = None, None, None, None
with right:
    st.subheader(t("Decision"))
    crops = list(criteria["crop"].unique())
    crop = st.selectbox(t("Crop"), crops, key=f"crop{S.n}") if crops else None
rules = criteria[(criteria["crop"] == crop) & criteria["include"]
                 & (criteria["criterion"] != "")].drop_duplicates("criterion")
rule_rows = list(rules.index)
rules = rules.to_dict("records")

with st.sidebar:
    criteria_panel(criteria, crop)
with ahp_tab:
    ahp_table(rules, rule_rows)
with about_tab:
    about()

with data_tab:
    cols = list(readings.columns)
    lookup = {norm(c): c for c in cols}

    def pick(label, names, key):
        found = next((lookup[n] for n in names if n in lookup), None)
        return st.selectbox(label, cols, cols.index(found) if found in cols else None,
                            key=f"{key}{S.n}_{S.v}")

    with st.expander(t("Column mapping"), expanded=bool(rules)):
        lat = pick("Latitude", ["lat", "latitude"], "lat")
        lon = pick("Longitude", ["lon", "long", "longitude"], "lon")
        mapping = [pick(r["criterion"], [norm(r["criterion"])], "m" + norm(r["criterion"]))
                   for r in rules]

try:
    shapes = None
    if S.drawn:
        shapes = gpd.GeoSeries([shapely.geometry.shape(g) for g in S.drawn], crs=4326)
    elif area_file:
        shapes = read_vector(area_file).geometry
    if rules and len(readings) and lat and lon and all(mapping):
        xy = readings[[lon, lat]].apply(pd.to_numeric, errors="coerce")
        keep = xy.notna().all(axis=1).to_numpy()
        if keep.sum() < 3:
            raise ValueError("At least 3 points with coordinates are needed.")
        points = gpd.GeoSeries(gpd.points_from_xy(xy[lon][keep], xy[lat][keep]), crs=4326)
        crs = points.estimate_utm_crs()
        projected = points.to_crs(crs)
        pts = np.column_stack((projected.x, projected.y))
        area = (shapes.to_crs(crs).union_all() if shapes is not None
                else shapely.MultiPoint(pts).convex_hull.buffer(50))
        values = [pd.to_numeric(readings[m], errors="coerce").to_numpy(float)[keep]
                  for m in mapping]
        result = analyse(pts, values, rules, area, res)
except Exception as e:
    error = str(e)

with map_tab:
    if S.demo:
        st.warning(t("SIMULATED demo data. Not for decisions."))
    if error:
        st.error(error)
    if result and result["step"] > res:
        st.warning(f"{t('Cell size (m)')}: {result['step']:.0f}")
    layers = ["Class", "Suitability index", "Limiting factor", "Strongest factor"]
    layer = st.selectbox(t("Map layer"), layers, key="layer",
                         format_func=lambda x, m=(TR if S.lang == "ar" else {}): m.get(x, x))
    opacity = st.slider(t("Opacity"), 0.0, 1.0, .7, key="opacity")
    fmap = folium.Map(location=[26.8, 30.8], zoom_start=6, tiles=None)
    folium.TileLayer(SAT, attr="Esri", name="Satellite").add_to(fmap)
    folium.TileLayer("OpenStreetMap", name="Streets", show=False).add_to(fmap)
    Draw(draw_options=dict(polyline=False, circle=False, marker=False,
                           circlemarker=False)).add_to(fmap)
    outline = (gpd.GeoSeries([area], crs=crs).to_crs(4326) if area is not None
               else shapes)
    if result:
        data, cmap, vmin, vmax = layer_style(result, layer, len(rules))
        fig = Figure()
        image = fig.subplots().imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
        rgba = image.to_rgba(data)
        rgba[data < 0] = 0
        h, w = data.shape
        x0, y0, s = result["x0"], result["y0"], result["step"]
        west, south, east, north = outline.total_bounds
        lon_g, lat_g = np.meshgrid(np.linspace(west, east, 700),
                                   np.linspace(north, south, 700))
        pg = gpd.GeoSeries(gpd.points_from_xy(lon_g.ravel(), lat_g.ravel()),
                           crs=4326).to_crs(crs)
        col = ((pg.x.to_numpy() - x0) // s).astype(int)
        row = ((y0 - pg.y.to_numpy()) // s).astype(int)
        ok = (col >= 0) & (col < w) & (row >= 0) & (row < h)
        view = np.zeros((700 * 700, 4))
        view[ok] = rgba[row[ok], col[ok]]
        folium.raster_layers.ImageOverlay(
            view.reshape(700, 700, 4), [[south, west], [north, east]],
            opacity=opacity, mercator_project=True).add_to(fmap)
        for p in points:
            folium.CircleMarker([p.y, p.x], radius=2, color="white").add_to(fmap)
    if outline is not None:
        folium.GeoJson(outline.to_json(),
                       style_function=lambda _: {"color": "red", "fill": False}).add_to(fmap)
        west, south, east, north = outline.total_bounds
        fmap.fit_bounds([[south, west], [north, east]])
    folium.LayerControl().add_to(fmap)
    event = st_folium(fmap, height=560, use_container_width=True, key=f"map{S.n}",
                      returned_objects=["last_active_drawing"]) or {}
    drawing = event.get("last_active_drawing")
    if drawing and drawing["geometry"]["type"] == "Polygon" \
            and drawing["geometry"] != S.get("last_drawing"):
        S.last_drawing = drawing["geometry"]
        S.drawn.append(drawing["geometry"])
        st.rerun()
    if result and layer == "Class":
        st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>&#9632;</span> {n}"
                    for n, c in zip(CLASSES[::-1], COLORS[::-1])), unsafe_allow_html=True)
    elif result and layer.endswith("factor"):
        colors = Figure().subplots().imshow([[0]], cmap="tab20", vmin=0, vmax=19)
        names = [t("None")] + [show(r["criterion"]) for r in rules]
        st.markdown(" &nbsp; ".join(
            "<span style='color:#%02x%02x%02x'>&#9632;</span> %s"
            % (*[int(255 * v) for v in to_rgba(colors.cmap(colors.norm(i)))[:3]], n)
            for i, n in enumerate(names)
            if i or layer == "Limiting factor"), unsafe_allow_html=True)

if not result:
    with right:
        st.info(t("Add readings and criteria, or load the demo data."))
    st.stop()

cls, mu, raw, step = (result[k] for k in ("cls", "mu", "raw", "step"))
names = [show(r["criterion"]) for r in rules]
counts = np.bincount(cls, minlength=5)
areas = pd.DataFrame({"Class": CLASSES, "Feddan": counts * step ** 2 / 4200.83,
                      "Hectare": counts * step ** 2 / 1e4,
                      "Percent": counts / len(cls) * 100}).iloc[::-1].round(2)


def factors(tr):
    rows = []
    for code in range(4, -1, -1):
        m = cls == code
        if not m.any():
            continue
        means = mu[:, m].mean(1)
        low = means.argmin()

        def why(i):
            lim = ", ".join(f"{p}={rules[i][p]:g}" for p in "abcd"
                            if pd.notna(rules[i][p]))
            return (f"{names[i]}: {tr('average')} {raw[i, m].mean():.1f} ({lim}), "
                    f"{tr('score')} {means[i]:.2f}")

        top = np.flatnonzero(means >= means.max() - .005)
        weak = means[low] < .999
        rows.append({tr("Class"): CLASSES[code],
                     tr("Strongest factor"): ", ".join(names[i] for i in top),
                     tr("Why strongest"): " | ".join(why(i) for i in top),
                     tr("Weakest factor"): names[low] if weak else "-",
                     tr("Why weakest"): why(low) if weak else "-"})
    return pd.DataFrame(rows)


share = np.bincount(result["lim"], minlength=len(rules) + 1) / len(cls)
order = [i for i in np.argsort(share)[::-1] if i and share[i] >= .05]


def note(i, lang):
    r = rules[i - 1]
    text = r["advice_ar"] if lang == "ar" else r["advice"]
    default = "Field assessment is recommended."
    return f"{names[i - 1]} ({share[i]:.0%}): {text or (t(default) if lang == 'ar' else default)}"


with table_tab:
    st.dataframe(areas.rename(columns=t), hide_index=True)
    st.bar_chart(areas.set_index("Class")["Feddan"])
    st.subheader(t("Strongest and weakest factors by class"))
    st.table(factors(t))
    st.subheader(t("Criteria used"))
    used = pd.DataFrame(rules)[["criterion", "a", "b", "c", "d", "source"]].assign(
        weight=result["w"].round(3))
    st.dataframe(used, hide_index=True)

with right:
    st.metric(t("Mean suitability / 100"), f"{result['si'].mean():.0f}")
    st.metric(t("Area (feddan)"), f"{len(cls) * step ** 2 / 4200.83:,.1f}")
    st.metric(t("Suitable S1+S2"), f"{counts[3:].sum() / len(cls):.0%}")
    st.markdown(f"**{t('Limiting factors')}**")
    for i in order:
        st.progress(float(share[i]), text=f"{names[i - 1]} {share[i]:.0%}")
    st.markdown(f"**{t('Recommendations')}**")
    for i in order:
        st.write("- " + note(i, S.lang))
    if not order:
        st.write(t("No dominant limiting factor."))
    st.markdown(f"**{t('Save As')}**")
    st.download_button("GeoTIFF", geotiff(result, crs), "suitability.tif")
    st.download_button("Areas CSV", areas.to_csv(index=False), "areas.csv")
    st.download_button("Factors CSV", factors(t).to_csv(index=False).encode("utf-8-sig"),
                       "factors.csv")
    st.download_button("HTML map", fmap.get_root().render(), "map.html")
    buf = io.BytesIO()
    with pd.ExcelWriter(buf) as xl:
        readings.to_excel(xl, sheet_name="Readings", index=False)
        criteria.to_excel(xl, sheet_name="Requirements", index=False)
    st.download_button("Inputs (xlsx)", buf.getvalue(), "inputs.xlsx")
    if st.button(t("Prepare PNG and PDF"), key="prep"):
        english = factors(str)[["Class", "Strongest factor", "Weakest factor"]]
        png, pdf = exports(
            result, crs, [(f"{crop}: areas", areas), ("Factors", english),
                          ("Criteria", used)], [note(i, "en") for i in order])
        st.download_button("PNG", png, "map.png")
        st.download_button("PDF", pdf, "report.pdf")
