import io, json, re, tempfile, zipfile
from pathlib import Path

import folium
import folium.plugins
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
from shapely.geometry import shape
from shapely.ops import unary_union
from streamlit_folium import st_folium

st.set_page_config(page_title="Land Suitability Analysis", layout="wide")
S = st.session_state
S.setdefault("lang", "en")

UTM, FEDDAN = 32636, 4200.83
CLASSES = ["N2", "N1", "S3", "S2", "S1"]
COLORS = ["#d73027", "#fc8d59", "#fee08b", "#91cf60", "#1a7837"]
SATELLITE = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)
ENGLISH = {
    "lat": ["lat", "latitude"], "lon": ["lon", "long", "longitude"],
    "x": ["x_utm", "x", "easting"], "y": ["y_utm", "y", "northing"],
    "ece": ["ece_ds_m", "ece", "salinity"], "wt": ["wt_cm", "water_table"],
    "canal": ["canal_dist_m", "canal_distance"], "temp": ["temp_c", "temperature"],
    "clay": ["clay_pct", "clay"], "depth": ["soil_depth_cm", "soil_depth"],
    "ph": ["ph", "soil_ph"], "yes": ["yes", "y", "true", "1", "10"],
    "name": ["name", "zone", "zones", "zone_name", "label", "id", "fid"],
}
HEADERS = ["crop", "criterion", "a", "b", "c", "d", "weight", "knockout", "include", "advice"]
ALIAS_FILE = Path(__file__).with_name("column_aliases.json")
EXTRA = json.loads(ALIAS_FILE.read_text(encoding="utf-8")) if ALIAS_FILE.exists() else {}
CRIT_AR = {
    "ece": "ملوحة التربة (ECe)", "wt": "عمق المياه الجوفية (WT)",
    "canal": "البعد عن الترعة", "temp": "حرارة الصيف",
    "clay": "نسبة الطين", "depth": "عمق التربة", "ph": "حموضة التربة (pH)",
}

I18N = {
    "en": {
        "language": "Language / اللغة", "data_input": "Data input",
        "field_readings": "Field readings",
        "crop_req": "Crop requirements (or a sheet in the readings file)",
        "download_template": "Download Excel template",
        "aoi": "AOI (.zip / .geojson)", "select_zone": "Select zone (if AOI has zones)",
        "all_zones": "All zones", "canals_opt": "Canals override (optional)",
        "temp_opt": "Temperature GeoTIFF override (optional)", "cell_size": "Cell size (m)",
        "crop_criteria": "Crop and criteria", "crop": "Crop",
        "req_error": "Requirements error", "aoi_error": "AOI error",
        "crs_warning": "{name} has no CRS; assuming EPSG:4326.",
        "include": "Include", "knockout": "Knock-out", "weight": "Weight",
        "del_criterion": "Delete criterion", "add_criterion": "Add criterion",
        "name": "Name", "breakpoints": "Breakpoints a,b,c,d", "add": "Add",
        "add_err": "Use a unique name and a,b,c,d (e.g. ,,5,10).",
        "fuzzy_title": "Fuzzy membership a, b, c, d definitions",
        "fuzzy_inc": "Criterion type: Increasing (uses a, b only)",
        "fuzzy_dec": "Criterion type: Decreasing (uses c, d only)",
        "fuzzy_trap": "Criterion type: Trapezoidal (uses a, b, c, d)",
        "fuzzy_a": "a (Lower Bound - start of tolerance): membership starts rising from 0.0.",
        "fuzzy_b": "b (Start of Optimum): membership reaches 1.0.",
        "fuzzy_c": "c (End of Optimum): membership ends 1.0 and starts falling.",
        "fuzzy_d": "d (Upper Bound - max tolerance): membership falls to 0.0.",
        "help_a": "a: Lower Bound — μ starts rising from 0.0",
        "help_b": "b: Start of Optimum — μ reaches 1.0",
        "help_c": "c: End of Optimum — μ starts falling from 1.0",
        "help_d": "d: Upper Bound — μ falls to 0.0",
        "manage": "Manage", "reset": "Delete / Reset Session", "save_as": "Save As",
        "dl_req": "Requirements (xlsx)", "dl_tif": "GeoTIFF", "dl_csv": "Areas CSV",
        "dl_html": "HTML map", "export_png": "Export map (PNG)",
        "dl_png": "Download PNG", "gen_pdf": "Generate PDF Report",
        "dl_pdf": "Download PDF", "title": "Land Suitability Analysis",
        "info_upload": "Upload field readings and crop requirements.",
        "crop_label": "Crop", "column_mapping": "Column mapping",
        "data_quality": "Data quality report", "field": "Field", "column": "Column",
        "valid": "Valid", "missing_pct": "Missing %", "min": "Min", "max": "Max",
        "analysis_failed": "Analysis failed", "area_feddan": "Area (feddan)",
        "mean_si": "Mean SI", "suitable_s1s2": "Suitable S1+S2", "opacity": "Opacity",
        "click_si": "SI", "click_class": "Class", "click_weakest": "Weakest/Limiting",
        "click_strongest": "Strongest", "subclasses": "Subclasses",
        "tab_sub": "By Limiting Factor (with Strongest & Weakest)",
        "tab_class": "Class Summary (Strongest/Weakest)",
        "recommendations": "Recommendations", "of_area": "of area",
        "fallback_advice": "Field assessment is recommended.",
        "no_dominant": "No dominant limiting factor.",
        "ahp_title": "Advanced: AHP pairwise matrix",
        "ahp_caption": "Edit values above the diagonal (Saaty 1/9 to 9).",
        "cr": "CR", "apply_weights": "Apply weights", "must_positive": "All values must be positive.",
        "col_class": "Class", "col_limiting": "Weakest factor (Limiting)",
        "col_weak_mu": "Weakest μ",
        "col_strong": "Strongest factor (ties shown)", "col_strong_mu": "Strongest μ",
        "col_reason": "Reason", "col_feddan": "Feddan", "col_hectare": "Hectare",
        "col_percent": "Percent %", "col_mean_si": "Mean SI", "none": "None",
        "ko_note": " — knock-out (<0.20)",
        "zone_draw_title": "Select / Draw Zone (اختيار أو رسم المنطقة)",
        "zone_instructions": "1) Select a zone from the dropdown if the AOI file has multiple zones, OR 2) Draw a polygon/rectangle directly on the map using the draw tools (top-left of the map).",
        "drawn_area": "Drawn polygon area: {area} feddan",
        "use_drawn": "Use drawn polygon for analysis",
        "error_map_coords": "Map Lat/Lon or X/Y columns.",
        "error_min_points": "At least 3 points with coordinates are required.",
        "error_no_cells": "No valid cells inside the boundary.",
        "error_weights_zero": "Weights cannot all be zero.",
        "error_breakpoints": "{label}: breakpoints must be a<b<=c<d.",
        "error_map_column": "Map a column for {label}, or exclude it.",
        "warning_large_area": "Large area: cell size raised to {step:.0f} m.",
        "step1_upload": "Upload data first",
    },
    "ar": {
        "language": "اللغة / Language", "data_input": "مدخلات البيانات",
        "field_readings": "القراءات الميدانية",
        "crop_req": "متطلبات المحصول (أو شيت داخل ملف القراءات)",
        "download_template": "تحميل قالب إكسل", "aoi": "حدود المنطقة AOI (.zip / .geojson)",
        "select_zone": "اختر المنطقة (إذا كان الملف يحتوي مناطق)",
        "all_zones": "كل المناطق", "canals_opt": "مسار الترع (اختياري)",
        "temp_opt": "طبقة حرارة GeoTIFF (اختياري)", "cell_size": "حجم الخلية (متر)",
        "crop_criteria": "المحصول والمعايير", "crop": "المحصول",
        "req_error": "خطأ في متطلبات المحصول", "aoi_error": "خطأ في ملف الحدود",
        "crs_warning": "{name} بدون نظام إحداثيات؛ سيتم افتراض EPSG:4326.",
        "include": "تضمين", "knockout": "معيار قاطع", "weight": "الوزن",
        "del_criterion": "حذف المعيار", "add_criterion": "إضافة معيار",
        "name": "الاسم", "breakpoints": "نقاط القطع a,b,c,d", "add": "إضافة",
        "add_err": "استخدم اسمًا فريدًا ونقاط a,b,c,d (مثال: ,,5,10).",
        "fuzzy_title": "تعريف نقاط الدالة الضبابية a, b, c, d",
        "fuzzy_inc": "نوع المعيار: تزايدي — يستخدم a و b",
        "fuzzy_dec": "نوع المعيار: تناقصي — يستخدم c و d",
        "fuzzy_trap": "نوع المعيار: شبه منحرف — يستخدم a و b و c و d",
        "fuzzy_a": "• a (بداية التسامح - Lower Bound): القيمة التي تبدأ عندها درجة الملاءمة بالارتفاع من 0.0.",
        "fuzzy_b": "• b (بداية النطاق الأمثل - Start of Optimum): القيمة التي تصل عندها درجة الملاءمة إلى 1.0 مكتملة.",
        "fuzzy_c": "• c (نهاية النطاق الأمثل - End of Optimum): القيمة التي ينتهي عندها النطاق الأمثل (1.0) وتبدأ درجة الملاءمة بالانخفاض.",
        "fuzzy_d": "• d (الحد الأقصى للتسامح - Upper Bound): القيمة التي تهبط عندها درجة الملاءمة إلى 0.0 تماماً.",
        "help_a": "a: بداية التسامح — تبدأ عندها μ بالارتفاع من 0.0",
        "help_b": "b: بداية النطاق الأمثل — تصل عندها μ إلى 1.0",
        "help_c": "c: نهاية النطاق الأمثل — تبدأ عندها μ بالانخفاض من 1.0",
        "help_d": "d: الحد الأقصى للتسامح — تهبط عندها μ إلى 0.0",
        "manage": "إدارة", "reset": "حذف / إعادة ضبط الجلسة", "save_as": "حفظ باسم",
        "dl_req": "متطلبات المحصول (xlsx)", "dl_tif": "ملف GeoTIFF",
        "dl_csv": "المساحات CSV", "dl_html": "خريطة HTML",
        "export_png": "تصدير الخريطة (PNG)", "dl_png": "تحميل PNG",
        "gen_pdf": "توليد تقرير PDF", "dl_pdf": "تحميل PDF",
        "title": "تحليل ملاءمة الأراضي",
        "info_upload": "يرجى رفع القراءات الميدانية ومتطلبات المحصول.",
        "crop_label": "المحصول", "column_mapping": "مطابقة الأعمدة",
        "data_quality": "تقرير جودة البيانات", "field": "الحقل", "column": "العمود",
        "valid": "القيم الصحيحة", "missing_pct": "نسبة الفقد %", "min": "أقل قيمة",
        "max": "أكبر قيمة", "analysis_failed": "فشل التحليل",
        "area_feddan": "المساحة (فدان)", "mean_si": "متوسط مؤشر الصلاحية",
        "suitable_s1s2": "المناسب (S1+S2)", "opacity": "الشفافية",
        "click_si": "مؤشر الصلاحية", "click_class": "الفئة",
        "click_weakest": "الأضعف (المحدد)", "click_strongest": "الأقوى",
        "subclasses": "الفئات الفرعية",
        "tab_sub": "حسب العامل المحدد (مع الأقوى والأضعف)",
        "tab_class": "ملخص الفئات (الأقوى/الأضعف)", "recommendations": "التوصيات",
        "of_area": "من المساحة", "fallback_advice": "يوصى بإجراء مسح ميداني.",
        "no_dominant": "لا يوجد عامل محدد سائد.",
        "ahp_title": "متقدم: مصفوفة المقارنات الزوجية AHP",
        "ahp_caption": "عدّل القيم فوق القطر (Saaty من 1/9 إلى 9).",
        "cr": "نسبة الاتساق CR", "apply_weights": "تطبيق الأوزان",
        "must_positive": "جميع القيم يجب أن تكون موجبة.",
        "col_class": "الفئة", "col_limiting": "أضعف عامل (المحدد)",
        "col_weak_mu": "متوسط μ للأضعف",
        "col_strong": "أقوى عامل (مع المتعادلين)", "col_strong_mu": "متوسط μ للأقوى",
        "col_reason": "السبب", "col_feddan": "المساحة (فدان)",
        "col_hectare": "المساحة (هكتار)", "col_percent": "النسبة %",
        "col_mean_si": "متوسط SI", "none": "لا يوجد",
        "ko_note": " — أقل من حد القطع 0.20",
        "zone_draw_title": "تحديد المنطقة (اختيار من قائمة أو رسم على الخريطة)",
        "zone_instructions": "1) اختر منطقة من القائمة إذا كان ملف الحدود يحتوي على مناطق متعددة، أو 2) ارسم مضلعاً/مستطيلاً مباشرةً على الخريطة باستخدام أزرار الرسم (أعلى يسار الخريطة).",
        "drawn_area": "مساحة المضلع المرسوم: {area} فدان",
        "use_drawn": "استخدام المضلع المرسوم في التحليل",
        "error_map_coords": "يرجى مطابقة أعمدة Lat/Lon أو X/Y.",
        "error_min_points": "مطلوب 3 نقاط على الأقل بإحداثيات صحيحة.",
        "error_no_cells": "لا توجد خلايا صالحة داخل حدود المنطقة.",
        "error_weights_zero": "لا يمكن أن تكون كل الأوزان صفراً.",
        "error_breakpoints": "{label}: نقاط القطع يجب أن تكون a<b<=c<d.",
        "error_map_column": "يرجى مطابقة عمود للمعيار {label} أو استبعاده.",
        "warning_large_area": "المساحة كبيرة: تم رفع حجم الخلية إلى {step:.0f} م.",
        "step1_upload": "ارفع البيانات أولاً",
    },
}


def t(k, **kw):
    s = I18N.get(S.get("lang", "en"), I18N["en"]).get(k, I18N["en"].get(k, k))
    return s.format(**kw) if kw else s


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
    if a is None and b is None and c is None and d is None:
        return False
    if (a is None) != (b is None) or (c is None) != (d is None):
        return False
    if a is not None and b is not None and a >= b:
        return False
    if c is not None and d is not None and c >= d:
        return False
    if a is not None and c is not None and b > c:
        return False
    return True


def make_item(label, a, b, c, d, weight, critical, use, advice):
    if not valid_shape(a, b, c, d):
        raise ValueError(f"{label}: use a<b<=c<d, filled in pairs.")
    nums = [v for v in (a, b, c, d) if v is not None]
    span = (max(nums) - min(nums)) or max(abs(nums[0]), 1)
    return {
        "key": canonical(label), "label": label, "a": a, "b": b, "c": c, "d": d,
        "w": weight, "critical": critical, "use": use, "advice": advice,
        "lo": min(nums) - span if min(nums) < 0 else 0.0, "hi": max(nums) + span,
    }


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


def load_gdf(file):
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
        st.warning(t("crs_warning", name=file.name))
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(UTM)


def read_vector(file):
    return load_gdf(file).geometry.union_all()


def read_vector_zones(file):
    gdf = load_gdf(file)
    gdf["geometry"] = gdf.geometry.buffer(0)
    name_col = None
    ar_names = {norm(x) for x in ["اسم", "المنطقة", "المناطق", "الاسم", "الزون"]}
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue
        if norm(col) in aliases("name") or norm(col) in ar_names:
            name_col = col
            break
    if name_col is not None:
        names = [
            str(v).strip() if not pd.isna(v) and str(v).strip() else f"Zone {i+1}"
            for i, v in enumerate(gdf[name_col])
        ]
    else:
        names = [f"Zone {i+1}" for i in range(len(gdf))]
    gdf["zone_name"] = names
    return gdf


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


def extract_drawn_geom(drawings):
    geoms = []
    for feat in drawings or []:
        if not isinstance(feat, dict):
            continue
        geom_dict = feat.get("geometry", feat)
        if geom_dict and geom_dict.get("type") in ("Polygon", "MultiPolygon"):
            try:
                g = shape(geom_dict)
                if g.is_empty:
                    continue
                gs = gpd.GeoSeries([g], crs=4326).to_crs(UTM).iloc[0]
                if not gs.is_valid:
                    gs = gs.buffer(0)
                geoms.append(gs)
            except Exception:
                continue
    return unary_union(geoms) if geoms else None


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
    lang = S.get("lang", "en")
    S.clear()
    S.nonce = nonce
    S.lang = lang


def add_criterion():
    try:
        name = S[key("new_name")].strip()
        parts = [p.strip() for p in S[key("new_bp")].split(",")]
        if len(parts) != 4:
            raise ValueError
        a, b, c, d = [number(v) if v else None for v in parts]
        item = make_item(name, a, b, c, d, .05, False, True, "")
        if not item["key"] or item["key"] in [i["key"] for i in S.crit]:
            raise ValueError
        S.crit.append(item)
    except ValueError:
        S.add_error = t("add_err")


def crit_disp(item):
    k = item["key"]
    if S.get("lang") == "ar" and k in CRIT_AR:
        return CRIT_AR[k]
    return item["label"]


def tied_names(items, means, idxs, kind="max"):
    vals = [means[i] for i in idxs if i > 0]
    if not vals:
        return t("none")
    target = max(vals) if kind == "max" else min(vals)
    tol = 1e-2
    winners = [i for i in idxs if i > 0 and abs(means[i] - target) <= tol]
    return ", ".join(crit_disp(items[i - 1]) for i in winners)


# ===================== SIDEBAR =====================
with st.sidebar:
    lang_choice = st.radio(
        t("language"), ["English", "العربية"],
        index=0 if S.get("lang", "en") == "en" else 1,
        horizontal=True, key="lang_radio",
    )
    S.lang = "en" if lang_choice == "English" else "ar"

    st.header(t("data_input"))
    table = st.file_uploader(t("field_readings"), ["xlsx", "csv"], key=f"tbl_{S.nonce}")
    req_file = st.file_uploader(t("crop_req"), ["xlsx", "csv"], key=f"req_{S.nonce}")
    st.download_button(t("download_template"), requirements_book(cotton_trial()),
                       "lsa_template.xlsx")
    aoi = st.file_uploader(t("aoi"), ["zip", "geojson"], key=f"aoi_{S.nonce}")

    aoi_gdf = None
    aoi_id = getattr(aoi, "file_id", aoi.name if aoi else "none")
    if aoi is not None:
        try:
            aoi_gdf = read_vector_zones(aoi)
        except Exception as error:
            st.error(f"{t('aoi_error')}: {error}")
            aoi_gdf = None

    canals = st.file_uploader(t("canals_opt"), ["zip", "geojson"], key=f"can_{S.nonce}")
    temp_tif = st.file_uploader(t("temp_opt"), ["tif", "tiff"], key=f"tmp_{S.nonce}")
    res = st.number_input(t("cell_size"), 5, 500, 10, key=f"res_{S.nonce}")

    st.header(t("crop_criteria"))
    with st.expander(t("fuzzy_title")):
        st.write(t("fuzzy_a"))
        st.write(t("fuzzy_b"))
        st.write(t("fuzzy_c"))
        st.write(t("fuzzy_d"))

    crop, requirements = None, None
    try:
        source = req_file or table
        if source:
            table_id = getattr(source, "file_id", source.name)
            raw_req = (
                read_table(source, "requirements", strict=req_file is None)
                if req_file or source.name.lower().endswith("xlsx") else None
            )
            if raw_req is not None:
                requirements = clean_requirements(raw_req)
        if requirements is not None:
            table_id = getattr(source, "file_id", source.name)
            crop = st.selectbox(t("crop"), list(requirements["crop"].unique()),
                                key=f"crop_{S.nonce}_{table_id}")
            signature = (table_id, crop)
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
        st.error(f"{t('req_error')}: {error}")

    active = []
    for i, item in enumerate(S.crit):
        k = item["key"]
        with st.expander(crit_disp(item)):
            # تعريفات a,b,c,d تظهر تحت كل معيار مباشرةً
            if item["a"] is not None and item["c"] is not None:
                st.caption(t("fuzzy_trap"))
                st.markdown(f"**{t('fuzzy_a')}**\n\n**{t('fuzzy_b')}**\n\n**{t('fuzzy_c')}**\n\n**{t('fuzzy_d')}**")
            elif item["a"] is not None:
                st.caption(t("fuzzy_inc"))
                st.markdown(f"**{t('fuzzy_a')}**\n\n**{t('fuzzy_b')}**")
            else:
                st.caption(t("fuzzy_dec"))
                st.markdown(f"**{t('fuzzy_c')}**\n\n**{t('fuzzy_d')}**")

            item["use"] = st.checkbox(t("include"), key=bind(key(f"use_{k}"), item["use"]))
            item["critical"] = st.checkbox(t("knockout"),
                                           key=bind(key(f"ko_{k}"), item["critical"]))
            item["w"] = st.slider(t("weight"), 0.0, 1.0, step=.001, format="%.3f",
                                  key=bind(key(f"w_{k}"), float(item["w"])))
            for p in "abcd":
                if item[p] is not None:
                    item[p] = st.slider(p, float(item["lo"]), float(item["hi"]),
                                        key=bind(key(f"{p}_{k}"), float(item[p])),
                                        help=t(f"help_{p}"))
            if st.button(t("del_criterion"), key=key(f"del_{k}")):
                S.crit.pop(i)
                S.ver += 1
                st.rerun()
        if item["use"]:
            active.append(item)

    if crop:
        with st.expander(t("add_criterion")):
            st.text_input(t("name"), key=key("new_name"))
            st.text_input(t("breakpoints"), key=key("new_bp"))
            st.button(t("add"), on_click=add_criterion)
            if "add_error" in S:
                st.error(S.pop("add_error"))

main, side = st.columns([4, 1])
with side:
    st.subheader(t("manage"))
    st.button(t("reset"), on_click=reset)

with main:
    st.title(t("title"))

    # ===== قسم اختيار / رسم المنطقة (ظاهر دائماً) =====
    with st.expander(t("zone_draw_title"), expanded=True):
        st.info(t("zone_instructions"))
        selected_zone = None
        all_zones_label = t("all_zones")
        if aoi_gdf is not None and len(aoi_gdf) > 0:
            zone_names = list(dict.fromkeys(aoi_gdf["zone_name"].astype(str).tolist()))
            selected_zone = st.selectbox(
                t("select_zone"), [all_zones_label] + zone_names,
                key=f"zone_sel_{aoi_id}_{S.nonce}",
            )

        zmap = base_map()
        if aoi_gdf is not None and len(aoi_gdf) > 0:
            for _, row in aoi_gdf.iterrows():
                g_ll = gpd.GeoSeries([row.geometry], crs=UTM).to_crs(4326)
                folium.GeoJson(
                    g_ll.__geo_interface__, name=str(row["zone_name"]),
                    style_function=lambda x: {"color": "blue", "weight": 2, "fillOpacity": 0.08},
                    tooltip=str(row["zone_name"]),
                ).add_to(zmap)
            b = aoi_gdf.to_crs(4326).total_bounds
            zmap.fit_bounds([[b[1], b[0]], [b[3], b[2]]])

        folium.plugins.Draw(
            export=True, position="topleft",
            draw_options={"polyline": False, "rectangle": True, "circle": False,
                          "polygon": True, "marker": False, "circlemarker": False},
            edit_options={"edit": True, "remove": True},
        ).add_to(zmap)

        z_draw = st_folium(
            zmap, height=420, use_container_width=True,
            returned_objects=["all_drawings"],
            key=f"draw_map_{S.nonce}_{aoi_id}",
        )
        drawn_geom = extract_drawn_geom(z_draw.get("all_drawings") if z_draw else None)
        use_drawn = False
        if drawn_geom is not None:
            st.success(t("drawn_area", area=f"{drawn_geom.area / FEDDAN:,.1f}"))
            use_drawn = st.checkbox(t("use_drawn"), value=True,
                                    key=bind(f"use_drawn_{S.nonce}", True))

    if not table or not active:
        st.info(t("info_upload"))
        st.stop()

    st.caption(f"{t('crop_label')}: {crop}")
    try:
        df = read_table(table, "readings")
        columns = ["-"] + list(df.columns)
        table_id = getattr(table, "file_id", table.name)

        def pick(k, label):
            names = aliases(k) | {norm(label)}
            found = next((c for c in df.columns if norm(c) in names), "-")
            return st.selectbox(label, columns, columns.index(found),
                                key=f"map_{k}_{table_id}_{S.nonce}")

        with st.expander(t("column_mapping")):
            coords = {k: pick(k, k.upper()) for k in ["lat", "lon", "x", "y"]}
            mapping = {c["key"]: pick(c["key"], crit_disp(c)) for c in active}

        report = []
        for field, column in {**coords, **mapping}.items():
            if column != "-":
                values = pd.to_numeric(df[column], errors="coerce")
                report.append({
                    t("field"): field, t("column"): str(column),
                    t("valid"): int(values.count()),
                    t("missing_pct"): round(values.isna().mean() * 100, 1),
                    t("min"): values.min(), t("max"): values.max(),
                })
        with st.expander(t("data_quality")):
            st.dataframe(pd.DataFrame(report), hide_index=True)

        geographic = "-" not in (coords["lat"], coords["lon"])
        names = ("lon", "lat") if geographic else ("x", "y")
        if "-" in [coords[n] for n in names]:
            raise ValueError(t("error_map_coords"))
        pts = np.column_stack([pd.to_numeric(df[coords[n]], errors="coerce") for n in names])
        keep = np.isfinite(pts).all(1)
        df, pts = df[keep], pts[keep]
        if len(pts) < 3:
            raise ValueError(t("error_min_points"))
        if geographic:
            pts = np.column_stack(Transformer.from_crs(4326, UTM, always_xy=True)
                                  .transform(pts[:, 0], pts[:, 1]))

        if use_drawn and drawn_geom is not None:
            geom = drawn_geom
        elif aoi_gdf is not None and len(aoi_gdf) > 0:
            if selected_zone and selected_zone != all_zones_label:
                geom = aoi_gdf[aoi_gdf["zone_name"].astype(str) == selected_zone].geometry.union_all()
            else:
                geom = aoi_gdf.geometry.union_all()
        else:
            geom = shapely.MultiPoint(pts).convex_hull.buffer(50)

        xmin, ymin, xmax, ymax = geom.bounds
        step = max(res, np.sqrt((xmax - xmin) * (ymax - ymin) / 3e6))
        if step > res:
            st.warning(t("warning_large_area", step=step))
        xs = np.arange(xmin + step / 2, xmax, step)
        ys = np.arange(ymax - step / 2, ymin, -step)
        X, Y = np.meshgrid(xs, ys)
        inside = shapely.contains_xy(geom, X, Y)
        cells = np.column_stack((X[inside], Y[inside]))

        mus = []
        for c in active:
            k = c["key"]
            if not valid_shape(*(c[p] for p in "abcd")):
                raise ValueError(t("error_breakpoints", label=crit_disp(c)))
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
                    raise ValueError(t("error_map_column", label=crit_disp(c)))
                values = idw(pts, pd.to_numeric(df[mapping[k]], errors="coerce")
                             .to_numpy(float), cells)
            mus.append(fuzzy(values, *(c[p] for p in "abcd")))

        w = np.array([c["w"] for c in active])
        if w.sum() == 0:
            raise ValueError(t("error_weights_zero"))
        w = w / w.sum()
        mu = np.array(mus)
        valid = np.isfinite(mu).all(0)
        if not valid.any():
            raise ValueError(t("error_no_cells"))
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
        st.error(f"{t('analysis_failed')}: {error}")
        st.stop()

    total = valid.sum()
    counts = np.bincount(cls[valid], minlength=5)
    areas = pd.DataFrame({
        t("col_class"): CLASSES,
        t("col_feddan"): counts * step ** 2 / FEDDAN,
        t("col_hectare"): counts * step ** 2 / 1e4,
        t("col_percent"): counts / total * 100,
    }).iloc[::-1]

    labels = [t("none")] + [crit_disp(c) for c in active]
    mu_v = mu[:, valid]
    cls_v = cls[valid]
    si_v = si[valid]
    lim_v = lim[valid]
    valid_idx = list(range(1, len(active) + 1))

    # جدول Subclasses غني بالأضعف والأقوى والسبب
    sub = pd.DataFrame({
        t("col_class"): np.array(CLASSES)[cls_v],
        t("col_limiting"): np.array(labels)[lim_v],
    })
    sub_counts = sub.value_counts().reset_index(name="cells")

    sub_rows = []
    for _, row in sub_counts.iterrows():
        cname = row[t("col_class")]
        lname = row[t("col_limiting")]
        n_cells = int(row["cells"])
        mask = (np.array(CLASSES)[cls_v] == cname) & (np.array(labels)[lim_v] == lname)
        means = [None] + [float(mu_v[j, mask].mean()) for j in range(len(active))]
        weak_mu = min(means[idx] for idx in valid_idx)
        strong_ties = tied_names(active, means, valid_idx, kind="max")
        strong_mu = max(means[idx] for idx in valid_idx)
        l_idx = labels.index(lname) if lname in labels else 0
        ko_flag = (l_idx > 0 and active[l_idx - 1]["critical"] and weak_mu < 0.2)
        reason = (
            (active[l_idx - 1]["advice"] if l_idx > 0 and active[l_idx - 1]["advice"]
             else t("fallback_advice"))
            + (t("ko_note") if ko_flag else "")
        )
        sub_rows.append({
            t("col_class"): cname,
            t("col_limiting"): lname,
            t("col_weak_mu"): round(weak_mu, 3),
            t("col_strong"): strong_ties,
            t("col_strong_mu"): round(strong_mu, 3),
            t("col_reason"): reason,
            t("col_feddan"): n_cells * step ** 2 / FEDDAN,
        })
    sub = pd.DataFrame(sub_rows).sort_values(t("col_feddan"), ascending=False)

    # ملخص كل فئة
    class_rows = []
    for ci, cname in enumerate(CLASSES):
        mask = cls_v == ci
        if not mask.any():
            continue
        n_cells = int(mask.sum())
        means = [None] + [float(mu_v[j, mask].mean()) for j in range(len(active))]
        weak_i = min(valid_idx, key=lambda idx: means[idx])
        strong_ties = tied_names(active, means, valid_idx, kind="max")
        weak_mu = means[weak_i]
        strong_mu = max(means[idx] for idx in valid_idx)
        ko_flag = active[weak_i - 1]["critical"] and weak_mu < 0.2
        reason = (
            active[weak_i - 1]["advice"] or t("fallback_advice")
        ) + (t("ko_note") if ko_flag else "")
        class_rows.append({
            t("col_class"): cname,
            t("col_feddan"): n_cells * step ** 2 / FEDDAN,
            t("col_percent"): n_cells / total * 100,
            t("col_mean_si"): float(si_v[mask].mean()),
            t("col_limiting"): crit_disp(active[weak_i - 1]),
            t("col_weak_mu"): round(weak_mu, 3),
            t("col_strong"): strong_ties,
            t("col_strong_mu"): round(strong_mu, 3),
            t("col_reason"): reason,
        })
    class_summary = pd.DataFrame(class_rows)

    k1, k2, k3 = st.columns(3)
    k1.metric(t("area_feddan"), f"{total * step ** 2 / FEDDAN:,.1f}")
    k2.metric(t("mean_si"), f"{si[valid].mean():.1f}")
    k3.metric(t("suitable_s1s2"), f"{counts[3:].sum() / total:.1%}")

    opacity = st.slider(t("opacity"), 0.0, 1.0, .7)
    to_ll = Transformer.from_crs(UTM, 4326, always_xy=True)
    to_utm = Transformer.from_crs(4326, UTM, always_xy=True)
    boundary = gpd.GeoSeries([geom], crs=UTM).to_crs(4326)
    west, south, east, north = boundary.total_bounds
    lon, lat = np.meshgrid(np.linspace(west, east, 800), np.linspace(south, north, 800))
    px_, py_ = to_utm.transform(lon, lat)
    col = ((px_ - xmin) // step).astype(int)
    row = ((ymax - py_) // step).astype(int)
    ok = (col >= 0) & (col < len(xs)) & (row >= 0) & (row < len(ys))
    view = np.full(lon.shape, -1)
    view[ok] = r["cls"][row[ok], col[ok]]
    palette = np.array(
        [[int(h[i:i + 2], 16) for i in (1, 3, 5)] + [255] for h in COLORS]
        + [[0, 0, 0, 0]], dtype=np.uint8
    )

    legend = " &nbsp; ".join(
        f"<span style='color:{c}'>&#9632;</span> {n}"
        for n, c in zip(CLASSES[::-1], COLORS[::-1])
    )
    fmap = base_map()
    folium.raster_layers.ImageOverlay(
        palette[view], [[south, west], [north, east]],
        opacity=opacity, mercator_project=True, name="Suitability"
    ).add_to(fmap)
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
            # أقوى عامل في نقطة الكليك مع التعادل
            m_col = mu[:, np.where(valid)[0][min(
                np.argmin(np.abs(cells[:, 0] - x) + np.abs(cells[:, 1] - y)),
                len(cells) - 1
            )]]
            max_m = float(np.max(m_col))
            strong_click = ", ".join(
                crit_disp(active[jj]) for jj in range(len(active))
                if abs(m_col[jj] - max_m) <= 1e-2
            )
            st.info(
                f"{t('click_si')}: {r['si'][i, j]:.1f} | "
                f"{t('click_class')}: {CLASSES[r['cls'][i, j]]} | "
                f"{t('click_weakest')}: {labels[r['lim'][i, j]]} | "
                f"{t('click_strongest')}: {strong_click}"
            )

    st.dataframe(areas.round(2), hide_index=True)
    c1, c2 = st.columns(2)
    colors = dict(zip(CLASSES, COLORS))
    c1.plotly_chart(px.pie(areas, names=t("col_class"), values=t("col_feddan"),
                           color=t("col_class"), color_discrete_map=colors))
    c2.plotly_chart(px.bar(areas, x=t("col_class"), y=t("col_feddan"), text_auto=".1f",
                           color=t("col_class"), color_discrete_map=colors))

    st.subheader(t("subclasses"))
    tab1, tab2 = st.tabs([t("tab_sub"), t("tab_class")])
    with tab1:
        st.dataframe(sub.round(2), hide_index=True)
    with tab2:
        st.dataframe(class_summary.round(2), hide_index=True)

    st.subheader(t("recommendations"))
    share = np.bincount(lim[valid], minlength=len(labels)) / total
    advice = [
        f"{labels[i]} ({share[i]:.0%} {t('of_area')}): "
        + (active[i - 1]["advice"] or t("fallback_advice"))
        for i in np.argsort(share)[::-1] if i and share[i] >= .05
    ]
    advice = advice or [t("no_dominant")]
    for line in advice:
        st.write(f"- {line}")

    with st.expander(t("ahp_title")):
        st.caption(t("ahp_caption"))
        short = [crit_disp(c) for c in active]
        ratio = np.where(w > 0, w, .001)
        start = pd.DataFrame(ratio[:, None] / ratio[None, :], index=short, columns=short)
        if len(active) <= 15:
            matrix = st.data_editor(start, key=key("ahp" + "".join(short))).to_numpy(float)
            if (matrix[np.triu_indices(len(active), 1)] > 0).all():
                new_w, cr = ahp(matrix)
                st.write(f"{t('cr')} = {cr:.3f}")

                def apply_weights(items=active, values=new_w):
                    for item, value in zip(items, values):
                        item["w"] = float(value)
                    S.ver += 1

                st.button(t("apply_weights"), disabled=cr >= .1, on_click=apply_weights)
            else:
                st.error(t("must_positive"))

weights = pd.DataFrame({
    t("field"): [crit_disp(c) for c in active],
    t("weight"): w,
})
current = [
    [crop, c["label"], c["a"], c["b"], c["c"], c["d"], c["w"],
     "yes" if c["critical"] else "no", "yes" if c["use"] else "no", c["advice"]]
    for c in S.crit
]
with side:
    st.subheader(t("save_as"))
    st.download_button(t("dl_req"), requirements_book(current), "requirements.xlsx")
    st.download_button(t("dl_tif"), make_tif(r), "suitability.tif")
    st.download_button(t("dl_csv"), areas.to_csv(index=False), "areas.csv")
    st.download_button(t("dl_html"), fmap.get_root().render(), "map.html")
    if st.button(t("export_png")):
        st.download_button(t("dl_png"), to_png(make_figure(r, geom)), "map.png")
    if st.button(t("gen_pdf")):
        st.download_button(
            t("dl_pdf"),
            make_pdf(r, geom, areas, weights, advice, crop),
            "report.pdf",
        )
