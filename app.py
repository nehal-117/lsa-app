import io
import json
import re
import tempfile
import zipfile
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
    "lat": ["lat", "latitude"],
    "lon": ["lon", "long", "longitude"],
    "x": ["x_utm", "x", "easting"],
    "y": ["y_utm", "y", "northing"],
    "ece": ["ece_ds_m", "ece", "salinity"],
    "wt": ["wt_cm", "water_table"],
    "canal": ["canal_dist_m", "canal_distance"],
    "temp": ["temp_c", "temperature"],
    "clay": ["clay_pct", "clay"],
    "depth": ["soil_depth_cm", "soil_depth"],
    "ph": ["ph", "soil_ph"],
    "yes": ["yes", "y", "true", "1", "10"],
    "name": ["name", "zone", "zones", "zone_name", "label", "id", "fid"],
}
HEADERS = [
    "crop",
    "criterion",
    "a",
    "b",
    "c",
    "d",
    "weight",
    "knockout",
    "include",
    "advice",
]
ALIAS_FILE = Path(__file__).with_name("column_aliases.json")
EXTRA = json.loads(ALIAS_FILE.read_text(encoding="utf-8")) if ALIAS_FILE.exists() else {}

CRIT_AR = {
    "ece": "ملوحة التربة (ECe)",
    "wt": "عمق المياه الجوفية (WT)",
    "canal": "البعد عن الترعة",
    "temp": "حرارة الصيف",
    "clay": "نسبة الطين",
    "depth": "عمق التربة",
    "ph": "حموضة التربة (pH)",
}

I18N = {
    "en": {
        "language": "Language / اللغة",
        "data_input": "Data input",
        "field_readings": "Field readings",
        "crop_req": "Crop requirements (or a sheet in the readings file)",
        "download_template": "Download Excel template",
        "aoi": "AOI (.zip / .geojson)",
        "select_zone": "Select zone (if AOI has zones)",
        "all_zones": "All zones",
        "canals_opt": "Canals override (optional)",
        "temp_opt": "Temperature GeoTIFF override (optional)",
        "cell_size": "Cell size (m)",
        "crop_criteria": "Crop and criteria",
        "crop": "Crop",
        "req_error": "Requirements error",
        "aoi_error": "AOI error",
        "crs_warning": "{name} has no CRS; assuming EPSG:4326.",
        "include": "Include",
        "knockout": "Knock-out",
        "weight": "Weight",
        "del_criterion": "Delete criterion",
        "add_criterion": "Add criterion",
        "name": "Name",
        "breakpoints": "Breakpoints a,b,c,d",
        "add": "Add",
        "add_err": "Use a unique name and a,b,c,d (e.g. ,,5,10).",
        "fuzzy_title": "Fuzzy membership a, b, c, d definitions",
        "fuzzy_explain": (
            "• a = Lower Bound: membership starts rising from 0.0.\n"
            "• b = Start of Optimum: membership reaches 1.0.\n"
            "• c = End of Optimum: membership leaves 1.0 and starts falling.\n"
            "• d = Upper Bound: membership falls to 0.0.\n"
            "Use a,b for increasing criteria, c,d for decreasing criteria, or all a,b,c,d for trapezoidal."
        ),
        "help_a": "a: Lower Bound — μ starts rising from 0.0",
        "help_b": "b: Start of Optimum — μ reaches 1.0",
        "help_c": "c: End of Optimum — μ starts falling from 1.0",
        "help_d": "d: Upper Bound — μ falls to 0.0",
        "manage": "Manage",
        "reset": "Delete / Reset Session",
        "save_as": "Save As",
        "dl_req": "Requirements (xlsx)",
        "dl_tif": "GeoTIFF",
        "dl_csv": "Areas CSV",
        "dl_html": "HTML map",
        "export_png": "Export map (PNG)",
        "dl_png": "Download PNG",
        "gen_pdf": "Generate PDF Report",
        "dl_pdf": "Download PDF",
        "title": "Land Suitability Analysis",
        "info_upload": "Upload field readings and crop requirements.",
        "crop_label": "Crop",
        "column_mapping": "Column mapping",
        "data_quality": "Data quality report",
        "field": "Field",
        "column": "Column",
        "valid": "Valid",
        "missing_pct": "Missing %",
        "min": "Min",
        "max": "Max",
        "analysis_failed": "Analysis failed",
        "area_feddan": "Area (feddan)",
        "mean_si": "Mean SI",
        "suitable_s1s2": "Suitable S1+S2",
        "opacity": "Opacity",
        "click_si": "SI",
        "click_class": "Class",
        "click_weakest": "Weakest/Limiting",
        "click_strongest": "Strongest",
        "subclasses": "Subclasses",
        "tab_sub": "By Limiting Factor (Subclasses)",
        "tab_class": "Class Summary (Strongest/Weakest)",
        "recommendations": "Recommendations",
        "of_area": "of area",
        "fallback_advice": "Field assessment is recommended.",
        "no_dominant": "No dominant limiting factor.",
        "ahp_title": "Advanced: AHP pairwise matrix",
        "ahp_caption": "Edit values above the diagonal (Saaty 1/9 to 9).",
        "cr": "CR",
        "apply_weights": "Apply weights",
        "must_positive": "All values must be positive.",
        "col_class": "Class",
        "col_limiting": "Limiting factor (pixel)",
        "col_weak_mean": "Weakest (mean μ)",
        "col_weak_mu": "Weakest mean μ",
        "col_strong": "Strongest (ties shown)",
        "col_strong_mu": "Strongest mean μ",
        "col_reason": "Reason",
        "col_feddan": "Feddan",
        "col_hectare": "Hectare",
        "col_percent": "Percent %",
        "col_mean_si": "Mean SI",
        "none": "None",
        "ko_note": " — below knock-out 0.20",
        "zone_draw_title": "Select / Draw Zone (اختيار أو رسم المنطقة)",
        "drawn_area": "Drawn polygon area: {area} feddan",
        "use_drawn": "Use drawn polygon for analysis",
        "error_map_coords": "Map Lat/Lon or X/Y columns.",
        "error_min_points": "At least 3 points with coordinates are required.",
        "error_no_cells": "No valid cells inside the boundary.",
        "error_weights_zero": "Weights cannot all be zero.",
        "error_breakpoints": "{label}: breakpoints must be a<b<=c<d.",
        "error_map_column": "Map a column for {label}, or exclude it.",
        "warning_large_area": "Large area: cell size raised to {step:.0f} m.",
    },
    "ar": {
        "language": "اللغة / Language",
        "data_input": "مدخلات البيانات",
        "field_readings": "القراءات الميدانية",
        "crop_req": "متطلبات المحصول (أو شيت داخل ملف القراءات)",
        "download_template": "تحميل قالب إكسل",
        "aoi": "حدود المنطقة AOI (.zip / .geojson)",
        "select_zone": "اختر المنطقة (إذا كان الملف يحتوي مناطق)",
        "all_zones": "كل المناطق",
        "canals_opt": "مسار الترع (اختياري)",
        "temp_opt": "طبقة حرارة GeoTIFF (اختياري)",
        "cell_size": "حجم الخلية (متر)",
        "crop_criteria": "المحصول والمعايير",
        "crop": "المحصول",
        "req_error": "خطأ في متطلبات المحصول",
        "aoi_error": "خطأ في ملف الحدود",
        "crs_warning": "{name} بدون نظام إحداثيات؛ سيتم افتراض EPSG:4326.",
        "include": "تضمين",
        "knockout": "معيار قاطع",
        "weight": "الوزن",
        "del_criterion": "حذف المعيار",
        "add_criterion": "إضافة معيار",
        "name": "الاسم",
        "breakpoints": "نقاط القطع a,b,c,d",
        "add": "إضافة",
        "add_err": "استخدم اسمًا فريدًا ونقاط a,b,c,d (مثال: ,,5,10).",
        "fuzzy_title": "تعريف نقاط الدالة الضبابية a, b, c, d",
        "fuzzy_explain": (
            "• a = بداية التسامح (Lower Bound): تبدأ عندها درجة الملاءمة بالارتفاع من 0.0.\n"
            "• b = بداية النطاق الأمثل (Start of Optimum): تصل عندها درجة الملاءمة إلى 1.0.\n"
            "• c = نهاية النطاق الأمثل (End of Optimum): ينتهي عندها النطاق الأمثل وتبدأ بالانخفاض.\n"
            "• d = الحد الأقصى للتسامح (Upper Bound): تهبط عندها درجة الملاءمة إلى 0.0.\n"
            "استخدم a,b للمعايير التزايدية، و c,d للمعايير التناقصية، أو a,b,c,d للمعايير شبه المنحرفة."
        ),
        "help_a": "a: بداية التسامح — تبدأ عندها μ بالارتفاع من 0.0",
        "help_b": "b: بداية النطاق الأمثل — تصل عندها μ إلى 1.0",
        "help_c": "c: نهاية النطاق الأمثل — تبدأ عندها μ بالانخفاض من 1.0",
        "help_d": "d: الحد الأقصى للتسامح — تهبط عندها μ إلى 0.0",
        "manage": "إدارة",
        "reset": "حذف / إعادة ضبط الجلسة",
        "save_as": "حفظ باسم",
        "dl_req": "متطلبات المحصول (xlsx)",
        "dl_tif": "ملف GeoTIFF",
        "dl_csv": "المساحات CSV",
        "dl_html": "خريطة HTML",
        "export_png": "تصدير الخريطة (PNG)",
        "dl_png": "تحميل PNG",
        "gen_pdf": "توليد تقرير PDF",
        "dl_pdf": "تحميل PDF",
        "title": "تحليل ملاءمة الأراضي",
        "info_upload": "يرجى رفع القراءات الميدانية ومتطلبات المحصول.",
        "crop_label": "المحصول",
        "column_mapping": "مطابقة الأعمدة",
        "data_quality": "تقرير جودة البيانات",
        "field": "الحقل",
        "column": "العمود",
        "valid": "القيم الصحيحة",
        "missing_pct": "نسبة الفقد %",
        "min": "أقل قيمة",
        "max": "أكبر قيمة",
        "analysis_failed": "فشل التحليل",
        "area_feddan": "المساحة (فدان)",
        "mean_si": "متوسط مؤشر الصلاحية",
        "suitable_s1s2": "المناسب (S1+S2)",
        "opacity": "الشفافية",
        "click_si": "مؤشر الصلاحية",
        "click_class": "الفئة",
        "click_weakest": "الأضعف/المحدد",
        "click_strongest": "الأقوى",
        "subclasses": "الفئات الفرعية",
        "tab_sub": "حسب العامل المحدد (فئات فرعية)",
        "tab_class": "ملخص الفئات (الأقوى/الأضعف)",
        "recommendations": "التوصيات",
        "of_area": "من المساحة",
        "fallback_advice": "يوصى بإجراء مسح ميداني.",
        "no_dominant": "لا يوجد عامل محدد سائد.",
        "ahp_title": "متقدم: مصفوفة المقارنات الزوجية AHP",
        "ahp_caption": "عدّل القيم فوق القطر (Saaty من 1/9 إلى 9).",
        "cr": "نسبة الاتساق CR",
        "apply_weights": "تطبيق الأوزان",
        "must_positive": "جميع القيم يجب أن تكون موجبة.",
        "col_class": "الفئة",
        "col_limiting": "العامل المحدد (بكسل)",
        "col_weak_mean": "الأضعف (متوسط μ)",
        "col_weak_mu": "متوسط μ للأضعف",
        "col_strong": "أقوى عامل (مع المتعادلين)",
        "col_strong_mu": "متوسط μ للأقوى",
        "col_reason": "السبب",
        "col_feddan": "المساحة (فدان)",
        "col_hectare": "المساحة (هكتار)",
        "col_percent": "النسبة %",
        "col_mean_si": "متوسط SI",
        "none": "لا يوجد",
        "ko_note": " — أقل من حد القطع 0.20",
        "zone_draw_title": "اختيار / رسم المنطقة (Zone)",
        "drawn_area": "مساحة المضلع المرسوم: {area} فدان",
        "use_drawn": "استخدام المضلع المرسوم في التحليل",
        "error_map_coords": "يرجى مطابقة أعمدة Lat/Lon أو X/Y.",
        "error_min_points": "مطلوب 3 نقاط على الأقل بإحداثيات صحيحة.",
        "error_no_cells": "لا توجد خلايا صالحة داخل حدود المنطقة.",
        "error_weights_zero": "لا يمكن أن تكون كل الأوزان صفراً.",
        "error_breakpoints": "{label}: نقاط القطع يجب أن تكون a<b<=c<d.",
        "error_map_column": "يرجى مطابقة عمود للمعيار {label} أو استبعاده.",
        "warning_large_area": "المساحة كبيرة: تم رفع حجم الخلية إلى {step:.0f} م.",
    },
}


def t(k, **kw):
    lang = S.get("lang", "en")
    s = I18N.get(lang, I18N["en"]).get(k, I18N["en"].get(k, k))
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
        "key": canonical(label),
        "label": label,
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "w": weight,
        "critical": critical,
        "use": use,
        "advice": advice,
        "lo": min(nums) - span if min(nums) < 0 else 0.0,
        "hi": max(nums) + span,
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
        items.append(
            make_item(
                str(row["criterion"]).strip(),
                *(number(row[p]) for p in "abcd"),
                number(row.get("weight")),
                flag(row.get("knockout"), False),
                flag(row.get("include"), True),
                "" if pd.isna(advice) else str(advice),
            )
        )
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
    readings = [
        "Lat",
        "Lon",
        "ECe_dS_m",
        "WT_cm",
        "Canal_Dist_m",
        "Temp_C",
        "Clay_Pct",
        "Soil_Depth_cm",
        "pH",
    ]
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame(columns=readings).to_excel(writer, sheet_name="Readings", index=False)
        pd.DataFrame(rows, columns=HEADERS).to_excel(
            writer, sheet_name="Requirements", index=False
        )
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
    return [
        ["Cotton", n, a, b, c, d, w, k, "yes", adv]
        for n, a, b, c, d, w, k, adv in values
    ]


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
        st.warning(t("crs_warning", name=file.name))
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(UTM).geometry.union_all()


def read_vector_zones(file):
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
    gdf = gdf.to_crs(UTM)
    gdf["geometry"] = gdf.geometry.buffer(0)
    name_col = None
    for col in gdf.columns:
        if col == gdf.geometry.name:
            continue
        if norm(col) in aliases("name") or norm(col) in {
            norm(x) for x in ["zone", "zones", "zone_name", "اسم", "المنطقة", "المناطق", "الاسم"]
        }:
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
    ri = [
        0, 0, 0, .58, .9, 1.12, 1.24, 1.32, 1.41, 1.45, 1.49,
        1.51, 1.48, 1.56, 1.57, 1.59,
    ]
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
    ax.imshow(
        np.ma.masked_less(r["cls"], 0),
        cmap=ListedColormap(COLORS),
        vmin=-.5,
        vmax=4.5,
        extent=extent,
        interpolation="nearest",
    )
    for part in getattr(geom, "geoms", [geom]):
        ax.plot(*part.exterior.xy, color="black", lw=1)
    ax.legend(
        handles=[Patch(color=c, label=n) for n, c in zip(CLASSES, COLORS)][::-1],
        loc="upper left",
        bbox_to_anchor=(1, 1),
    )
    ax.annotate(
        "N",
        xy=(.95, .97),
        xytext=(.95, .87),
        xycoords="axes fraction",
        ha="center",
        arrowprops={"arrowstyle": "->"},
    )
    ax.set(
        title="Land Suitability Map (UTM 36N)",
        xlabel="Easting (m)",
        ylabel="Northing (m)",
        aspect="equal",
    )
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
        with mem.open(
            driver="GTiff",
            count=3,
            dtype="float32",
            nodata=-9999,
            height=data.shape[1],
            width=data.shape[2],
            crs=f"EPSG:{UTM}",
            transform=from_origin(r["x0"], r["y0"], r["res"], r["res"]),
        ) as dst:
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


def crit_disp(item_or_label):
    if isinstance(item_or_label, dict):
        k = item_or_label["key"]
        lbl = item_or_label["label"]
    else:
        k = canonical(item_or_label)
        lbl = str(item_or_label)
    if S.get("lang") == "ar" and k in CRIT_AR:
        return CRIT_AR[k]
    return lbl


# ===================== SIDEBAR =====================
with st.sidebar:
    lang_choice = st.radio(
        t("language"),
        ["English", "العربية"],
        index=0 if S.get("lang", "en") == "en" else 1,
        horizontal=True,
        key="lang_radio",
    )
    S.lang = "en" if lang_choice == "English" else "ar"

    st.header(t("data_input"))
    table = st.file_uploader(t("field_readings"), ["xlsx", "csv"], key=f"tbl_{S.nonce}")
    req_file = st.file_uploader(
        t("crop_req"), ["xlsx", "csv"], key=f"req_{S.nonce}"
    )
    st.download_button(
        t("download_template"), requirements_book(cotton_trial()), "lsa_template.xlsx"
    )
    aoi = st.file_uploader(t("aoi"), ["zip", "geojson"], key=f"aoi_{S.nonce}")

    aoi_gdf = None
    selected_zone = None
    all_zones_label = t("all_zones")
    aoi_id = getattr(aoi, "file_id", aoi.name if aoi else "none")
    if aoi is not None:
        try:
            aoi_gdf = read_vector_zones(aoi)
        except Exception as error:
            st.sidebar.error(f"{t('aoi_error')}: {error}")
            aoi_gdf = None
    if aoi_gdf is not None and len(aoi_gdf) > 0:
        zone_names = list(dict.fromkeys(aoi_gdf["zone_name"].astype(str).tolist()))
        zone_options = [all_zones_label] + zone_names
        selected_zone = st.selectbox(
            t("select_zone"),
            zone_options,
            key=f"zone_sel_{aoi_id}_{S.nonce}",
        )

    canals = st.file_uploader(
        t("canals_opt"), ["zip", "geojson"], key=f"can_{S.nonce}"
    )
    temp_tif = st.file_uploader(
        t("temp_opt"), ["tif", "tiff"], key=f"tmp_{S.nonce}"
    )
    res = st.number_input(t("cell_size"), 5, 500, 10, key=f"res_{S.nonce}")

    st.header(t("crop_criteria"))
    with st.expander(t("fuzzy_title")):
        st.write(t("fuzzy_explain"))

    crop, requirements = None, None
    try:
        source = req_file or table
        if source:
            table_id = getattr(source, "file_id", source.name)
            raw_req = (
                read_table(source, "requirements", strict=req_file is None)
                if req_file or source.name.lower().endswith("xlsx")
                else None
            )
            if raw_req is not None:
                requirements = clean_requirements(raw_req)
        if requirements is not None:
            table_id = getattr(source, "file_id", source.name)
            crop = st.selectbox(
                t("crop"),
                list(requirements["crop"].unique()),
                key=f"crop_{S.nonce}_{table_id}",
            )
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
            item["use"] = st.checkbox(
                t("include"), key=bind(key(f"use_{k}"), item["use"])
            )
            item["critical"] = st.checkbox(
                t("knockout"), key=bind(key(f"ko_{k}"), item["critical"])
            )
            item["w"] = st.slider(
                t("weight"),
                0.0,
                1.0,
                step=.001,
                format="%.3f",
                key=bind(key(f"w_{k}"), float(item["w"])),
            )
            for p in "abcd":
                if item[p] is not None:
                    item[p] = st.slider(
                        p,
                        float(item["lo"]),
                        float(item["hi"]),
                        key=bind(key(f"{p}_{k}"), float(item[p])),
                        help=t(f"help_{p}"),
                    )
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

    # Zone draw / select map
    with st.expander(t("zone_draw_title"), expanded=False):
        zmap = base_map()
        if aoi_gdf is not None and len(aoi_gdf) > 0:
            for _, row in aoi_gdf.iterrows():
                g_ll = gpd.GeoSeries([row.geometry], crs=UTM).to_crs(4326)
                folium.GeoJson(
                    g_ll.__geo_interface__,
                    name=str(row["zone_name"]),
                    style_function=lambda x: {
                        "color": "blue",
                        "weight": 2,
                        "fillOpacity": 0.08,
                    },
                    tooltip=str(row["zone_name"]),
                ).add_to(zmap)
            b = aoi_gdf.to_crs(4326).total_bounds
            zmap.fit_bounds([[b[1], b[0]], [b[3], b[2]]])
        folium.plugins.Draw(
            export=True,
            position="topleft",
            draw_options={
                "polyline": False,
                "rectangle": True,
                "circle": False,
                "polygon": True,
                "marker": False,
                "circlemarker": False,
            },
            edit_options={"edit": True, "remove": True},
        ).add_to(zmap)
        z_draw = st_folium(
            zmap,
            height=400,
            use_container_width=True,
            returned_objects=["all_drawings"],
            key=f"draw_map_{S.nonce}_{aoi_id}",
        )
        drawn_geom = extract_drawn_geom(z_draw.get("all_drawings") if z_draw else None)
        use_drawn = False
        if drawn_geom is not None:
            st.caption(t("drawn_area", area=f"{drawn_geom.area / FEDDAN:,.1f}"))
            use_drawn = st.checkbox(
                t("use_drawn"),
                value=True,
                key=bind(f"use_drawn_{S.nonce}", True),
            )

    if not table or not active:
        st.info(t("info_upload"))
        st_folium(
            base_map(),
            height=600,
            use_container_width=True,
            returned_objects=[],
            key=f"base_{S.nonce}",
        )
        st.stop()

    st.caption(f"{t('crop_label')}: {crop}")
    try:
        df = read_table(table, "readings")
        columns = ["-"] + list(df.columns)
        table_id = getattr(table, "file_id", table.name)

        def pick(k, label):
            names = aliases(k) | {norm(label)}
            found = next((c for c
