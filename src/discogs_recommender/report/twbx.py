"""Build a packaged Tableau workbook (.twbx) from the CSVs that ``report.tableau`` writes.

Two dashboards, styled like the Apple Music Tableau dashboards (grey banner,
KPI tiles, rounded grey-bordered cards, slate marks, no gridlines):

- **Vinyl DNA**: collection/wantlist KPIs, top styles, top labels,
  styles × decade heatmap, release years.
- **Discoveries**: keeper KPIs, kept per weekly list, keep rate by route,
  sound vs demand scatter, taste-profile map, pick list.

The CSVs are packaged inside the .twbx, so the file opens anywhere (including
Tableau Public). To pick up a new weekly run, re-export and rebuild it.
The XML mirrors what Tableau Desktop 2026.2 writes for CSV (textscan) sources.
"""

from __future__ import annotations

import hashlib
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import pandas as pd

INK, MUTED, SILVER, BORDER, BANNER = "#1b1b1b", "#5c6068", "#a7acad", "#818b91", "#d3d3d3"
FONT = ".AppleSystemUIFont"
BUILD = "2026.2.3 (20262.26.0912.1023)"

# ── Data sources ──────────────────────────────────────────────────────────────

DIMENSION_NUMBERS = {"release_id", "year", "version", "rank"}  # numbers that are labels, not quantities
REMOTE_TYPE = {"string": 129, "integer": 20, "real": 5, "date": 133}


def _id(seed: str, n: int = 28) -> str:
    """A stable Tableau-style lowercase id, so rebuilding gives the same XML."""
    return hashlib.sha1(seed.encode()).hexdigest()[:n]


def _guid(seed: str) -> str:
    return str(uuid.UUID(hashlib.md5(seed.encode()).hexdigest())).upper()


@dataclass
class Source:
    table: str                      # CSV stem, e.g. "picks"
    df: pd.DataFrame
    types: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for c in self.df.columns:
            d = self.df[c].dtype
            self.types[c] = ("date" if c.endswith("_date") else "integer" if pd.api.types.is_integer_dtype(d)
                             else "real" if pd.api.types.is_float_dtype(d) else "string")

    @property
    def name(self) -> str:
        return f"federated.{_id('ds' + self.table)}"

    @property
    def conn(self) -> str:
        return f"textscan.{_id('tx' + self.table)}"

    @property
    def object_id(self) -> str:
        return f"{self.table}.csv_{_guid(self.table).replace('-', '')}"

    def role(self, col: str) -> tuple[str, str]:
        t = self.types[col]
        if t in ("integer", "real") and col not in DIMENSION_NUMBERS:
            return "measure", "quantitative"
        return "dimension", ("ordinal" if t in ("integer", "date") else "nominal")

    def column_decl(self, col: str) -> str:
        role, typ = self.role(col)
        return f"<column datatype='{self.types[col]}' name='[{col}]' role='{role}' type='{typ}' />"

    def _columns_xml(self) -> str:
        return "".join(f"<column datatype='{self.types[c]}' name={quoteattr(c)} ordinal='{i}' />"
                       for i, c in enumerate(self.df.columns))

    def _relation(self) -> str:
        return (f"<relation connection='{self.conn}' name='{self.table}.csv' table='[{self.table}#csv]' type='table'>"
                f"<columns character-set='UTF-8' header='yes' locale='en_US' separator=','>{self._columns_xml()}"
                "</columns></relation>")

    def xml(self, palettes: dict[str, dict[str, str]]) -> str:
        recs = []
        for i, c in enumerate(self.df.columns):
            t = self.types[c]
            agg = {"string": "Count", "date": "Year"}.get(t, "Sum")
            extra = ("<scale>1</scale><width>1073741823</width>" if t == "string" else "")
            recs.append(
                f"<metadata-record class='column'><remote-name>{escape(c)}</remote-name>"
                f"<remote-type>{REMOTE_TYPE[t]}</remote-type><local-name>[{escape(c)}]</local-name>"
                f"<parent-name>[{self.table}.csv]</parent-name><remote-alias>{escape(c)}</remote-alias>"
                f"<ordinal>{i}</ordinal><local-type>{t}</local-type><aggregation>{agg}</aggregation>{extra}"
                f"<contains-null>true</contains-null>"
                + ("<collation flag='0' name='LEN_RUS' />" if t == "string" else "")
                + f"<object-id>[{self.object_id}]</object-id></metadata-record>")
        capability = (
            "<metadata-record class='capability'><remote-name /><remote-type>0</remote-type>"
            f"<parent-name>[{self.table}.csv]</parent-name><remote-alias /><aggregation>Count</aggregation>"
            "<contains-null>true</contains-null><attributes>"
            "<attribute datatype='string' name='character-set'>&quot;UTF-8&quot;</attribute>"
            "<attribute datatype='string' name='collation'>&quot;en_US&quot;</attribute>"
            "<attribute datatype='string' name='field-delimiter'>&quot;,&quot;</attribute>"
            "<attribute datatype='string' name='header-row'>&quot;true&quot;</attribute>"
            "<attribute datatype='string' name='locale'>&quot;en_US&quot;</attribute>"
            "<attribute datatype='string' name='single-char'>&quot;&quot;</attribute>"
            "</attributes></metadata-record>")
        colours = ""
        for col, mapping in palettes.items():
            if col in self.df.columns:
                colours += (f"<encoding attr='color' field='[none:{col}:nk]' type='palette'>"
                            + "".join(f"<map to='{hexc}'><bucket>&quot;{escape(v)}&quot;</bucket></map>"
                                      for v, hexc in mapping.items()) + "</encoding>")
        style = f"<style><style-rule element='mark'>{colours}</style-rule></style>" if colours else ""
        return (
            f"<datasource caption='{self.table}' inline='true' name='{self.name}' version='18.1'>"
            "<connection class='federated'><named-connections>"
            f"<named-connection caption='{self.table}' name='{self.conn}'>"
            f"<connection class='textscan' directory='Data/tableau' filename='{self.table}.csv' password='' "
            "server='' workgroup-auth-mode='as-is' /></named-connection></named-connections>"
            f"{self._relation()}<metadata-records>{capability}{''.join(recs)}</metadata-records></connection>"
            "<aliases enabled='yes' />"
            + "".join(self.column_decl(c) for c in self.df.columns)
            + f"<column caption='{self.table}.csv' datatype='table' "
              f"name='[__tableau_internal_object_id__].[{self.object_id}]' role='measure' type='quantitative' />"
            + "<layout dim-ordering='alphabetic' measure-ordering='alphabetic' show-structure='true' />"
            + style
            + "<semantic-values><semantic-value key='[Country].[Name]' value='&quot;United States&quot;' />"
              "</semantic-values>"
            + f"<object-graph><objects><object caption='{self.table}.csv' id='{self.object_id}'>"
              f"<properties context=''>{self._relation()}</properties></object></objects></object-graph>"
            + "</datasource>")


# ── Worksheets ────────────────────────────────────────────────────────────────

_AGG = {"sum": "Sum", "avg": "Avg", "cnt": "Count", "ctd": "CountD", "none": "None"}


@dataclass
class Sheet:
    name: str
    src: Source
    title: str
    mark: str = "Bar"
    rows: list[str] = field(default_factory=list)   # instance refs like "none:style:nk"
    cols: list[str] = field(default_factory=list)
    color: str | None = None
    text: list[str] = field(default_factory=list)
    label: str | None = None                        # formatted KPI label (Tableau text with <refs>)
    filters: dict[str, str] = field(default_factory=dict)  # instance -> required member
    sort: tuple[str, str, str] | None = None        # (dimension, measure, shelf)
    heat: bool = False
    mark_color: str | None = MUTED
    disaggregate: bool = False
    hide_axes: bool = False
    formats: dict[str, str] = field(default_factory=dict)  # instance -> Tableau number format
    show_labels: bool = False

    def ref(self, inst: str) -> str:
        return f"[{self.src.name}].[{inst}]"

    def _instances(self) -> list[str]:
        used = self.rows + self.cols + self.text + list(self.filters)
        used += [self.color] if self.color else []
        used += [self.sort[0], self.sort[1]] if self.sort else []
        return list(dict.fromkeys(used))

    def _deps(self) -> str:
        insts = self._instances()
        cols = sorted({i.split(":")[1] for i in insts})
        out = "".join(self.src.column_decl(c) for c in cols)
        for i in insts:
            agg, col, kind = i.split(":")
            typ = {"nk": "nominal", "ok": "ordinal", "qk": "quantitative"}[kind]
            out += (f"<column-instance column='[{col}]' derivation='{_AGG[agg]}' name='[{i}]' pivot='key' "
                    f"type='{typ}' />")
        return f"<datasource-dependencies datasource='{self.src.name}'>{out}</datasource-dependencies>"

    def _filters(self) -> str:
        out = ""
        for inst, member in self.filters.items():
            out += (f"<filter class='categorical' column='{self.ref(inst)}'>"
                    f"<groupfilter function='member' level='[{inst}]' member='&quot;{escape(member)}&quot;' "
                    "user:ui-domain='database' user:ui-enumeration='inclusive' user:ui-marker='enumerate' />"
                    "</filter>")
        if self.sort:
            dim, meas, shelf = self.sort
            out += (f"<shelf-sorts><shelf-sort-v2 dimension-to-sort='{self.ref(dim)}' direction='DESC' "
                    f"is-on-innermost-dimension='true' measure-to-sort-by='{self.ref(meas)}' shelf='{shelf}' />"
                    "</shelf-sorts>")
        if self.filters:
            out += "<slices>" + "".join(f"<column>{self.ref(i)}</column>" for i in self.filters) + "</slices>"
        return out

    def _style(self) -> str:
        fmt = "".join(f"<format attr='text-format' field='{self.ref(i)}' value='{v}' />" for i, v in self.formats.items())
        heat = (f"<style-rule element='mark'><encoding attr='color' field='{self.ref(self.color)}' "
                "palette='gray_10_0' type='interpolated' /></style-rule>") if self.heat and self.color else ""
        hide = ""
        if self.hide_axes:
            hide = "".join(f"<format attr='display' class='0' field='{self.ref(i)}' scope='{s}' value='false' />"
                           for s, shelf in (("rows", self.rows), ("cols", self.cols)) for i in shelf
                           if i.endswith(":qk"))
        return (
            "<style>"
            f"<style-rule element='axis'><format attr='stroke-size' value='0' /><format attr='line-visibility' "
            f"value='off' /><format attr='tick-color' value='#00000000' />{hide}</style-rule>"
            f"<style-rule element='cell'>{fmt}</style-rule><style-rule element='label'>{fmt}</style-rule>"
            f"{heat}"
            "<style-rule element='table'><format attr='background-color' value='#00000000' /></style-rule>"
            f"<style-rule element='worksheet'><format attr='font-family' value='{FONT}' />"
            f"<format attr='color' value='{INK}' /></style-rule>"
            "<style-rule element='gridline'><format attr='line-visibility' value='off' />"
            "<format attr='stroke-size' value='0' /></style-rule>"
            "<style-rule element='zeroline'><format attr='line-visibility' value='off' />"
            "<format attr='stroke-size' value='0' /></style-rule>"
            "<style-rule element='dropline'><format attr='line-visibility' value='off' /></style-rule>"
            "<style-rule element='table-div'><format attr='line-visibility' scope='rows' value='off' />"
            "<format attr='line-visibility' scope='cols' value='off' /></style-rule>"
            "</style>")

    def _pane(self) -> str:
        enc = ""
        if self.color:
            enc += f"<color column='{self.ref(self.color)}' />"
        enc += "".join(f"<text column='{self.ref(t)}' />" for t in self.text)
        label = (f"<customized-label><formatted-text>{self.label}</formatted-text></customized-label>"
                 if self.label else "")
        mark_fmt = f"<format attr='mark-color' value='{self.mark_color}' />" if self.mark_color and not self.color else ""
        labels_on = "<format attr='mark-labels-show' value='true' /><format attr='mark-labels-cull' value='true' />" \
            if (self.show_labels or self.label) else ""
        return (
            "<panes><pane selection-relaxation-option='selection-relaxation-allow'>"
            "<view><breakdown value='auto' /></view>"
            f"<mark class='{self.mark}' />"
            + (f"<encodings>{enc}</encodings>" if enc else "")
            + label
            + "<style><style-rule element='cell'><format attr='text-align' value='"
            + ("center" if self.label else "auto") + "' /></style-rule>"
            + f"<style-rule element='mark'>{mark_fmt}{labels_on}"
            + ("<format attr='size' value='1.4' />" if self.mark == "Circle" else "")
            + "</style-rule></style></pane></panes>")

    def xml(self) -> str:
        shelf = lambda items: " * ".join(self.ref(i) for i in items)
        rows = f"<rows>{shelf(self.rows)}</rows>" if self.rows else "<rows />"
        cols = f"<cols>{shelf(self.cols)}</cols>" if self.cols else "<cols />"
        return (
            f"<worksheet name={quoteattr(self.name)}>"
            f"<layout-options><title><formatted-text><run fontcolor='{INK}' fontname='{FONT}' fontsize='11'>"
            f"{escape(self.title)}</run></formatted-text></title></layout-options>"
            "<table><view>"
            f"<datasources><datasource caption='{self.src.table}' name='{self.src.name}' /></datasources>"
            f"{self._deps()}{self._filters()}"
            f"<aggregation value='{'false' if self.disaggregate else 'true'}' /></view>"
            f"{self._style()}{self._pane()}{rows}{cols}</table>"
            f"<simple-id uuid='{{{_guid('ws' + self.name)}}}' /></worksheet>")


def kpi(name: str, src: Source, caption: str, value: str, foot: str, *, filters=None, fmt: str | None = None) -> Sheet:
    """A KPI tile: small grey caption, big number, small footnote."""
    ref = f"[{src.name}].[{value}]"
    label = (f"<run fontcolor='{MUTED}' fontname='{FONT}' fontsize='10'>{escape(caption)}</run><run>Æ&#10;</run>"
             f"<run fontcolor='{INK}' fontname='{FONT}' fontsize='22'><![CDATA[<{ref}>]]></run><run>Æ&#10;</run>"
             f"<run fontcolor='{MUTED}' fontname='{FONT}' fontsize='9'>{escape(foot)}</run>")
    return Sheet(name, src, "", mark="Text", text=[value], label=label, filters=filters or {},
                 mark_color=None, formats={value: fmt} if fmt else {})


# ── Dashboards ────────────────────────────────────────────────────────────────

def _zone_style(card: bool) -> str:
    if card:
        return ("<zone-style><format attr='border-color' value='#818b91' /><format attr='border-style' value='solid' />"
                "<format attr='border-width' value='3' />"
                "<_.fcp.DashboardRoundedCorners.true...format attr='corner-radius' value='10' />"
                "<format attr='margin' value='5' /><format attr='padding' value='6' />"
                "<format attr='background-color' value='#ffffff' /></zone-style>")
    return ("<zone-style><format attr='border-color' value='#000000' /><format attr='border-style' value='none' />"
            "<format attr='border-width' value='0' /><format attr='margin' value='4' /></zone-style>")


def _text_zone(zid: int, box: tuple[int, int, int, int], runs: str, *, fill: str | None = None) -> str:
    x, y, w, h = box
    style = ("<zone-style><format attr='border-style' value='none' /><format attr='border-width' value='0' />"
             f"<format attr='margin' value='0' /><format attr='padding' value='10' />"
             f"<format attr='background-color' value='{fill}' /></zone-style>") if fill else _zone_style(False)
    return (f"<zone forceUpdate='true' h='{h}' id='{zid}' type-v2='text' w='{w}' x='{x}' y='{y}'>"
            f"<formatted-text>{runs}</formatted-text>{style}</zone>")


def dashboard(name: str, title: str, subtitle: str, how_to: str, layout: list[tuple[str, tuple]],
              *, width: int = 1200, height: int = 900, banner_h: int = 10000) -> str:
    """``layout``: (sheet name, (x, y, w, h)) in Tableau's 0–100000 units, below the banner."""
    zones, zid = [], 10
    title_runs = (f"<run bold='true' fontcolor='{INK}' fontname='{FONT}' fontsize='26'>{escape(title)}</run>"
                  f"<run>Æ&#10;</run><run bold='true' fontcolor='{INK}' fontname='{FONT}' fontsize='10'>"
                  f"{escape(subtitle)}</run>")
    how_runs = (f"<run bold='true' fontcolor='{INK}' fontname='{FONT}' fontsize='9'>How to use: </run>"
                f"<run fontcolor='{INK}' fontname='{FONT}' fontsize='9'>{escape(how_to)}</run>")
    zones.append(_text_zone(zid, (0, 0, 45000, banner_h), title_runs, fill=BANNER)); zid += 1
    zones.append(_text_zone(zid, (45000, 0, 55000, banner_h), how_runs, fill=BANNER)); zid += 1
    for sheet, (x, y, w, h) in layout:
        zones.append(f"<zone h='{h}' id='{zid}' name={quoteattr(sheet)} w='{w}' x='{x}' y='{y}'>"
                     f"{_zone_style(True)}</zone>")
        zid += 1
    return (
        f"<dashboard enable-sort-zone-taborder='true' name={quoteattr(name)}>"
        f"<style /><size maxheight='{height}' maxwidth='{width}' minheight='{height}' minwidth='{width}' "
        "sizing-mode='fixed' /><zones>"
        f"<zone h='100000' id='4' type-v2='layout-basic' w='100000' x='0' y='0'>{''.join(zones)}"
        f"{_zone_style(False)}</zone></zones>"
        f"<simple-id uuid='{{{_guid('db' + name)}}}' /></dashboard>")


def _window_sheet(name: str) -> str:
    return (f"<window class='worksheet' hidden='true' name={quoteattr(name)}><cards>"
            "<edge name='left'><strip size='160'><card type='pages' /><card type='filters' /><card type='marks' />"
            "</strip></edge><edge name='top'><strip size='2147483647'><card type='columns' /></strip>"
            "<strip size='2147483647'><card type='rows' /></strip><strip size='31'><card type='title' /></strip>"
            f"</edge></cards><simple-id uuid='{{{_guid('win' + name)}}}' /></window>")


def _window_dashboard(name: str, sheets: list[str], *, active: bool) -> str:
    views = "".join(f"<viewpoint name={quoteattr(s)}><zoom type='entire-view' /></viewpoint>" for s in sheets)
    return (f"<window class='dashboard' {'maximized=' + chr(39) + 'true' + chr(39) + ' ' if active else ''}"
            f"name={quoteattr(name)}><viewpoints>{views}</viewpoints><active id='-1' />"
            f"<simple-id uuid='{{{_guid('dw' + name)}}}' /></window>")


MANIFEST = """<document-format-change-manifest>
    <AccessibleZoneTabOrder />
    <AnimationOnByDefault />
    <_.fcp.DashboardRoundedCorners.true...DashboardRoundedCorners />
    <IntuitiveSorting />
    <IntuitiveSorting_SP2 />
    <MarkAnimation />
    <ObjectModelEncapsulateLegacy />
    <ObjectModelTableType />
    <SchemaViewerObjectModel />
    <SheetIdentifierTracking />
    <SortTagCleanup />
    <WindowsPersistSimpleIdentifiers />
    <WorksheetBackgroundTransparency />
    <ZoneBackgroundTransparency />
  </document-format-change-manifest>"""


# ── The workbook ──────────────────────────────────────────────────────────────

def build(csv_dir: Path, out_path: Path) -> Path:
    read = lambda t: pd.read_csv(csv_dir / f"{t}.csv")
    rel = Source("releases", read("releases"))
    sty = Source("release_styles", read("release_styles"))
    picks = Source("picks", read("picks"))
    prof = Source("profile_tracks", read("profile_tracks"))
    palettes = {"outcome": {"kept": INK, "passed": SILVER}, "profile": {"tech": INK, "collection": SILVER},
                "typical": {"yes": INK, "no": SILVER}, "source": {"collection": INK, "wantlist": SILVER}}
    keeper = {"none:in_keeper_stats:nk": "yes"}

    sheets = [
        # Vinyl DNA
        kpi("KPI Collection", rel, "Collection", "ctd:release_id:qk", "records owned",
            filters={"none:source:nk": "collection"}),
        kpi("KPI Wantlist", rel, "Wantlist", "ctd:release_id:qk", "records wanted",
            filters={"none:source:nk": "wantlist"}),
        kpi("KPI Styles", sty, "Styles", "ctd:style:qk", "across both"),
        kpi("KPI Labels", rel, "Labels", "ctd:label:qk", "across both"),
        Sheet("Top Styles", sty, "Top 15 styles (wantlist counts 1.5×)", rows=["none:style:nk"],
              cols=["sum:weight:qk"], filters={"none:top_style:nk": "yes"},
              sort=("none:style:nk", "sum:weight:qk", "rows")),
        Sheet("Top Labels", rel, "Top 15 labels", rows=["none:label:nk"], cols=["sum:weight:qk"],
              filters={"none:top_label:nk": "yes"}, sort=("none:label:nk", "sum:weight:qk", "rows")),
        Sheet("Styles by Decade", sty, "Top styles by decade", mark="Square", rows=["none:style:nk"],
              cols=["none:decade:nk"], color="sum:weight:qk", heat=True, mark_color=None,
              filters={"none:top10_style:nk": "yes"}, sort=("none:style:nk", "sum:weight:qk", "rows")),
        Sheet("Release Years", rel, "Release years", cols=["none:year:ok"], rows=["sum:weight:qk"]),
        # Discoveries
        kpi("KPI Picks", picks, "Picks shown", "cnt:release_id:qk", "since list v15", filters=keeper),
        kpi("KPI Kept", picks, "Kept", "sum:kept:qk", "on my wantlist or in the collection", filters=keeper),
        kpi("KPI Keep Rate", picks, "Keep rate", "avg:kept:qk", "all lists", filters=keeper, fmt="p0%"),
        Sheet("Kept per List", picks, "Picks kept per weekly list (dark = tech profile)",
              cols=["none:version:ok"], rows=["sum:kept:qk"], color="none:profile:nk", filters=keeper,
              show_labels=True, hide_axes=True),
        Sheet("Keep Rate by Route", picks, "Keep rate by discovery route", rows=["none:route:nk"],
              cols=["avg:kept:qk"], filters=keeper, formats={"avg:kept:qk": "p0%"}, show_labels=True,
              sort=("none:route:nk", "avg:kept:qk", "rows")),
        Sheet("Sound vs Demand", picks, "Sound vs demand (dark = kept)", mark="Circle",
              cols=["none:audio_percentile:qk"], rows=["none:want_per_have:qk"], color="none:outcome:nk",
              filters=keeper, disaggregate=True),
        Sheet("Taste Profile Map", prof, "Taste profile: distance from the centre", mark="Circle",
              cols=["none:x:qk"], rows=["none:y:qk"], color="none:typical:nk", text=["none:map_label:nk"],
              disaggregate=True, hide_axes=True, show_labels=True),
        Sheet("Pick List", picks, "The picks", mark="Text",
              rows=["none:version:ok", "none:artist:nk", "none:title:nk"], text=["none:outcome:nk"],
              filters=keeper, mark_color=None),
    ]
    dna = ["KPI Collection", "KPI Wantlist", "KPI Styles", "KPI Labels", "Top Styles", "Top Labels",
           "Styles by Decade", "Release Years"]
    disc = ["KPI Picks", "KPI Kept", "KPI Keep Rate", "Kept per List", "Keep Rate by Route", "Sound vs Demand",
            "Taste Profile Map", "Pick List"]
    dash_dna = dashboard(
        "Vinyl DNA", "Vinyl DNA", "Discogs collection & wantlist",
        "what my collection and wantlist say about my taste. Wantlist records count 1.5×. "
        "Hover over any mark for the numbers.",
        [("KPI Collection", (0, 10000, 25000, 11000)), ("KPI Wantlist", (25000, 10000, 25000, 11000)),
         ("KPI Styles", (50000, 10000, 25000, 11000)), ("KPI Labels", (75000, 10000, 25000, 11000)),
         ("Top Styles", (0, 21000, 50000, 41000)), ("Top Labels", (50000, 21000, 50000, 41000)),
         ("Styles by Decade", (0, 62000, 50000, 38000)), ("Release Years", (50000, 62000, 50000, 38000))])
    dash_disc = dashboard(
        "Discoveries", "Discoveries", "Weekly picks from list v15 on",
        "a pick counts as kept once it's on my Discogs wantlist or in my collection. "
        "Dark marks are tech-profile lists or kept records.",
        [("KPI Picks", (0, 10000, 33333, 11000)), ("KPI Kept", (33333, 10000, 33333, 11000)),
         ("KPI Keep Rate", (66666, 10000, 33334, 11000)),
         ("Kept per List", (0, 21000, 60000, 34000)), ("Keep Rate by Route", (60000, 21000, 40000, 34000)),
         ("Sound vs Demand", (0, 55000, 35000, 45000)), ("Taste Profile Map", (35000, 55000, 30000, 45000)),
         ("Pick List", (65000, 55000, 35000, 45000))], height=1000)

    twb = (
        "<?xml version='1.0' encoding='utf-8' ?>\n"
        f"<workbook original-version='18.1' source-build='{BUILD}' source-platform='mac' version='18.1' "
        "xmlns:user='http://www.tableausoftware.com/xml/user'>"
        f"{MANIFEST}<preferences />"
        "<datasources>" + "".join(s.xml(palettes) for s in (rel, sty, picks, prof)) + "</datasources>"
        "<worksheets>" + "".join(s.xml() for s in sheets) + "</worksheets>"
        f"<dashboards>{dash_dna}{dash_disc}</dashboards>"
        "<windows source-height='30'>"
        + _window_dashboard("Vinyl DNA", dna, active=True) + _window_dashboard("Discoveries", disc, active=False)
        + "".join(_window_sheet(s.name) for s in sheets)
        + "</windows></workbook>\n")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(out_path.with_suffix(".twb").name, twb)
        for s in (rel, sty, picks, prof):
            z.write(csv_dir / f"{s.table}.csv", f"Data/tableau/{s.table}.csv")
    return out_path
