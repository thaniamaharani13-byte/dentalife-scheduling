"""Dasbor Analitik Jadwal Klinik Dentalife (ASAH 2026 - Tim A26-CS287).

Sumber data:
- janji_bersih.csv              -> output notebook 02 (EDA)
- model_prediksi_batal.joblib   -> output notebook 03 (model risiko pembatalan)
- model_prediksi_batal_info.json, model_koefisien.json -> info & cadangan model

Semua angka dihitung ulang dari janji_bersih.csv sesuai filter di sidebar,
sehingga dengan filter bawaan hasilnya sama dengan notebook 02.
Data bersifat DUMMY (sintetis), bukan kondisi nyata Klinik Dentalife.
"""

import json
import warnings
from statistics import NormalDist
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

st.set_page_config(page_title="Dasbor Klinik Dentalife", page_icon="🦷", layout="wide")

DATA_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Konstanta (disalin dari notebook 02; jadwal praktik = asumsi tim)
# ---------------------------------------------------------------------------
AWAL = pd.Timestamp("2026-09-01")
CUTOFF = pd.Timestamp("2026-12-02")      # "hari ini" pada data dummy
HARI_URUT = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu"]
JAM = list(range(9, 20))                 # jam 9 = 09.00-09.59, ... jam 19 = 19.00-19.59
JADWAL_PRAKTIK = {                       # id_dokter: (hari praktik 0=Senin, jam buka, jam tutup)
    "D1": ([0, 2, 4], 9, 17),
    "D2": ([1, 3, 5], 13, 20),
    "D3": ([0, 3, 5], 9, 16),
    "D4": ([1, 4], 10, 18),
    "D5": ([0, 2, 5], 10, 17),
}
KOLOM_INPUT = ["pasien_baru", "lead_time_hari", "hari", "jam", "durasi_menit",
               "id_dokter", "keperluan", "asal_pencatatan"]
LEAD_LABEL = ["0-3 hari", "4-7 hari", "8-14 hari", "15-30 hari"]

# Gaya grafik sama dengan notebook tim: satu warna utama, teks abu-abu, grid tipis
BIRU, BIRU_MUDA, ABU, TEKS = "#257de0", "#9dc8f7", "#666666", "#191919"
plt.rcParams.update({
    "figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": TEKS, "xtick.color": ABU,
    "ytick.color": ABU, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 9,
})
SKALA_BIRU = LinearSegmentedColormap.from_list("biru", ["#f4f8fd", "#9dc8f7", "#257de0", "#0e3d7e"])


def angka(x, desimal=0):
    """Format angka gaya Indonesia: 1.234,5"""
    teks = f"{x:,.{desimal}f}"
    return teks.replace(",", "#").replace(".", ",").replace("#", ".")


def wilson(k, n, z=1.96):
    """Selang kepercayaan 95% untuk proporsi (dalam %), sama dengan notebook 02."""
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * (c - h), 100 * (c + h)


# ---------------------------------------------------------------------------
# Memuat data & model
# ---------------------------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_DIR / "janji_bersih.csv",
                     parse_dates=["tanggal", "tanggal_dibuat", "mulai", "selesai"])
    for kolom in ["is_bentrok_sengaja", "bertumpuk", "di_luar_jam_praktik"]:
        df[kolom] = df[kolom].astype(str).str.lower().eq("true")
    for kolom in ["alasan_batal", "catatan_dummy"]:
        df[kolom] = df[kolom].fillna("").astype(str)
    df["label_dokter"] = df["nama_dokter"] + " (" + df["spesialisasi"] + ")"
    df["lead_grup"] = pd.cut(df["lead_time_hari"], bins=[-1, 3, 7, 14, 30], labels=LEAD_LABEL)
    df["sesi"] = np.where(df["jam"] < 10, "Pagi (<10.00)", "10.00 ke atas")
    df["jenis_pasien"] = df["pasien_baru"].map({"ya": "Pasien baru", "tidak": "Pasien lama"})
    df["pencatat"] = "Dicatat " + df["asal_pencatatan"]
    return df


@st.cache_resource
def load_model():
    """Memuat model notebook 03. Jika file .joblib gagal dimuat (biasanya karena versi
    scikit-learn berbeda), skor dihitung dari koefisien yang sama (model_koefisien.json)."""
    info = json.loads((DATA_DIR / "model_prediksi_batal_info.json").read_text(encoding="utf-8"))
    koef = json.loads((DATA_DIR / "model_koefisien.json").read_text(encoding="utf-8"))
    try:
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = joblib.load(DATA_DIR / "model_prediksi_batal.joblib")
            uji = pd.DataFrame([{"pasien_baru": "ya", "lead_time_hari": 14, "hari": "Senin", "jam": 9,
                                 "durasi_menit": 30, "id_dokter": "D1", "keperluan": "Konsultasi",
                                 "asal_pencatatan": "admin"}])
            pipe.predict_proba(uji[KOLOM_INPUT])
        sumber = "file model `model_prediksi_batal.joblib` (notebook 03)"
    except Exception:
        pipe = None
        sumber = ("koefisien model di `model_koefisien.json`, karena file .joblib tidak dapat dimuat "
                  "pada versi scikit-learn server ini (hasil skornya sama persis)")
    return info, koef, pipe, sumber


def hitung_skor(data):
    """Perkiraan peluang batal (0-1) untuk setiap baris janji."""
    if PIPE is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return np.asarray(PIPE.predict_proba(data[KOLOM_INPUT])[:, 1], dtype=float)
    lead = data["lead_time_hari"].astype(float).to_numpy()
    z = (KOEF["intercept"]
         + KOEF["koef_pasien_baru"] * data["pasien_baru"].eq("ya").to_numpy()
         + KOEF["koef_lead_time_std"] * (lead - KOEF["lead_time_mean"]) / KOEF["lead_time_scale"]
         + KOEF["koef_lead_lebih_7_hari"] * (lead > 7))
    return 1 / (1 + np.exp(-z))


def kategori_risiko(skor):
    return np.where(skor >= AMBANG_TINGGI, "Tinggi", np.where(skor >= AMBANG_SEDANG, "Sedang", "Rendah"))


# ---------------------------------------------------------------------------
# Fungsi perhitungan (logika sama dengan notebook 02)
# ---------------------------------------------------------------------------
def menit_tersedia(daftar_tanggal, dokter):
    """Menit praktik tersedia per jam, per hari, dan per dokter pada rentang tanggal terpilih."""
    per_jam = pd.Series(0.0, index=JAM)
    per_hari = pd.Series(0.0, index=HARI_URUT)
    per_dokter = pd.Series(0.0, index=dokter)
    n_per_hari = pd.Series(daftar_tanggal.day_of_week).value_counts()
    for did in dokter:
        hari, buka, tutup = JADWAL_PRAKTIK[did]
        for x in hari:
            n = int(n_per_hari.get(x, 0))
            per_hari[HARI_URUT[x]] += 60 * (tutup - buka) * n
            per_dokter[did] += 60 * (tutup - buka) * n
            for h in range(buka, tutup):
                per_jam[h] += 60 * n
    return per_jam, per_hari, per_dokter


def menit_terpakai_per_jam(data):
    """Menit tindakan yang jatuh di tiap jam (janji 10.30-11.30 dihitung 30 menit di jam 10 dan 11)."""
    hasil = pd.Series(0.0, index=JAM)
    for m, s in zip(data["mulai"], data["selesai"]):
        for h in range(m.hour, s.hour + 1):
            awal_jam = m.normalize() + pd.Timedelta(hours=h)
            menit = (min(s, awal_jam + pd.Timedelta(hours=1)) - max(m, awal_jam)).total_seconds() / 60
            if menit > 0 and h in hasil.index:
                hasil[h] += menit
    return hasil


def persen(a, b):
    """a / b dalam %, aman untuk pembagi nol."""
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    return (100 * a / b.where(b > 0)).round(1)


def cari_pasangan_bentrok(data):
    """Semua pasangan janji aktif yang bertumpuk (dokter & tanggal sama)."""
    kolom = ["id_dokter", "tanggal", "janji_1", "jam_1", "label_1", "janji_2", "jam_2", "label_2"]
    pasangan = []
    for (dok, tgl), g in data.groupby(["id_dokter", "tanggal"]):
        g = g.sort_values("mulai").reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                if g.loc[j, "mulai"] >= g.loc[i, "selesai"]:
                    break
                pasangan.append({
                    "id_dokter": dok, "tanggal": tgl.date(),
                    "janji_1": g.loc[i, "id_janji"], "jam_1": f"{g.loc[i, 'jam_mulai']}-{g.loc[i, 'jam_selesai']}",
                    "label_1": g.loc[i, "catatan_dummy"] or "-",
                    "janji_2": g.loc[j, "id_janji"], "jam_2": f"{g.loc[j, 'jam_mulai']}-{g.loc[j, 'jam_selesai']}",
                    "label_2": g.loc[j, "catatan_dummy"] or "-",
                })
    return pd.DataFrame(pasangan, columns=kolom)


def tabel_pembatalan(data, kolom, urutan=None):
    """Tingkat batal per kelompok + selang kepercayaan 95% (Wilson)."""
    baris = []
    for nilai, g in data.groupby(kolom, observed=True):
        lo, hi = wilson(g["batal"].sum(), len(g))
        baris.append({"kelompok": str(nilai), "n": len(g), "batal": int(g["batal"].sum()),
                      "tingkat_batal_%": round(100 * g["batal"].mean(), 1),
                      "CI95_bawah": round(lo, 1), "CI95_atas": round(hi, 1)})
    hasil = pd.DataFrame(baris, columns=["kelompok", "n", "batal", "tingkat_batal_%", "CI95_bawah", "CI95_atas"])
    if urutan is not None:
        hasil = hasil.set_index("kelompok").reindex([u for u in urutan if u in set(hasil["kelompok"])]).reset_index()
    else:
        hasil = hasil.sort_values("tingkat_batal_%", ascending=False)
    return hasil.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Data, model, dan filter
# ---------------------------------------------------------------------------
df = load_data()
INFO, KOEF, PIPE, SUMBER_MODEL = load_model()
AMBANG_TINGGI = float(INFO["ambang_kategori"]["Tinggi"])
AMBANG_SEDANG = float(INFO["ambang_kategori"]["Sedang"])
LABEL_DOKTER = (df.drop_duplicates("id_dokter").set_index("id_dokter")["label_dokter"]
                .sort_index().to_dict())

st.title("🦷 Dasbor Analitik Jadwal Klinik Dentalife")
st.write(
    "Pola jadwal, beban dokter, pembatalan, jadwal bentrok, dan risiko pembatalan janji mendatang "
    "untuk membantu admin mengatur jadwal praktik."
)
st.info("**Data dummy (sintetis)** buatan tim, bukan data nyata Klinik Dentalife. "
        "Jadwal praktik dan pola pembatalan adalah asumsi tim.", icon="ℹ️")

st.sidebar.header("Filter Data")
pilihan_tanggal = st.sidebar.date_input(
    "Rentang tanggal janji", value=(AWAL.date(), CUTOFF.date()),
    min_value=AWAL.date(), max_value=CUTOFF.date(),
)
dokter_dipilih = st.sidebar.multiselect(
    "Dokter", options=list(LABEL_DOKTER), default=list(LABEL_DOKTER), format_func=LABEL_DOKTER.get,
)
st.sidebar.caption(
    "Tab PB1-PB4 memakai janji 1 Sep - 2 Des 2026 (status sudah final). "
    "Tab Risiko Pembatalan memakai janji setelah 2 Des 2026 dan hanya mengikuti filter dokter."
)

if not isinstance(pilihan_tanggal, (tuple, list)) or len(pilihan_tanggal) != 2:
    st.info("Pilih tanggal awal dan tanggal akhir untuk menampilkan dasbor.")
    st.stop()
tgl_awal, tgl_akhir = pilihan_tanggal
if tgl_awal > tgl_akhir:
    st.warning("Tanggal awal tidak boleh melebihi tanggal akhir.")
    st.stop()
if not dokter_dipilih:
    st.warning("Pilih minimal satu dokter.")
    st.stop()

mask = df["tanggal"].dt.date.between(tgl_awal, tgl_akhir) & df["id_dokter"].isin(dokter_dipilih)
final = df[mask & (df["periode"] == "final")]
dasar = final[~final["is_bentrok_sengaja"]]               # basis PB3 (tanpa baris uji bentrok)
aktif = dasar[dasar["status"] != "dibatalkan"]            # basis PB1 & PB2 (jam praktik terpakai)

if dasar.empty or aktif.empty:
    st.warning("Belum ada data untuk kombinasi filter ini. Coba rentang tanggal atau dokter lain.")
    st.stop()

daftar_tanggal = pd.date_range(tgl_awal, tgl_akhir)
tersedia_jam, tersedia_hari, tersedia_dokter = menit_tersedia(daftar_tanggal, dokter_dipilih)
pasangan = cari_pasangan_bentrok(final[final["status"] != "dibatalkan"])

# ---------------------------------------------------------------------------
# KPI
# ---------------------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Janji tercatat", angka(len(dasar)))
k2.metric("Janji terlaksana", angka(len(aktif)))
k3.metric("Tingkat batal", f"{angka(100 * dasar['batal'].mean(), 1)}%")
k4.metric("Utilisasi jam praktik", f"{angka(100 * aktif['durasi_menit'].sum() / tersedia_dokter.sum(), 1)}%"
          if tersedia_dokter.sum() > 0 else "-")
k5.metric("Pasangan jadwal bentrok", angka(len(pasangan)))
st.caption(f"Periode {tgl_awal:%d %b %Y} - {tgl_akhir:%d %b %Y} | {len(dokter_dipilih)} dokter. "
           "Janji tercatat tidak termasuk baris uji bentrok. Utilisasi = menit tindakan dibagi menit praktik tersedia.")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "PB1 · Jam & Hari Sibuk", "PB2 · Beban Dokter", "PB3 · Pembatalan",
    "PB4 · Jadwal Bentrok", "Risiko Pembatalan (Model)",
])

# ---------------------------------------------------------------------------
# PB1 - Jam & hari sibuk
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("PB1 — Kapan jadwal paling padat, dan kapan masih banyak waktu kosong?")

    pb1_jam = pd.DataFrame({
        "janji_mulai": aktif.groupby("jam").size().reindex(JAM, fill_value=0),
        "menit_tersedia": tersedia_jam,
        "menit_terpakai": menit_terpakai_per_jam(aktif),
    })
    pb1_jam["utilisasi_%"] = persen(pb1_jam["menit_terpakai"], pb1_jam["menit_tersedia"])
    jam_buka = pb1_jam[pb1_jam["menit_tersedia"] > 0]

    fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
    top2 = pb1_jam["janji_mulai"].nlargest(2).index
    ax[0].bar(pb1_jam.index, pb1_jam["janji_mulai"], width=0.7,
              color=[BIRU if h in top2 else BIRU_MUDA for h in pb1_jam.index])
    for h in top2:
        ax[0].annotate(angka(pb1_jam.loc[h, "janji_mulai"]), (h, pb1_jam.loc[h, "janji_mulai"]),
                       ha="center", va="bottom", fontsize=8, color=TEKS, xytext=(0, 2), textcoords="offset points")
    ax[0].set_title("Jumlah janji terlaksana menurut jam mulai")
    ax[0].set_xlabel("Jam mulai"); ax[0].set_ylabel("Jumlah janji")
    ax[0].set_xticks(JAM); ax[0].set_xticklabels([f"{h:02d}" for h in JAM])

    util = pb1_jam["utilisasi_%"].fillna(0)
    jam_max = util.idxmax()
    jam_min = jam_buka["utilisasi_%"].idxmin() if not jam_buka.empty else None
    ax[1].bar(pb1_jam.index, util, width=0.7, color=[BIRU if h == jam_max else BIRU_MUDA for h in pb1_jam.index])
    for h in [x for x in [jam_max, jam_min] if x is not None]:
        ax[1].annotate(f"{angka(util[h], 1)}%", (h, util[h]), ha="center", va="bottom", fontsize=8,
                       color=TEKS, xytext=(0, 2), textcoords="offset points")
    ax[1].set_title("Utilisasi jam praktik menurut jam (%)")
    ax[1].set_xlabel("Jam"); ax[1].set_ylabel("% menit praktik terpakai")
    ax[1].set_ylim(0, max(70, util.max() * 1.15))
    ax[1].set_xticks(JAM); ax[1].set_xticklabels([f"{h:02d}" for h in JAM])
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    # Peta hari x jam (hanya sel yang ada dokter praktik)
    n_per_hari = pd.Series(daftar_tanggal.day_of_week).value_counts()
    buka = pd.DataFrame(False, index=HARI_URUT, columns=JAM)
    for did in dokter_dipilih:
        hari, b, t = JADWAL_PRAKTIK[did]
        for x in hari:
            if n_per_hari.get(x, 0) > 0:
                buka.loc[HARI_URUT[x], list(range(b, t))] = True
    peta = (aktif.pivot_table(index="hari", columns="jam", values="id_janji", aggfunc="count")
            .reindex(index=HARI_URUT, columns=JAM).fillna(0))
    nilai_peta = np.ma.masked_where(~buka.to_numpy(), peta.to_numpy())

    fig, ax = plt.subplots(figsize=(12, 3.4))
    cmap = SKALA_BIRU.copy(); cmap.set_bad("#f2f2f2")
    vmax = max(peta.to_numpy().max(), 1)
    gambar = ax.imshow(nilai_peta, cmap=cmap, aspect="auto", vmin=0, vmax=vmax)
    for i, hari in enumerate(HARI_URUT):
        for j, h in enumerate(JAM):
            if buka.loc[hari, h]:
                v = int(peta.loc[hari, h])
                ax.text(j, i, v, ha="center", va="center", fontsize=8,
                        color="white" if v > 0.55 * vmax else TEKS)
    ax.set_xticks(range(len(JAM))); ax.set_xticklabels([f"{h:02d}" for h in JAM])
    ax.set_yticks(range(len(HARI_URUT))); ax.set_yticklabels(HARI_URUT)
    ax.set_xlabel("Jam mulai"); ax.grid(False)
    ax.set_title("Jumlah janji terlaksana per hari dan jam (abu-abu = tidak ada dokter terpilih yang praktik)")
    cbar = fig.colorbar(gambar, ax=ax, fraction=0.025, pad=0.01)
    cbar.outline.set_visible(False); cbar.ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)

    pb1_hari = pd.DataFrame({
        "janji": aktif.groupby("hari").size().reindex(HARI_URUT, fill_value=0),
        "jumlah_tanggal": [int(n_per_hari.get(i, 0)) for i in range(6)],
        "dokter_praktik": [sum(1 for d in dokter_dipilih if i in JADWAL_PRAKTIK[d][0]) for i in range(6)],
    }, index=HARI_URUT)
    slot = pb1_hari["jumlah_tanggal"] * pb1_hari["dokter_praktik"]
    pb1_hari["janji_per_dokter_per_hari"] = (pb1_hari["janji"] / slot.where(slot > 0)).round(1)
    pb1_hari["utilisasi_%"] = persen(aktif.groupby("hari")["durasi_menit"].sum().reindex(HARI_URUT, fill_value=0),
                                     tersedia_hari)
    hari_ada = pb1_hari.dropna(subset=["utilisasi_%"])

    sel = peta.where(buka).stack().dropna()
    sel_max = sel.idxmax() if not sel.empty else None
    teks = [f"**Jam mulai terpadat:** pukul {top2[0]:02d}.00 "
            f"({angka(pb1_jam.loc[top2[0], 'janji_mulai'])} janji)"
            + (f", lalu pukul {top2[1]:02d}.00 ({angka(pb1_jam.loc[top2[1], 'janji_mulai'])} janji)." if len(top2) > 1 else ".")]
    if sel_max is not None:
        teks.append(f"**Sel terpadat:** {sel_max[0]} pukul {sel_max[1]:02d}.00 ({angka(sel.max())} janji).")
    if jam_min is not None:
        teks.append(f"**Utilisasi per jam:** tertinggi pukul {jam_max:02d}.00 ({angka(util[jam_max], 1)}%), "
                    f"terendah pukul {jam_min:02d}.00 ({angka(util[jam_min], 1)}%). "
                    "Jam dengan utilisasi rendah cocok ditawarkan kepada pasien yang waktunya fleksibel.")
    if not hari_ada.empty:
        teks.append(f"**Hari:** utilisasi tertinggi {hari_ada['utilisasi_%'].idxmax()} "
                    f"({angka(hari_ada['utilisasi_%'].max(), 1)}%), terendah {hari_ada['utilisasi_%'].idxmin()} "
                    f"({angka(hari_ada['utilisasi_%'].min(), 1)}%).")
    st.markdown("\n".join(f"- {t}" for t in teks))

    with st.expander("Tabel per jam dan per hari"):
        c1, c2 = st.columns(2)
        c1.dataframe(pb1_jam.reset_index(names="jam"), hide_index=True)
        c2.dataframe(pb1_hari.reset_index(names="hari"), hide_index=True)
    st.caption("Jumlah janji saja bisa menyesatkan karena jumlah dokter yang praktik berbeda tiap jam dan hari. "
               "Karena itu ditampilkan juga utilisasi berdasarkan jadwal praktik (asumsi tim).")

# ---------------------------------------------------------------------------
# PB2 - Beban dokter
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("PB2 — Apakah beban kerja antar-dokter seimbang?")

    n_tgl_praktik = {d: int(sum(n_per_hari.get(x, 0) for x in JADWAL_PRAKTIK[d][0])) for d in dokter_dipilih}
    pb2 = aktif.groupby("id_dokter").agg(jumlah_janji=("id_janji", "count"),
                                         total_menit=("durasi_menit", "sum")).reindex(dokter_dipilih, fill_value=0)
    pb2.insert(0, "dokter", [LABEL_DOKTER[d] for d in pb2.index])
    pb2["hari_praktik_per_minggu"] = [len(JADWAL_PRAKTIK[d][0]) for d in pb2.index]
    pb2["jam_terpakai"] = (pb2["total_menit"] / 60).round(1)
    pb2["jam_tersedia"] = (tersedia_dokter.reindex(pb2.index) / 60).round(1)
    pb2["utilisasi_%"] = persen(pb2["total_menit"], tersedia_dokter.reindex(pb2.index))
    pb2["janji_per_hari_praktik"] = (pb2["jumlah_janji"] / pd.Series(n_tgl_praktik).replace(0, np.nan)).round(1)
    pb2 = pb2.drop(columns="total_menit")
    pb2_ada = pb2.dropna(subset=["utilisasi_%"]).sort_values("utilisasi_%")

    if pb2_ada.empty:
        st.info("Dokter terpilih tidak memiliki hari praktik pada rentang tanggal ini.")
    else:
        fig, ax = plt.subplots(1, 2, figsize=(12, 0.55 * len(pb2_ada) + 1.4))
        ax[0].barh(pb2_ada["dokter"], pb2_ada["jam_terpakai"], color=BIRU_MUDA, height=0.6)
        ax[0].set_title("Total jam terpakai (belum memperhitungkan jam tersedia)")
        ax[0].set_xlabel("Jam"); ax[0].grid(axis="y", visible=False)
        warna = [BIRU if i == len(pb2_ada) - 1 else BIRU_MUDA for i in range(len(pb2_ada))]
        ax[1].barh(pb2_ada["dokter"], pb2_ada["utilisasi_%"], color=warna, height=0.6)
        for y, v in enumerate(pb2_ada["utilisasi_%"]):
            ax[1].annotate(f"{angka(v, 1)}%", (v, y), va="center", fontsize=8, color=TEKS,
                           xytext=(3, 0), textcoords="offset points")
        ax[1].set_title("Utilisasi jam praktik per dokter (%)")
        ax[1].set_xlabel("% jam praktik terpakai"); ax[1].set_xlim(0, max(60, pb2_ada["utilisasi_%"].max() * 1.2))
        ax[1].grid(axis="y", visible=False); ax[1].tick_params(labelleft=False)
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)

        tertinggi, terendah = pb2_ada.iloc[-1], pb2_ada.iloc[0]
        teks = [f"**Utilisasi tertinggi:** {tertinggi['dokter']} ({angka(tertinggi['utilisasi_%'], 1)}%)."]
        if len(pb2_ada) > 1:
            teks += [f"**Utilisasi terendah:** {terendah['dokter']} ({angka(terendah['utilisasi_%'], 1)}%). "
                     f"Selisihnya {angka(tertinggi['utilisasi_%'] - terendah['utilisasi_%'], 1)} poin persen.",
                     "Untuk keperluan yang bisa ditangani beberapa dokter (misalnya konsultasi), "
                     "tawarkan dulu dokter dengan utilisasi lebih rendah."]
        st.markdown("\n".join(f"- {t}" for t in teks))
        st.dataframe(pb2.reset_index(), hide_index=True)
        st.caption("Gunakan utilisasi, bukan jumlah janji, untuk menilai beban: dokter dengan sedikit hari praktik "
                   "atau tindakan singkat bisa terlihat ringan/berat jika hanya dilihat dari total jam atau jumlah janji.")

# ---------------------------------------------------------------------------
# PB3 - Pembatalan
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("PB3 — Janji dengan ciri apa yang paling sering dibatalkan?")
    rata = 100 * dasar["batal"].mean()
    st.write(f"Basis: {angka(len(dasar))} janji, {angka(dasar['batal'].sum())} dibatalkan "
             f"(tingkat batal **{angka(rata, 1)}%**).")

    FAKTOR = {
        "Pasien baru atau lama": ("jenis_pasien", ["Pasien baru", "Pasien lama"]),
        "Jarak buat janji ke hari-H (lead time)": ("lead_grup", LEAD_LABEL),
        "Hari janji": ("hari", HARI_URUT),
        "Sesi jam": ("sesi", ["Pagi (<10.00)", "10.00 ke atas"]),
        "Keperluan": ("keperluan", None),
        "Dokter": ("label_dokter", None),
        "Asal pencatatan": ("pencatat", ["Dicatat admin", "Dicatat dokter"]),
    }
    pilih_faktor = st.selectbox("Bandingkan tingkat batal berdasarkan", list(FAKTOR))
    kolom_faktor, urutan = FAKTOR[pilih_faktor]
    pb3 = tabel_pembatalan(dasar, kolom_faktor, urutan)
    # Koreksi Bonferroni: makin banyak kelompok dibandingkan, makin ketat batasnya,
    # agar satu kelompok tidak tampak "menonjol" hanya karena kebetulan.
    z_koreksi = NormalDist().inv_cdf(1 - 0.025 / max(len(pb3), 1))
    pb3["CI_terkoreksi_bawah"] = [round(wilson(b, n, z_koreksi)[0], 1) for b, n in zip(pb3["batal"], pb3["n"])]
    pb3["di_atas_rata_rata"] = pb3["CI_terkoreksi_bawah"] > rata

    fig, ax = plt.subplots(figsize=(10, 0.42 * len(pb3) + 1.3))
    y = np.arange(len(pb3))
    ax.barh(y, pb3["tingkat_batal_%"], height=0.6,
            color=[BIRU if v else BIRU_MUDA for v in pb3["di_atas_rata_rata"]])
    ax.errorbar(pb3["tingkat_batal_%"], y,
                xerr=[pb3["tingkat_batal_%"] - pb3["CI95_bawah"], pb3["CI95_atas"] - pb3["tingkat_batal_%"]],
                fmt="none", ecolor=ABU, elinewidth=1, capsize=3)
    for i, r in pb3.iterrows():
        ax.annotate(f"{angka(r['tingkat_batal_%'], 1)}%", (r["CI95_atas"], i), va="center", fontsize=8,
                    color=TEKS, xytext=(4, 0), textcoords="offset points")
    ax.axvline(rata, color=ABU, linestyle="--", linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels([f"{k} (n={n})" for k, n in zip(pb3["kelompok"], pb3["n"])])
    ax.invert_yaxis(); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(35, pb3["CI95_atas"].max() + 6))
    ax.set_xlabel("% janji dibatalkan")
    ax.set_title(f"Tingkat batal per kelompok — {pilih_faktor}")
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption(f"Garis putus-putus = rata-rata {angka(rata, 1)}%. Garis horizontal = selang kepercayaan 95% (Wilson). "
               "Biru tua = tetap di atas rata-rata setelah selang kepercayaan dikoreksi untuk banyaknya kelompok yang "
               "dibandingkan (Bonferroni), artinya kelompok ini lebih sering batal secara meyakinkan. "
               "Selang yang lebar (n kecil) berarti angkanya belum pasti.")

    kuat = pb3[pb3["di_atas_rata_rata"]]
    teks = [f"**Tertinggi:** {pb3.loc[pb3['tingkat_batal_%'].idxmax(), 'kelompok']} "
            f"({angka(pb3['tingkat_batal_%'].max(), 1)}%), **terendah:** "
            f"{pb3.loc[pb3['tingkat_batal_%'].idxmin(), 'kelompok']} ({angka(pb3['tingkat_batal_%'].min(), 1)}%)."]
    if kuat.empty:
        teks.append("Belum ada kelompok yang menonjol secara meyakinkan setelah koreksi, sehingga perbedaan "
                    "pada faktor ini bisa saja terjadi karena kebetulan. Jangan jadikan satu-satunya dasar keputusan.")
    else:
        teks.append("**Lebih sering batal secara meyakinkan:** " +
                    ", ".join(f"{k} ({angka(v, 1)}%)" for k, v in zip(kuat["kelompok"], kuat["tingkat_batal_%"])) +
                    ". Kelompok ini layak diprioritaskan untuk pengingat atau konfirmasi ulang H-1/H-2.")
    if kolom_faktor == "lead_grup" and len(pb3) > 1:
        teks.append(f"Arah polanya naik dari {pb3['kelompok'].iloc[0]} ({angka(pb3['tingkat_batal_%'].iloc[0], 1)}%) "
                    f"ke {pb3['kelompok'].iloc[-1]} ({angka(pb3['tingkat_batal_%'].iloc[-1], 1)}%). Karena itu, "
                    "lead time tetap dipakai bersama status pasien baru di model risiko (tab terakhir).")
    st.markdown("\n".join(f"- {t}" for t in teks))
    with st.expander("Tabel tingkat batal"):
        st.dataframe(pb3.drop(columns="di_atas_rata_rata"), hide_index=True)

    st.markdown("##### Alasan pembatalan")
    alasan = dasar.loc[dasar["batal"] == 1, "alasan_batal"].replace("", "Tidak dicatat").value_counts()
    if alasan.empty:
        st.info("Tidak ada janji yang dibatalkan pada filter ini.")
    else:
        fig, ax = plt.subplots(figsize=(10, 0.4 * len(alasan) + 1.0))
        ax.barh(alasan.index, alasan.values, color=BIRU_MUDA, height=0.6)
        for i, v in enumerate(alasan.values):
            ax.annotate(f"{v} ({angka(100 * v / alasan.sum(), 0)}%)", (v, i), va="center", fontsize=8,
                        color=TEKS, xytext=(3, 0), textcoords="offset points")
        ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlim(0, alasan.max() * 1.25); ax.set_xlabel("Jumlah janji dibatalkan")
        ax.set_title("Alasan pembatalan yang dicatat")
        plt.tight_layout(); st.pyplot(fig); plt.close(fig)
        if "Lupa jadwal" in alasan.index:
            st.markdown(f"- **Lupa jadwal** menyumbang {angka(100 * alasan['Lupa jadwal'] / alasan.sum(), 0)}% "
                        "pembatalan. Ini mendukung perlunya pengingat otomatis sebelum hari-H.")

# ---------------------------------------------------------------------------
# PB4 - Jadwal bentrok
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("PB4 — Apakah semua janji yang bertumpuk bisa ditemukan?")
    st.write("Dua janji dianggap **bertumpuk** jika dokter dan tanggalnya sama, lalu "
             "`mulai_A < selesai_B` dan `mulai_B < selesai_A`. Janji yang dibatalkan tidak dihitung, "
             "karena slotnya sudah kembali tersedia.")

    label = set(final.loc[final["is_bentrok_sengaja"], "id_janji"])
    terlibat = set(pasangan["janji_1"]) | set(pasangan["janji_2"])
    luar_jam = final[final["di_luar_jam_praktik"] & (final["status"] != "dibatalkan")]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pasangan bertumpuk", angka(len(pasangan)))
    c2.metric("Janji yang terlibat", angka(len(terlibat)))
    c3.metric("Baris uji bentrok terdeteksi", f"{len(label & terlibat)} dari {len(label)}")
    c4.metric("Janji di luar jam praktik", angka(len(luar_jam)))

    if pasangan.empty:
        st.success("Tidak ada janji yang bertumpuk pada filter ini.")
    else:
        st.dataframe(pasangan, hide_index=True)
        skenario = pasangan.assign(
            langkah_uji="Simpan janji_1, lalu coba simpan janji_2 untuk dokter & tanggal yang sama",
            hasil_yang_diharapkan="janji_2 DITOLAK dengan pesan peringatan bentrok",
        )
        st.download_button("Unduh skenario uji bentrok (CSV) untuk tim Full-stack",
                           skenario.to_csv(index=False).encode("utf-8"),
                           file_name="skenario_uji_bentrok.csv", mime="text/csv")

    tidak_terdeteksi = sorted(label - terlibat)
    if tidak_terdeteksi:
        st.markdown(f"**{len(tidak_terdeteksi)} baris uji bentrok tidak masuk daftar pasangan.** "
                    "Janji pasangannya ternyata sudah dibatalkan, sehingga keduanya memang tidak bentrok lagi:")
        baris = []
        for jid in tidak_terdeteksi:
            r = final[final["id_janji"] == jid].iloc[0]
            lawan = final[(final["id_dokter"] == r["id_dokter"]) & (final["tanggal"] == r["tanggal"])
                          & (final["id_janji"] != jid) & (final["mulai"] < r["selesai"]) & (final["selesai"] > r["mulai"])]
            for _, l in lawan.iterrows():
                baris.append({"janji_uji": jid, "jam": f"{r['jam_mulai']}-{r['jam_selesai']}",
                              "bertumpuk_dengan": l["id_janji"], "jam_lawan": f"{l['jam_mulai']}-{l['jam_selesai']}",
                              "status_lawan": l["status"]})
        st.dataframe(pd.DataFrame(baris), hide_index=True)

    if not luar_jam.empty:
        st.markdown("**Janji yang melewati jam praktik dokter** (aplikasi sebaiknya juga menolak kasus ini):")
        st.dataframe(luar_jam[["id_janji", "id_dokter", "tanggal", "jam_mulai", "jam_selesai", "catatan_dummy"]]
                     .assign(tanggal=lambda x: x["tanggal"].dt.date), hide_index=True)

    st.markdown("**Rekomendasi untuk fitur peringatan bentrok:** bandingkan janji baru dengan *semua* janji aktif "
                "dokter tersebut pada tanggal yang sama, abaikan janji yang dibatalkan, dan tolak janji yang "
                "melewati jam praktik.")

# ---------------------------------------------------------------------------
# Risiko pembatalan janji mendatang (model notebook 03)
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("Risiko pembatalan janji mendatang")
    st.write("Skor adalah **perkiraan peluang janji dibatalkan**, dihitung dari dua informasi: pasien baru atau "
             "bukan, dan jarak hari antara janji dibuat dan hari-H. Kategori dipakai sebagai **prioritas "
             "konfirmasi ulang**, bukan kepastian bahwa janji akan batal.")

    akan = df[(df["periode"] == "mendatang") & (df["status"] != "dibatalkan") & (~df["is_bentrok_sengaja"])
              & (df["id_dokter"].isin(dokter_dipilih))].copy()
    if akan.empty:
        st.info("Tidak ada janji mendatang untuk dokter terpilih.")
    else:
        akan["skor_risiko"] = hitung_skor(akan)
        akan["kategori_risiko"] = kategori_risiko(akan["skor_risiko"].to_numpy())
        jumlah = akan["kategori_risiko"].value_counts()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Janji mendatang", angka(len(akan)))
        c2.metric("Risiko Tinggi", angka(jumlah.get("Tinggi", 0)))
        c3.metric("Risiko Sedang", angka(jumlah.get("Sedang", 0)))
        c4.metric("Risiko Rendah", angka(jumlah.get("Rendah", 0)))

        f1, f2 = st.columns([2, 1])
        kat_dipilih = f1.multiselect("Tampilkan kategori", ["Tinggi", "Sedang", "Rendah"], default=["Tinggi", "Sedang"])
        urut = f2.radio("Urutkan", ["Skor tertinggi", "Tanggal terdekat"], horizontal=True)
        tampil = akan[akan["kategori_risiko"].isin(kat_dipilih)].copy()
        tampil = (tampil.sort_values("skor_risiko", ascending=False) if urut == "Skor tertinggi"
                  else tampil.sort_values(["tanggal", "jam_mulai"]))
        tampil["peluang_batal_%"] = (100 * tampil["skor_risiko"]).round(1)
        tampil["tanggal"] = tampil["tanggal"].dt.date
        kolom_tampil = ["id_janji", "tanggal", "hari", "jam_mulai", "label_dokter", "nama_pasien", "pasien_baru",
                        "lead_time_hari", "status", "peluang_batal_%", "kategori_risiko"]
        st.dataframe(
            tampil[kolom_tampil], hide_index=True,
            column_config={
                "label_dokter": "dokter",
                "peluang_batal_%": st.column_config.ProgressColumn(
                    "peluang batal", min_value=0, max_value=100, format="%.1f%%"),
            },
        )
        st.download_button("Unduh daftar janji berisiko (CSV)",
                           tampil[kolom_tampil].to_csv(index=False).encode("utf-8"),
                           file_name="prediksi_janji_mendatang.csv", mime="text/csv")
        st.caption(f"Ambang kategori: Tinggi jika skor ≥ {angka(AMBANG_TINGGI, 3)}, "
                   f"Sedang jika ≥ {angka(AMBANG_SEDANG, 3)}, selain itu Rendah.")

    st.markdown("##### Coba hitung risiko satu janji")
    s1, s2, s3 = st.columns([1, 2, 1])
    baru = s1.radio("Pasien baru?", ["ya", "tidak"], horizontal=True)
    lead = s2.slider("Janji dibuat berapa hari sebelum hari-H?", min_value=0, max_value=30, value=7)
    contoh = pd.DataFrame([{"pasien_baru": baru, "lead_time_hari": lead, "hari": "Senin", "jam": 10,
                            "durasi_menit": 30, "id_dokter": "D1", "keperluan": "Konsultasi",
                            "asal_pencatatan": "admin"}])
    skor_contoh = float(hitung_skor(contoh)[0])
    s3.metric("Perkiraan peluang batal", f"{angka(100 * skor_contoh, 1)}%",
              help="Rata-rata tingkat batal pada data latih: 12,6%")
    s3.markdown(f"Kategori: **{kategori_risiko(np.array([skor_contoh]))[0]}**")

    with st.expander("Tentang model"):
        ev = INFO["evaluasi_data_uji"]
        or_baru = np.exp(KOEF["koef_pasien_baru"])
        or_lead = np.exp(KOEF["koef_lead_time_std"] / KOEF["lead_time_scale"] * 7)
        or_jauh = np.exp(KOEF["koef_lead_lebih_7_hari"])
        st.markdown(
            f"- **Model:** {INFO['nama_model']} (notebook 03), dilatih pada {INFO['data_latih']}.\n"
            f"- **Uji pada janji {ev['periode']}:** AUC {angka(ev['AUC'], 3)} (tebakan acak 0,500), "
            f"PR-AUC {angka(ev['PR_AUC'], 3)}, Brier {angka(ev['Brier'], 3)}.\n"
            f"- **Faktor:** pasien baru menaikkan peluang relatif batal sekitar {angka(or_baru, 2)} kali; "
            f"setiap tambahan 7 hari lead time sekitar {angka(or_lead, 2)} kali; janji yang dibuat lebih dari "
            f"7 hari sebelumnya mendapat tambahan {angka(or_jauh, 2)} kali.\n"
            f"- **Sumber skor di dasbor ini:** {SUMBER_MODEL}.\n"
            f"- {INFO['catatan']}"
        )

# ---------------------------------------------------------------------------
with st.expander("Tentang data dan cara membaca dasbor"):
    st.write(
        "Data berasal dari janji_bersih.csv (notebook 02), yaitu data janji dummy 1 September - 19 Desember 2026 "
        "untuk 5 dokter. Tanggal 2 Desember 2026 dianggap sebagai 'hari ini', sehingga janji sampai tanggal tersebut "
        "sudah berstatus final. Baris yang sengaja dibuat bentrok (catatan_dummy = bentrok_sengaja) hanya dipakai "
        "di PB4 dan dikeluarkan dari analisis beban dan pembatalan. Grafik menunjukkan pola dan perbedaan deskriptif, "
        "bukan hubungan sebab-akibat."
    )
