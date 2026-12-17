"""
Dinleme testi dosyalarını eser eser sıralar (versiyonları göstermeden).

listening_test/ içindeki A01..A32 dosyalarını kopyalar, siler hiçbir şeyi:
  listening_ordered/01-1_<eser>_A07.wav, 01-2_<eser>_A15.wav, ... 08-4_<eser>_A22.wav
Aynı eserin 4 versiyonu art arda gelir; versiyonların kendi içindeki sırası rastgeledir,
yani hangisinin orijinal ya da hangi yöntem olduğu yine belli olmaz.

Ayrıca yazar:
  listening_ordered/dinleme_listesi.txt       sıra, eser, A numarası
  listening_ordered/Dinleme_Testi_Formu_sirali.xlsx   aynı sırada boş form

Çalıştırma (proje klasöründe):
  .venv/bin/python order_listening.py
"""
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

SRC = Path("listening_test")
OUT = Path("listening_ordered")


def safe(name, n=40):
    name = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return name[:n] or "eser"


def write_form(rows, path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Değerlendirme"
    f = lambda **k: Font(name="Arial", **k)
    thin = Side(style="thin", color="999999")
    b = Border(left=thin, right=thin, top=thin, bottom=thin)
    inp = PatternFill("solid", fgColor="FFF6CC")
    hdr = PatternFill("solid", fgColor="E7E6E6")
    ws["A1"] = "Kanun kayıtları dinleme testi – değerlendirme formu (eser sırasıyla)"
    ws["A1"].font = f(bold=True, size=14)
    info = [("Dinleyici", "Tahir Aydoğdu"), ("Tarih", ""), ("Formu dolduran", "Emine Atalay"),
            ("Genel kalite", "5 Mükemmel · 4 İyi · 3 Orta · 2 Zayıf · 1 Kötü"),
            ("Makam ve perde", "5 Perdeler doğru, makam net · 3 Bazı perdeler kaymış, makam anlaşılıyor · 1 Makam tanınmıyor"),
            ("Nasıl doldurulur", "Sarı hücrelere yazın. Aynı eserin 4 versiyonu art arda gelir; hangisinin ne olduğu söylenmez.")]
    for i, (k, v) in enumerate(info, 3):
        ws.cell(i, 1, k).font = f(bold=True)
        ws.cell(i, 1).alignment = Alignment(vertical="top")
        c = ws.cell(i, 2, v)
        c.font = f()
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.merge_cells(start_row=i, start_column=2, end_row=i, end_column=7)
    ws.cell(4, 2).fill = inp
    h = 10
    heads = ["Sıra", "Eser", "Dosya", "Genel kalite (1–5)", "Makam ve perde (1–5)",
             "Kesinti duyuldu (Evet/Hayır)", "Tahir Hoca'nın yorumu"]
    for j, t in enumerate(heads, 1):
        c = ws.cell(h, j, t)
        c.font = f(bold=True)
        c.fill = hdr
        c.border = b
        c.alignment = Alignment(wrap_text=True, horizontal="center", vertical="center")
    ws.row_dimensions[h].height = 32
    for i, r in enumerate(rows, h + 1):
        vals = [r["sira"], r["eser"], r["dosya"]]
        for j in range(1, 8):
            c = ws.cell(i, j, vals[j - 1] if j <= 3 else None)
            c.font = f(bold=(j == 1))
            c.border = b
            c.alignment = Alignment(vertical="top", wrap_text=True,
                                    horizontal="center" if j in (1, 3, 4, 5, 6) else "left")
            if j >= 4:
                c.fill = inp
        ws.row_dimensions[i].height = 30
    last = h + len(rows)
    dv = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    dv2 = DataValidation(type="list", formula1='"Evet,Hayır"', allow_blank=True)
    ws.add_data_validation(dv)
    ws.add_data_validation(dv2)
    dv.add(f"D{h + 1}:E{last}")
    dv2.add(f"F{h + 1}:F{last}")
    for col, w in zip("ABCDEFG", (7, 30, 9, 13, 15, 15, 42)):
        ws.column_dimensions[col].width = w
    ws.freeze_panes = f"A{h + 1}"
    ws.print_title_rows = f"{h}:{h}"
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    wb.save(path)


def main():
    key = pd.read_csv(SRC / "KEY_gizli.csv")
    recs = pd.read_csv("data/recordings.csv", dtype=str)[["recording_id", "file"]]
    key["recording_id"] = key["recording_id"].astype(str)
    key = key.merge(recs, on="recording_id", how="left", suffixes=("", "_orig"))
    key["eser"] = key["file_orig"].fillna(key["recording_id"]).map(lambda s: Path(str(s)).stem)

    rng = np.random.default_rng(11)
    OUT.mkdir(exist_ok=True)
    rows = []
    for g, (eser, grp) in enumerate(sorted(key.groupby("eser"), key=lambda x: x[0].lower()), 1):
        files = list(grp["file"])
        rng.shuffle(files)                       # versiyon sırası rastgele: kör test korunur
        for v, a in enumerate(files, 1):
            sira = f"{g:02d}-{v}"
            name = f"{sira}_{safe(eser)}_{Path(a).stem}.wav"
            shutil.copy2(SRC / a, OUT / name)
            rows.append(dict(sira=sira, eser=eser, dosya=Path(a).stem, yeni_ad=name))

    with open(OUT / "dinleme_listesi.txt", "w", encoding="utf-8") as fh:
        fh.write("Sıra\tEser\tDosya\n")
        for r in rows:
            fh.write(f"{r['sira']}\t{r['eser']}\t{r['dosya']}\n")
    write_form(rows, OUT / "Dinleme_Testi_Formu_sirali.xlsx")

    for r in rows:
        print(f"{r['sira']}  {r['eser']:<40} {r['dosya']}")
    print(f"\n{len(rows)} dosya kopyalandı: {OUT}/")
    print(f"Liste: {OUT}/dinleme_listesi.txt   Form: {OUT}/Dinleme_Testi_Formu_sirali.xlsx")


if __name__ == "__main__":
    main()
