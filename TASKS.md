# แบ่งงาน + วิธีเริ่ม

**ส่ง: พฤ. 10 ธ.ค. 2026 ก่อน 23:59** · เป้าหมายกลุ่ม: เสร็จ **พฤ. 10 18:00**

```
 คนที่ 1            คนที่ 2                 คนที่ 3                คนที่ 4
 RAW DATA     →     CLEAN (+ SCRAPE)   →   ANALYSIS         →    DASHBOARD + VIDEO
 Colab YOLO         scripts/clean.py        scripts/analysis.py    app/dashboard.py
 frame_counts.csv   scripts/scrape.py       docs/insights.md       สไลด์, วิดีโอ
```

**ไม่ต้องรอกัน:** คนที่ 2–4 เริ่มได้เลยด้วยข้อมูลปลอม (`python main.py fake`) ซึ่งหน้าตาเหมือนของจริงทุกคอลัมน์
พอคนที่ 1 อัป `frame_counts.csv` ของจริงขึ้นมา ทุกคน `git pull` แล้วรัน `python main.py` ใหม่ ก็จะได้ผลจริงทันที

---

## เริ่มงานครั้งแรก (ทุกคน ทำครั้งเดียว)
```bash
git clone https://github.com/pbetp/bangkok-billboard-planner.git
cd bangkok-billboard-planner
python -m venv .venv
# Windows: .venv\Scripts\activate     Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python main.py            # สร้างข้อมูลปลอม → clean → scrape → analysis
python main.py dashboard  # เปิด dashboard ในเบราว์เซอร์
```

## ทุกครั้งที่ทำงาน
```bash
git pull                          # 1) ดึงของเพื่อนก่อนเสมอ
# 2) แก้เฉพาะไฟล์ของตัวเอง (ดูตารางข้างบน) → ไม่ชนกัน
python main.py <ขั้นของตัวเอง>      # 3) ลองรัน
git add .
git commit -m "clean: add frozen-feed rule"
git push                          # 4) ส่งขึ้น
```
ถ้า push ไม่ได้เพราะเพื่อน push ก่อน → `git pull` แล้ว `git push` ใหม่

---

## คนที่ 1 – RAW DATA (นับรถจากรูป)
- [ ] **คืนนี้:** เปิด `notebooks/1_raw_yolo_count.ipynb` ใน Colab → Runtime = **T4 GPU** → **Run all** (~1–2 ชม.)
- [ ] เช็กบรรทัด "แยกเวลาได้ … %" ต้องใกล้ 100% ถ้าไม่ใช่ ส่งชื่อไฟล์ตัวอย่างมาให้แก้
- [ ] ดาวน์โหลด `frame_counts.csv` และ `cctv_info.csv` จาก Drive (`MyDrive/cctv_project/`) → ใส่ `data/raw/` → push (**ภายใน จ. 7 เที่ยง**)
- [ ] **อ. 8:** ตรวจความแม่น: สุ่ม 40 รูป (กลางวัน 20 / มืดหรือฝน 20) แบ่งเพื่อนนับมือคนละ 10 → `data/processed/manual_count.csv` (`path, manual_car, manual_motorcycle, manual_bus, manual_truck`) → สรุปว่า YOLO นับขาด/เกินเท่าไหร่
- [ ] ในวิดีโอ: อธิบาย dataset + วิธีนับรถ + ผลตรวจความแม่น

## คนที่ 2 – CLEAN + WEB SCRAPING
- [ ] **จ. 7:** `python main.py clean` → ดูตาราง quality report; ปรับเกณฑ์ (ความมืด, ภาพค้าง, ภาพเบลอ) ด้านบนของ `scripts/clean.py` โดยเปิดดูรูปจริงประกอบ
- [ ] ผลลัพธ์: `hourly.csv` (กล้อง × วัน × ชั่วโมง) และ `hourly_avg.csv` (**เฉลี่ยทุกวัน** กล้อง × วันธรรมดา/วันหยุด × ชั่วโมง)
- [ ] `python main.py scrape` → 4 แหล่ง: ฝน (Open-Meteo), PM2.5 (Open-Meteo), สถานที่รอบกล้อง + BTS/MRT (OpenStreetMap), วันหยุด (Nager.Date)
- [ ] เขียน `docs/sources.md`: แหล่ง / URL / ดึงอะไร / เกี่ยวกับป้ายโฆษณายังไง
- [ ] (โบนัส) แหล่งที่ 5 แบบ Playwright เช่นราคาป้ายโฆษณาจริง
- [ ] ในวิดีโอ: อธิบายกฎ clean แต่ละข้อ + ตัดไปกี่ % + แหล่งข้อมูลที่ scrape

## คนที่ 3 – DATA ANALYSIS
- [ ] **จ. 7:** `python main.py analysis` กับข้อมูลปลอม แล้วเข้าใจทุกขั้นใน `scripts/analysis.py`
- [ ] หาแหล่งอ้างอิง "จำนวนคนต่อคัน" (รถยนต์/มอไซค์/รถเมล์) แทนตัวเลขสมมติใน `OCCUPANCY`
- [ ] ผลที่ต้องได้: อันดับ จุด × ชั่วโมง, เช็กความนิ่งของอันดับ (อ.–พฤ. → ศ./จ.), กลุ่มกล้อง (KMeans), กลุ่มเป้าหมายตามประเภทรถ, ผลของฝน, ป้าย 10 อันที่ดีที่สุด
- [ ] **อ. 8 บ่าย:** รันกับข้อมูลจริง → เขียน insight 4–5 ข้อด้วยคำของตัวเองใน `docs/insights.md`
- [ ] ในวิดีโอ: วิธีวิเคราะห์ + insight

## คนที่ 4 – DASHBOARD + สไลด์ + วิดีโอ
- [ ] **ตอนนี้:** `python main.py dashboard` เปิดได้เลย ใช้ข้อมูลตัวอย่าง (ป้าย 🚧) บนตำแหน่งกล้องจริง 100 จุด
  มี 5 หน้า: แผนที่ตามเวลา (เลือกชั่วโมง / ▶ เล่นทั้งวัน), ช่วงเวลา, รายจุด, แนะนำจุดติดป้าย, ข้อมูล & วิธีการ
  ช่องที่ขึ้น 🧩 "รอข้อมูล" จะเติมเองเมื่อเพื่อน push ไฟล์ — ไม่ต้องแก้โค้ด
- [ ] ปรับหน้าตา/เพิ่มกราฟใน `app/dashboard.py`
- [ ] **พ. 9:** deploy ขึ้น share.streamlit.io (main file = `app/dashboard.py`; repo ต้อง Public หรือให้สิทธิ์ Streamlit)
- [ ] **พ. 9:** สไลด์ (ต้องมีไดอะแกรม pipeline) + สคริปต์วิดีโอ แบ่งให้ทุกคนพูด
- [ ] **พฤ. 10:** ตัดวิดีโอ **ไม่เกิน 14:30 นาที** → YouTube (unlisted)

## ทุกคน
- [ ] นับรถด้วยมือ 10 รูป (อ. 8)
- [ ] อัดส่วนของตัวเอง (พ. 9 คืน)
- [ ] จดใน `docs/AI_USAGE.md` ว่าใช้ AI ตรงไหน ทำไม

## วันส่ง (พฤ. 10) – checklist
- [ ] YouTube ไม่เกิน 15 นาที, unlisted, เปิดได้ใน incognito
- [ ] Google Drive (Anyone with link → Viewer): source code (zip) + สไลด์ PDF
- [ ] ส่งลิงก์ Drive ใน MyCourseVille
- [ ] Discord #project-showroom: ชื่อกลุ่ม + คำอธิบายสั้น + วิดีโอ + dashboard + GitHub
- [ ] เปลี่ยน repo เป็น Public (ถ้าแปะลิงก์ GitHub)
