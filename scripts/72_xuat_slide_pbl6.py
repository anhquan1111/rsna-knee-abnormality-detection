"""Xuat bo slide thuyet trinh PBL6 (27 trang) tu bo 21 slide cua scripts/70.

    uv run --extra bao-cao python scripts/70_xuat_bao_cao.py --slide   # (neu chua co reports/slide/slide.html)
    uv run --extra bao-cao python scripts/72_xuat_slide_pbl6.py        # -> reports/pbl6/slide/ (PNG, PDF, PPTX)
    .venv/bin/python scripts/72_xuat_slide_pbl6.py --html-only        # xem/kiem bo cuc HTML truoc khi xuat

Lay reports/slide/slide.html (da dien so lieu), giu 12 slide noi dung theo GIU, thay bia bang bia
theo khuon truong (logo lay tu file mau Word, ten sinh vien va GVHD tu reports/pbl6/thong_tin.json),
them slide moi: muc luc, nghien cuu lien quan, du lieu, phan tich anh, quy trinh, tien xu ly, cong thuc
attention, giao thuc giai doan 2 (tach tu slide CNN 2.5D), ROC, phan tich ca, web demo, gioi han va huong tiep
(tach doi slide gioi han cu). Anh va so lieu cua slide moi do scripts/71 tao o reports/pbl6/hinh/ (web.png,
slide/*.png, slide/thong_ke.json) va data/web_demo/phan_tich_ca/. Ghi chu moi slide mo dau bang ten nguoi
trinh bay (NGUOI_NOI, ten lay tu thong_tin.json). Slide bi bo van nam
trong trang nhung doi thanh <div hidden> de doan JS ve bieu do khong gap phan tu thieu.
Ket qua o reports/pbl6/ - khong len git (ten, MSSV, anh MRI cua cuoc thi).
"""
from __future__ import annotations

import base64
import html as h
import importlib.util
import json
import re
import sys
import textwrap
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NGUON = REPO / "reports" / "slide" / "slide.html"
RA = REPO / "reports" / "pbl6" / "slide"
THONG_TIN = REPO / "reports" / "pbl6" / "thong_tin.json"
ANH_WEB = REPO / "reports" / "pbl6" / "hinh" / "web.png"
ANH_SLIDE = REPO / "reports" / "pbl6" / "hinh" / "slide"

# So thu tu (1-based) trong bo 21 slide; chu la slide moi. Bia moi luon dung dau.
GIU = ["muc_luc", 2, "lien_quan", "du_lieu", "eda", 3, "quy_trinh", "tien_xu_ly", 4, 5, 6, 13, "attention", "giao_thuc",
       14, 15, 17, 18, "roc", "phan_tich_ca", "web_kien_truc", "web", "gioi_han", "huong_tiep", 21, "cam_on"]
# Nguoi trinh bay theo so slide cuoi (1-based, tinh ca bia): (so thu tu trong thong_tin.json sinh_vien, cac slide,
# cau chuyen loi cho nguoi ke tiep). Moi nguoi noi mot mach, doi nguoi 1 lan dung ranh muc 6/7 (chu nhan chot 26/11):
# sinh vien 2 mo dau, bai toan, du lieu, quy trinh, giai doan 1 va lan do lai (slide 1-12, muc luc 1-6);
# sinh vien 1 giu giai doan 2, web demo, gioi han, ket luan va cam on (slide 13-27, muc luc 7-9).
NGUOI_NOI = ((1, range(1, 13), "giai đoạn 2, web demo và kết luận"), (0, range(13, 28), ""))
# Muc lon tren dong eyebrow: so cu -> so moi (them muc 2 Du lieu, 3 Quy trinh nen danh lai)
MUC = {"1": "1", "2": "4", "3": "5", "4": "6", "7": "7"}   # slide cu muc 5, 6, 8, 9 khong giu
MUC_WEB = "8"
MUC_LUC = [("Bài toán", "12 bất thường, nghiên cứu liên quan"), ("Dữ liệu và phân tích", "4.407 ca, ảnh và báo cáo"),
           ("Quy trình, tiền xử lý", "8 bước, DICOM → khối ảnh"), ("Giai đoạn 1", "DINOv2 đóng băng"),
           ("Nhãn từ báo cáo", "từ điển, LLM"), ("Hành trình và đo lại", "0,811 → 0,764"),
           ("Giai đoạn 2", "CNN 2.5D, attention, model cuối 0,896"), ("Web demo", "kiến trúc, giao diện"),
           ("Giới hạn, kết luận", "điều chưa làm được")]

# Sua chu trong slide cu cho dung voi bao cao PBL6 (tim -> thay, moi cap phai khop dung 1 lan)
SUA = [
    # slide CNN 2.5D cu ghi "96,9% chon dung" khong co nguon (14/12): thay bang so do duoc tu train_series.csv
    ("96,9% chọn đúng · 0 ca lỗi", "90,6% ca đủ nhạy dịch cả 3 mặt phẳng · 0 ca lỗi"),
    # tieu de, cau ket: noi thang so lieu thay vi an du; "don bay lon nhat" khong dung (nhan +0.12, CNN +0.12)
    ("<h2>Mười hai câu hỏi cho mỗi ca chụp, gần như không có đáp án mẫu</h2>",
     "<h2>12 xác suất cho mỗi ca chụp, chỉ 1,3% số ca có nhãn bác sĩ</h2>"),
    ("<h2>Từng bước cải tiến, một lần đo lại, rồi một bước nhảy</h2>",
     "<h2>Đo lại: 0,811 còn 0,764; giai đoạn 2 lên 0,885</h2>"),
    ("<h2>Vượt hẳn backbone đóng băng</h2>", "<h2>CNN 2.5D đạt 0,885, hơn DINOv2 đóng băng 0,120</h2>"),
    ("<h2>Nhãn hiếm, và báo cáo viết bằng chín thứ tiếng</h2>",
     "<h2>Nhãn hiếm, và báo cáo viết bằng 9 thứ tiếng</h2>"),
    ("<h2>Backbone đóng băng, chỉ học phần đầu, gộp năm góc nhìn</h2>",
     "<h2>Backbone đóng băng, chỉ học phần đầu, gộp 5 góc nhìn</h2>"),
    ("<th class=\"so\">khớp bác sĩ @0.5</th>", "<th class=\"so\">khớp bác sĩ @0,5</th>"),
    ("<p>Nhãn rút từ báo cáo là đòn bẩy lớn nhất khi chỉ 1,3% dữ liệu có nhãn.",
     "<p>Nhãn rút từ báo cáo cho phép dùng 98,7% số ca chưa có nhãn bác sĩ."),
    ("<p>Train cả mạng trên chính ảnh MRI vượt hẳn backbone đóng băng.",
     "<p>Huấn luyện cả mạng trên chính ảnh MRI vượt hẳn backbone đóng băng."),
    # ghi chu: bo cau dan dat, cau noi qua
    ("Khó nhất: chỉ 1,32%", "Khó nhất là chỉ 1,32%"),
    ("rồi gộp theo thứ hạng.", "rồi gộp theo hạng."),
    ("Khoảng tin cậy bắt cặp không cắt qua 0.", "Khoảng tin cậy bắt cặp không chứa 0."),
    ("Em tự viết lại hướng đó, không dùng checkpoint của ai.",
     "Nhóm tự viết lại hướng đó, chỉ dùng trọng số ImageNet công khai, không dùng mô hình người khác đã huấn luyện cho bài này."),
    ("nên báo cáo nguyên như vậy.", "nhóm vẫn báo cáo đúng số đo."),
    ("Đây là tổn thương nhỏ, nằm trên vài lát: đặc trưng học từ ảnh thường không nhìn ra, CNN train trên chính MRI thì học được.",
     ("Đây là tổn thương nhỏ, nằm trên vài lát. Giả thuyết của nhóm là đặc trưng học từ ảnh thường không nhìn ra các "
     "tổn thương này, còn CNN huấn luyện trên chính MRI thì học được.")),
    ("Thầy hỏi nhãn LLM có đúng thật không. Em cho", "Để kiểm tra nhãn LLM có đúng không, nhóm cho"),
    ("Nghĩa là chất lượng nhãn đo trên giấy không quyết định hết chất lượng model.",
     "Ít nhất trong thí nghiệm này, chất lượng nhãn đo trực tiếp chưa phản ánh hết chất lượng mô hình."),
    # slide 3 cu (nhan, ngon ngu) nay thuoc muc Du lieu
    ('<span class="eyebrow">1 · Bài toán</span>\n  <h2>Nhãn hiếm', '<span class="eyebrow">2 · Dữ liệu</span>\n  <h2>Nhãn hiếm'),
    # so do lai (scripts/71 thong_ke_du_lieu): trung vi 30 lat/series; doan "khong benh" dung 65,5% so o
    ("mỗi series khoảng 26 lát.", "mỗi series khoảng 30 lát (trung vị)."),
    ('đoán "không bệnh" cho mọi ca đã đạt 67,2%.', 'đoán "không bệnh" cho mọi ca đã đúng 65,5% số ô.'),
    # header 13.221 series da chon deu khong nen; khong co bang chung JPEG
    ("Một series mỗi mặt phẳng; đọc cả JPEG Lossless và JPEG 2000", "Một series nhạy dịch mỗi mặt phẳng; sắp lát theo InstanceNumber"),
    ("Dùng được 98,7% dữ liệu không nhãn nhờ đọc báo cáo", "Tận dụng 98,7% số ca chưa có nhãn nhờ đọc báo cáo"),
    # chu nhan: khong gioi thieu la cuoc thi Kaggle
    ("các lời giải điểm cao của cuộc thi đều train cả backbone trên MRI", "MRNet cũng huấn luyện cả mạng trên MRI"),
    ("<b>Kaggle T4 × 2, mỗi GPU một model</b>", "<b>2 GPU T4 đám mây, mỗi GPU một model</b>"),
    # giai doan 1 co train tren 4/5 so ca gold (kiem dinh cheo), khong phai "chi de cham"
    ("<b>58 ca gold giữ riêng</b><span>Chỉ để chấm; chia fold theo ca chụp</span>",
     "<b>58 ca gold</b><span>Chia 5 fold theo ca chụp để kiểm định chéo</span>"),
    ("58 ca gold giữ riêng để chấm.", "58 ca gold chia 5 fold để kiểm định chéo."),
    # slide hanh trinh thay cho slide "Diem CV do mot model": gop phan giai thich lan do lai vao ghi chu
    ("Các slide tiếp theo giải thích lần đo lại, rồi tới giai đoạn 2.",
     "Lần đo lại tìm ra hai lỗi. Một: lúc chấm CV, mỗi fold chọn epoch có AUC cao nhất ngay trên các ca đang chấm, "
     "tức chọn trên tập đánh giá. Hai: lúc train model cuối, nhãn mềm làm AUC ra NaN nên hàm âm thầm chuyển sang chọn "
     "theo loss và train tới khoảng epoch 80, trong khi head đạt đỉnh quanh epoch 5. Cách sửa: chốt 9 epoch bằng 10% "
     "ca nhãn LLM giữ riêng, không nhìn ca bác sĩ, và gộp 3 seed."),
]
GHI_CHU_KET = ("Ba ý mang về. Một: khi chỉ 1,3% số ca có nhãn bác sĩ, rút nhãn từ báo cáo cho phép dùng gần hết phần "
               "còn lại, nâng điểm từ 0,627 lên 0,747. Hai: huấn luyện cả mạng trên "
               "chính ảnh MRI vượt hẳn backbone đóng băng, từ 0,764 lên 0,885 với 2 CNN và 0,896 với bản cuối 6 CNN. "
               "Ba: con số chỉ đáng tin khi cách đo đúng; đo lại khiến điểm giảm từ 0,811 xuống 0,764, và ở giai đoạn 2 "
               "các lựa chọn huấn luyện và gộp được chốt trước khi chấm. Đây vẫn là đánh giá nội bộ trên 58 ca.")


def logo_tu_mau(mau_docx: str) -> list[str]:
    """Hai logo (Bach Khoa, khoa CNTT) trong file Word mau -> data URI."""
    with zipfile.ZipFile(mau_docx) as z:
        return ["data:image/png;base64," + base64.b64encode(z.read(f"word/media/{t}")).decode()
                for t in ("image1.png", "image2.png")]


def bia(tt: dict, logo: list[str]) -> str:
    sv = "".join(f'<tr><td>{h.escape(s["ten"])}</td><td>{s["mssv"]}</td><td>{s["lop"]}</td></tr>'
                 for s in tt["sinh_vien"])
    ghi_chu = ("Kính chào thầy. Nhóm em trình bày đề tài phát hiện 12 bất thường đầu gối trên ảnh MRI, dùng bộ dữ liệu "
               "do Hội Điện quang Bắc Mỹ RSNA công bố, trong đó chỉ 58 trên 4.407 ca có nhãn bác sĩ. Bài đi từ bài "
               "toán và dữ liệu, quy trình xử lý, cách rút nhãn từ báo cáo, hai giai đoạn mô hình, tới kết quả, web "
               "demo và giới hạn. "
               f"Em là {tt['sinh_vien'][1]['ten']}, trình bày bài toán, dữ liệu, quy trình và giai đoạn 1; bạn "
               f"{tt['sinh_vien'][0]['ten']} trình bày giai đoạn 2, web demo và kết luận.")
    return f'''<section class="slide toi" data-ghi-chu="{h.escape(ghi_chu)}">
  <div class="goc" style="align-items:center">
    <div style="display:flex; gap:22px; align-items:center">
      <span class="logo"><img src="{logo[0]}" alt=""><img src="{logo[1]}" alt=""></span>
      <div style="color:var(--phim-chu)">TRƯỜNG ĐẠI HỌC BÁCH KHOA<br>KHOA CÔNG NGHỆ THÔNG TIN</div>
    </div>
    <div>BÁO CÁO {h.escape(tt["hoc_phan"])}<br><span class="g-du-lieu"></span></div>
  </div>
  <div style="display:grid; gap:46px; align-content:center; position:relative">
    <h1 style="max-width:20ch; font-size:92px">Phát hiện bất thường đầu gối trên ảnh MRI với nhãn yếu từ báo cáo chẩn đoán</h1>
    <div class="nhom">
      <div><span class="nh">Giảng viên hướng dẫn</span><b>{h.escape(tt["gvhd"])}</b></div>
      <table><tr><th>Sinh viên thực hiện</th><th>MSSV</th><th>Lớp</th></tr>{sv}</table>
    </div>
    <div id="bia-so" hidden></div>
  </div>
  <div class="goc"><div>{h.escape(tt["noi_thang"].upper())}</div><div>MACRO AUC 0,896 · 58 CA BÁC SĨ GÁN NHÃN</div></div>
</section>'''


# Vung cat tu anh chup web (3200 x 2160, chup o 1600 x 1080 x2): bo cot ca mau va dau trang, giu banner ca,
# bang 12 benh va khung MRI de chu trong anh to gap ~1,7 lan khi chieu
CAT_WEB = (872, 600, 3020, 2000)


def slide_web(anh: Path) -> str:
    import io

    from PIL import Image
    im = Image.open(anh)
    if im.size != (3200, 2160):
        raise SystemExit(f"Anh web {im.size} khac 3200x2160: sua CAT_WEB cho khop")
    b = io.BytesIO()
    im.crop(CAT_WEB).save(b, "PNG")
    src = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
    ghi_chu = ("Đây là ca mẫu 1. Bác sĩ ghi nhận 9 bệnh, và mô hình xếp cả 9 bệnh đó vào 9 xác suất cao nhất. Bảng bên "
               "trái là 12 xác suất xếp giảm dần, cột cuối là nhãn bác sĩ; khung bên phải là lát cắt MRI mà mô hình chú ý "
               "nhiều nhất cho bệnh đang chọn, lấy từ trọng số attention. Ca mẫu nằm ngoài tập huấn luyện nhưng được chọn "
               "để minh hoạ, tức là những ca mô hình xếp đúng phần lớn bệnh, nên không đại diện cho kết quả chung.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">{MUC_WEB} · Web demo</span>
  <h2>Chọn một ca, xem 12 xác suất và lát mô hình chú ý</h2>
  <div style="display:grid; grid-template-columns: minmax(0, 2.3fr) minmax(0, 1fr); gap:40px; min-height:0">
    <img src="{src}" alt="Giao diện web demo" style="width:100%; height:100%; object-fit:cover; object-position:top left; border:1.5px solid var(--ke); border-radius:10px; min-height:0">
    <div class="the"><span class="tt">Đọc màn hình</span>
      <ul class="ds" style="font-size:26px; gap:18px">
        <li><b>Ca mẫu 1:</b> bác sĩ ghi nhận 9 bệnh, mô hình xếp cả 9 vào 9 xác suất cao nhất.</li>
        <li><b>Bảng trái:</b> 12 xác suất xếp giảm dần; cột cuối là nhãn bác sĩ.</li>
        <li><b>Khung phải:</b> lát mô hình chú ý nhất cho bệnh đang chọn.</li>
        <li><b>Ca chọn để minh hoạ</b>, ngoài tập huấn luyện; không đại diện kết quả chung.</li>
      </ul></div>
  </div>
  <div class="chan"><span>RSNA KNEE · PBL6</span><span class="trang"></span></div>
</section>'''


def slide_web_kien_truc() -> str:
    # thoi gian chay 5 CNN: do lai tren RTX 4060 boi scripts/71 (reports/pbl6/do_web.json), khong go tay
    w = json.loads((REPO / "reports" / "pbl6" / "do_web.json").read_text(encoding="utf-8"))
    giay = f"{w['ms_mo_hinh_trung_vi'] / 1000:.2f}".replace(".", ",")
    the = [("01 · Giao diện", "Trang HTML tĩnh", "Chọn ca mẫu có nhãn bác sĩ hoặc kéo thả zip DICOM; hiện 12 xác suất và lát mô hình chú ý."),
           ("02 · Máy chủ", "FastAPI ở 127.0.0.1:8790", "Chỉ máy này gọi được; nhận ca mẫu hoặc zip tối đa 400 MB, trả JSON."),
           ("03 · Suy luận", "5 CNN nạp sẵn trên GPU", "Gọi lại đúng hàm tiền xử lý lúc huấn luyện, để ảnh vào mô hình giống hệt.")]
    o = "".join(f'<div class="b"><span class="so">{s}</span><b>{h.escape(t)}</b><span>{h.escape(m)}</span></div>' for s, t, m in the)
    # Mot luot du doan (hinh trinh tu web cua bao cao, muc 4.5.2)
    luot = [("Gửi ca", "<code>POST /api/du-doan</code>, ca mẫu hoặc zip"), ("Suy mặt phẳng", "từ header DICOM; chọn series nhạy dịch"),
            ("Chuẩn hoá", "3 × 24 × 256², 72 cửa sổ 2.5D"), ("Chạy 5 CNN", f"trung bình xác suất; khoảng {giay} giây"),
            ("Trả về", "12 xác suất, lát chú ý; xoá thư mục tạm")]
    o2 = "".join(f'<div class="b"><b>{t}</b><span>{m}</span></div>' for t, m in luot)
    ghi_chu = ("Web demo có ba lớp, chạy hoàn toàn trên máy. Giao diện là một trang HTML tĩnh. Máy chủ FastAPI chỉ nghe ở "
               "127.0.0.1, cổng 8790, nên máy khác trong mạng không gọi được. Lớp suy luận nạp sẵn 5 mô hình CNN lên GPU; "
               "với ca tải lên, nó tự suy mặt phẳng từ header DICOM rồi gọi lại đúng hàm tiền xử lý của lúc huấn luyện, "
               "để ảnh vào mô hình giống hệt lúc huấn luyện. Kết quả là trung bình xác suất của 5 mô hình, vì một ca đơn "
               f"lẻ thì không gộp theo hạng được; mất khoảng {giay} giây mỗi ca. Web chạy 5 chứ không phải 6 mô hình vì trọng "
               "số mô hình số 6 bị ghi đè trên máy chủ đám mây; dự đoán của nó đã tải về trước nên vẫn được chấm.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="web_kien_truc">
  <span class="eyebrow">{MUC_WEB} · Web demo</span>
  <h2>Ba lớp, chạy trọn trên máy</h2>
  <div style="display:grid; gap:44px; min-height:0; align-content:start">
    <div class="qt ht wk">{o}</div>
    <div style="display:grid; gap:16px"><span class="nh">Một lượt dự đoán</span><div class="qt wk-luot">{o2}</div></div>
    <div class="luu-y"><b>Không gửi ảnh ra ngoài</b><p>Ca tải lên bị xoá ngay khi xử lý xong, kể cả khi lỗi. Web chạy 5 thay vì 6 CNN: trọng số mô hình số 6 bị ghi đè trên máy chủ đám mây; dự đoán của nó đã tải về trước nên vẫn được chấm.</p></div>
  </div>
  {chan()}
</section>'''


def uri(ten: str) -> str:
    return "data:image/png;base64," + base64.b64encode((ANH_SLIDE / ten).read_bytes()).decode()


def so_vn(x, n: int = 0) -> str:
    """1.736 / 44,3 kieu Viet."""
    t = f"{x:,.{n}f}"
    return t.replace(",", "_").replace(".", ",").replace("_", ".")


def chan() -> str:
    return '<div class="chan"><span>RSNA KNEE · PBL6</span><span class="trang"></span></div>'


def slide_muc_luc() -> str:
    o = "".join(f'<div><span class="so">{i:02d}</span><b>{h.escape(t)}</b><span>{h.escape(m)}</span></div>'
                for i, (t, m) in enumerate(MUC_LUC, 1))
    ghi_chu = ("Bài trình bày gồm chín phần. Hai phần đầu nói bài toán và dữ liệu: dữ liệu trông thế nào và nhóm rút ra "
               "gì từ phân tích. Phần ba là quy trình từ dữ liệu thô tới mô hình. Ba phần tiếp theo là giai đoạn 1, "
               "cách rút nhãn từ báo cáo và lần đo lại. Sau đó là giai đoạn 2 với model cuối, web demo, và cuối cùng là "
               "giới hạn và kết luận.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">Nội dung</span>
  <h2>Nội dung trình bày</h2>
  <div class="ml">{o}</div>
  {chan()}
</section>'''


def slide_du_lieu(D: dict, T: dict) -> str:
    du = D["du_lieu"]
    anh = "".join(f'<figure><img src="{uri(f"mri_{pl}.png")}" alt=""><figcaption><b>{pl} · {vi}</b>'
                  f'<span>{T["n_lat_mau"][pl]} lát gốc</span></figcaption></figure>'
                  for pl, vi in (("Sagittal", "đứng dọc"), ("Coronal", "đứng ngang"), ("Axial", "nằm ngang")))
    ghi_chu = (f"Bộ dữ liệu có {so_vn(du['n_study'])} ca chụp, {so_vn(du['n_series'])} series, khoảng 569 GB DICOM, đã "
               "ẩn danh. Có ba phần: train.csv chứa báo cáo và 12 cột nhãn, nhưng chỉ 58 ca có nhãn bác sĩ; "
               "train_series.csv cho biết mặt phẳng và series nào nhạy dịch; và thư mục ảnh theo ca, series, lát. Bên "
               "phải là ba mặt phẳng của một ca mẫu. Về thu thập: tải qua API thì sau khoảng 1.500 file tài khoản bị chặn "
               "50 giờ, nên nhóm chuyển bước đọc ảnh lên notebook GPU đám mây có gắn sẵn dữ liệu và chỉ tải kết quả về.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">2 · Dữ liệu</span>
  <h2>{so_vn(du['n_study'])} ca chụp, 569 GB ảnh, chỉ {du['n_gold']} ca có nhãn bác sĩ</h2>
  <div class="hai" style="grid-template-columns: 5fr 8fr; min-height:0">
    <div style="display:grid; gap:22px; align-content:start">
      <div class="ong" style="gap:12px">
        <div class="b"><b>train.csv · {so_vn(du['n_study'])} dòng</b><span>Báo cáo chẩn đoán + 12 cột nhãn; chỉ {du['n_gold']} ca có giá trị</span></div>
        <div class="b"><b>train_series.csv · {so_vn(du['n_series'])} dòng</b><span>Mặt phẳng, cờ nhạy dịch, cờ xoá mỡ của từng series</span></div>
        <div class="b"><b>Ảnh DICOM</b><span>&lt;ca&gt;/&lt;series&gt;/&lt;lát&gt;.dcm · đã ẩn danh ([DATE], UID sinh lại)</span></div>
      </div>
      <div class="luu-y"><b>Thu thập: tải về máy bị chặn</b><p>Sau ~1.500 file qua API: HTTP 429, chờ 50 giờ. Nhóm đọc ảnh trên GPU đám mây có gắn sẵn dữ liệu, chỉ tải kết quả về (vài trăm MB).</p></div>
    </div>
    <div class="ba-anh">{anh}</div>
  </div>
  {chan()}
</section>'''


def thanh(dong: list[tuple[str, float, str]], mau: str, toi_da: float) -> str:
    return "".join(f'<div class="dong"><span class="ten">{h.escape(t)}</span><span class="ray"><span class="dac" '
                   f'style="width:{100 * v / toi_da:.1f}%; background:{mau}"></span></span><span class="gt">{g}</span></div>'
                   for t, v, g in dong)


def slide_eda(D: dict, T: dict) -> str:
    hg = T["hang"]
    tong = sum(hg.values())
    hang = [(k.title() if k != "GE" else "GE", v, so_vn(100 * v / tong, 1) + "%") for k, v in hg.items()]
    mp = T["mat_phang"]
    mat = "".join(
        f'<div class="dong"><span class="ten">{pl}</span><span class="ray">'
        f'<span class="dac" style="width:{100 * v["tong"] / 10000:.1f}%; background:var(--chinh-nhat)"></span>'
        f'<span class="dac" style="width:{100 * v["nhay"] / 10000:.1f}%; background:var(--chinh)"></span></span>'
        f'<span class="gt">{so_vn(v["tong"])}</span></div>' for pl, v in mp.items())
    tt = T["tu_truong"]
    tu_tong = sum(tt.values())
    tu = [("1,5 T", tt["1.5"], so_vn(100 * tt["1.5"] / tu_tong, 1) + "%"),
          ("3,0 T", tt["3.0"], so_vn(100 * tt["3.0"] / tu_tong, 1) + "%"),
          ("1,0–1,2 T", tu_tong - tt["1.5"] - tt["3.0"], so_vn(100 * (tu_tong - tt["1.5"] - tt["3.0"]) / tu_tong, 1) + "%")]
    ghi_chu = (f"Dữ liệu ảnh không đồng nhất ở mọi chiều đo. Mỗi ca có từ 3 đến 14 series, trung bình "
               f"{so_vn(D['du_lieu']['series_moi_study'], 2)}. Mỗi series khoảng 30 lát nhưng có series hơn 300 lát. Ảnh đến từ 5 "
               "hãng máy, chủ yếu 1,5 và 3 Tesla, cạnh ảnh từ 192 đến 1.280 điểm ảnh. Vì vậy phải chọn một series mỗi mặt "
               "phẳng, đưa về cùng số lát, cùng kích thước và chuẩn hoá cường độ. Hãng máy còn là rủi ro: đặc trưng giai "
               "đoạn 1 đoán đúng hãng máy 82,8% số ca, nên model có thể học lối tắt theo nơi chụp.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">2 · Dữ liệu</span>
  <h2>Ảnh không đồng nhất: 5 hãng máy, số series và số lát khác nhau</h2>
  <div style="display:grid; gap:30px; min-height:0; align-content:start">
    <div class="dai-so" style="grid-template-columns:repeat(4,minmax(0,1fr))">
      <div><span class="gt">{so_vn(D['du_lieu']['series_moi_study'], 2)}</span><span class="mt">series mỗi ca (3–14)</span></div>
      <div><span class="gt">{so_vn(T['lat_trung_vi'])}</span><span class="mt">lát mỗi series (trung vị)</span></div>
      <div><span class="gt">{T['rows_min']}–{so_vn(T['rows_max'])}</span><span class="mt">điểm ảnh mỗi cạnh</span></div>
      <div><span class="gt">{so_vn(100 * T['nhay_dich'], 1)}%</span><span class="mt">series nhạy dịch</span></div>
    </div>
    <div class="hai" style="grid-template-columns: repeat(3, minmax(0,1fr)); gap:30px">
      <div class="the"><span class="tt">Hãng máy (số ca)</span><div class="thanh hep">{thanh(hang, "var(--phu)", max(hg.values()))}</div></div>
      <div class="the"><span class="tt">Series theo mặt phẳng</span><div class="thanh hep">{mat}</div>
        <div class="chu-giai" style="font-size:19px"><span><i style="background:var(--chinh)"></i>nhạy dịch</span><span><i style="background:var(--chinh-nhat)"></i>khác</span></div></div>
      <div class="the"><span class="tt">Từ trường (series đã chọn)</span><div class="thanh hep">{thanh(tu, "var(--phu)", tu_tong)}</div></div>
    </div>
    <div class="luu-y"><b>Hệ quả cho thiết kế</b><p>Phải chọn một series mỗi mặt phẳng, đưa về cùng số lát và kích thước, chuẩn hoá cường độ theo series. Hãng máy là lối tắt tiềm ẩn: đặc trưng giai đoạn 1 đoán đúng hãng máy ở 82,8% số ca.</p></div>
  </div>
  {chan()}
</section>'''


def slide_quy_trinh() -> str:
    buoc = [("Thu thập dữ liệu", "4.407 ca, 569 GB; đọc header DICOM"), ("Phân tích dữ liệu", "ảnh, báo cáo, nhãn"),
            ("Tiền xử lý ảnh", "series nhạy dịch → 3 × 24 × 256²"), ("Rút nhãn yếu", "từ điển, LLM cho 4.349 báo cáo"),
            ("Giai đoạn 1", "DINOv2 đóng băng + head attention"), ("Đánh giá, đo lại", "AUC, bootstrap; sửa chọn epoch"),
            ("Giai đoạn 2", "CNN 2.5D train toàn mạng, 6 model"), ("Gộp và triển khai", "gộp theo hạng, web demo")]
    o = "".join(f'<div class="b{" dich" if i >= 6 else ""}"><span class="so">{i + 1:02d}</span><b>{t}</b><span>{m}</span></div>'
                for i, (t, m) in enumerate(buoc))
    ghi_chu = ("Quy trình tám bước. Hai bước đầu tìm hiểu dữ liệu trước khi chọn model: những gì đo được ở đó quyết định "
               "cách tiền xử lý, cách rút nhãn và cách đánh giá. Bước sáu là kiểm tra lại chính cách đo của nhóm, và dẫn "
               "tới thay đổi lớn nhất về phương pháp. Hai bước viền xanh là model cuối và web demo.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">3 · Quy trình</span>
  <h2>8 bước, từ dữ liệu thô tới web demo</h2>
  <div class="qt">{o}</div>
  {chan()}
</section>'''


def slide_tien_xu_ly(T: dict) -> str:
    the = [("txl_goc.png", "Lát gốc", f"512 × 512, {T['n_lat_mau']['Sagittal']} lát; hiển thị min–max"),
           ("txl_chuan.png", "Chuẩn hoá", "cắt phân vị 1–99 trên cả series, đổi về 256 × 256"),
           ("txl_24_lat.png", "24 lát cách đều", "mỗi mặt phẳng một khối 24 × 256 × 256"),
           ("txl_rgb.png", "Cửa sổ 2.5D", "3 lát liền kề → 3 kênh R, G, B")]
    o = "".join(f'<figure><img src="{uri(a)}" alt=""><figcaption><b>{t}</b><span>{m}</span></figcaption></figure>'
                for a, t, m in the)
    ghi_chu = ("Đường đi của một series Sagittal. Lát gốc 512 điểm ảnh, hiển thị thô thì tối vì vài điểm rất sáng. Chuẩn "
               "hoá cắt cường độ ở phân vị 1 và 99 tính trên cả series, không theo từng lát, để giữ độ sáng tương đối giữa "
               "các lát; tính trước khi đổi kích thước vì nội suy làm lệch phân vị. Sau đó lấy 24 lát cách đều. Khi vào "
               "CNN, ba lát liền kề ghép thành ba kênh màu: phần có màu là chỗ ba lát khác nhau, tức thông tin chiều sâu. "
               "Series được chọn theo cờ nhạy dịch, không theo tên vì tên có thể đã bị thay khi ẩn danh.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">3 · Quy trình</span>
  <h2>Tiền xử lý: từ DICOM thô tới khối 3 × 24 × 256 × 256</h2>
  <div style="display:grid; gap:26px; min-height:0; align-content:start">
    <div class="bon-anh">{o}</div>
    <p style="font-size:25px; color:var(--muc-2)">Chọn series <b style="color:var(--muc)">nhạy dịch</b> theo cờ trong train_series.csv; <b style="color:var(--muc)">{f"{100 * T['nhay_3_mp']:.1f}".replace(".", ",")}%</b> số ca có series nhạy dịch ở cả ba mặt phẳng. Web demo gọi lại đúng hàm đọc ảnh lúc huấn luyện.</p>
  </div>
  {chan()}
</section>'''


def slide_roc(D: dict) -> str:
    tb = D["cuoi"]["tung_benh"]
    ten = {"Medial OA": "Thoái hoá khoang trong", "Baker's": "Nang Baker", "ACL": "Dây chằng chéo trước",
           "Synovitis": "Viêm màng hoạt dịch", "Lateral OA": "Thoái hoá khoang ngoài"}
    dong = "".join(f'<tr><td>{ten[k]}</td><td class="so">{so_vn(tb[k], 3)}</td></tr>'
                   for k in ("Medial OA", "Baker's", "ACL", "Lateral OA", "Synovitis"))
    ghi_chu = ("Đường cong ROC của model cuối cho từng bệnh trên 58 ca bác sĩ. Mỗi điểm là một ngưỡng: trục ngang là tỷ lệ "
               "ca âm bị báo nhầm, trục dọc là tỷ lệ ca dương được phát hiện; diện tích dưới đường cong là AUC. Thoái hoá "
               "khoang trong và nang Baker phát hiện phần lớn ca dương trước khi báo nhầm ca nào. Viêm màng hoạt dịch nằm "
               "gần đường chéo nhất, đúng là bệnh yếu nhất. Đường cong dạng bậc thang vì mỗi bệnh chỉ có 9 đến 35 ca dương.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}">
  <span class="eyebrow">7 · Giai đoạn 2: model cuối</span>
  <h2>Đường cong ROC từng bệnh của model cuối</h2>
  <div class="hai lech2" style="min-height:0">
    <img src="{uri("roc.png")}" alt="ROC" style="width:100%; height:100%; object-fit:contain; object-position:left top; min-height:0">
    <div class="the"><span class="tt">AUC trên 58 ca bác sĩ</span>
      <table>{dong}</table>
      <p class="gc">Mỗi bệnh chỉ có 9–35 ca dương tính nên đường cong có dạng bậc thang. Macro AUC <b class="so">{so_vn(D['cuoi']['nhom']['gop_6_cnn']['auc'], 3)}</b>.</p>
    </div>
  </div>
  {chan()}
</section>'''


def slide_lien_quan() -> str:
    """Rut muc 1.7 thanh hai huong nghien cuu; chi tiet va trich dan nam trong bao cao."""
    ghi_chu = ("Nhóm tham khảo hai hướng. Thứ nhất, KneeMRI, MRNet và ELNet học từ nhiều lát MRI gối; các bài toán "
               "này có nhãn cho ca hoặc chuỗi, với một đến ba nhãn. Thứ hai, các nghiên cứu X-quang ngực như "
               "ChestX-ray8, CheXpert và CheXbert rút nhãn từ báo cáo, từ xử lý ngôn ngữ và bộ luật tới mô hình "
               "ngôn ngữ. LLM tiếp tục hướng này với báo cáo tự do, nhiều ngôn ngữ. Nhóm kết hợp học từ MRI đa mặt "
               "phẳng với nhãn yếu từ báo cáo để dự đoán 12 bất thường khi chỉ có 58 ca có nhãn bác sĩ. Đây là cách "
               "áp dụng và kiểm chứng trên dữ liệu của nhóm, không khẳng định là hướng chưa từng có ai làm.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="lien_quan">
  <span class="eyebrow">1 · Bài toán</span>
  <h2>Hai hướng nghiên cứu dẫn tới cách làm của nhóm</h2>
  <div class="lq-moi">
    <div class="hai">
      <div class="the lq-nhanh">
        <span class="muc-nho">01 · HỌC TỪ ẢNH MRI GỐI</span>
        <h3>KneeMRI · MRNet · ELNet</h3>
        <p>Gộp thông tin từ nhiều lát ảnh để dự đoán ở mức ca hoặc chuỗi.</p>
        <div class="lq-diem"><b>1–3 nhãn</b><span>Có nhãn cho dữ liệu huấn luyện.</span></div>
        <p class="gc">Nhóm kế thừa hướng dùng CNN và gộp đặc trưng của nhiều lát MRI.</p>
      </div>
      <div class="the lq-nhanh">
        <span class="muc-nho">02 · TẠO NHÃN TỪ BÁO CÁO</span>
        <h3>Từ luật tới mô hình ngôn ngữ</h3>
        <div class="lq-chuoi"><span>ChestX-ray8</span><span>CheXpert</span><span>CheXbert</span><span>LLM</span></div>
        <p>Rút nhãn từ văn bản, có xử lý phủ định và sự không chắc chắn.</p>
        <p class="gc">Nhóm thử từ điển luật trước, rồi dùng LLM cho báo cáo MRI đa ngôn ngữ.</p>
      </div>
    </div>
    <div class="lq-de-tai"><span>ÁP DỤNG TRONG ĐỒ ÁN</span><b>MRI đa mặt phẳng + nhãn yếu từ báo cáo</b>
      <p>12 bất thường · chỉ 58 / 4.407 ca có nhãn bác sĩ · 9 ngôn ngữ báo cáo</p></div>
    <p class="gc">Chi tiết từng nghiên cứu và tài liệu trích dẫn: báo cáo, mục 1.7.</p>
  </div>
  {chan()}
</section>'''


def slide_dinov2() -> str:
    heads = [("1", "Sagittal", "ViT-S/14 · 224 px · 384 chiều"),
             ("2", "Coronal", "ViT-S/14 · 224 px · 384 chiều"),
             ("3", "Axial", "ViT-S/14 · 224 px · 384 chiều"),
             ("4", "Cả 3 mặt phẳng", "ViT-S/14 · 224 px · 384 chiều"),
             ("5", "Cả 3 mặt phẳng", "ViT-B/14 · 336 px · 768 chiều")]
    dong = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in heads)
    ghi_chu = ("Ở giai đoạn 1, backbone là DINOv2, phần trích đặc trưng ảnh. Đóng băng nghĩa là giữ nguyên trọng số "
               "của nó. Head là phần mạng nhỏ được huấn luyện phía sau: gộp đặc trưng các lát bằng attention riêng "
               "từng bệnh và dự đoán 12 điểm. Năm head là năm cấu hình: ba head nhìn riêng Sagittal, Coronal, Axial "
               "với ViT-S/14; head thứ tư nhìn cả ba bằng ViT-S/14; head thứ năm nhìn cả ba bằng ViT-B/14. Mỗi head "
               "được chạy với ba seed, tức ba lần khởi tạo, rồi gộp hạng khi chấm. Số epoch cố định là chín; nhãn LLM "
               "giúp tận dụng các ca chưa có nhãn bác sĩ. 58 ca bác sĩ chia năm fold kiểm định chéo theo ca.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="c4">
  <span class="eyebrow">4 · Giai đoạn 1: DINOv2</span>
  <h2>5 head: mỗi head nhận feature nào?</h2>
  <div class="kt-moi">
    <div class="kt-luot">
      <div><b>Ảnh MRI</b><span>Chuẩn hoá theo series<br>Chọn lát ở 3 mặt phẳng</span></div>
      <div><b>Backbone: DINOv2</b><span>Biến mỗi lát thành vector<br>Giữ nguyên trọng số</span></div>
      <div class="kt-hoc"><b>Head được huấn luyện</b><span>Gộp lát bằng attention<br>Dự đoán riêng 12 bệnh</span></div>
      <div><b>Gộp khi chấm</b><span>Trung bình thứ hạng<br>của các head và seed</span></div>
    </div>
    <div class="hai kt-duoi">
      <div class="the"><h3>Năm cấu hình head</h3><table class="head-bang"><thead><tr><th>Head</th><th>Nhìn mặt phẳng nào?</th><th>Đặc trưng đầu vào</th></tr></thead><tbody>{dong}</tbody></table></div>
      <div class="the head-giai-thich"><h3>Head là gì?</h3>
        <p>Phần mạng nhỏ phía sau backbone: <b>gộp đặc trưng các lát → dự đoán bệnh.</b></p>
        <p><b>Cả 5 head đều dự đoán đủ 12 bệnh.</b> Chúng khác mặt phẳng và bộ đặc trưng đầu vào.</p>
        <div class="head-chot">5 cấu hình × 3 seed · 9 epoch cố định</div>
        <p class="gc">Nhãn LLM đối chiếu bác sĩ: AUC <span id="s4-llm"></span>. 58 ca bác sĩ chia 5 fold kiểm định chéo.</p>
      </div>
    </div>
  </div>
  {chan()}
</section>'''


def slide_cnn() -> str:
    ghi_chu = ("Giai đoạn 2 huấn luyện toàn bộ backbone và head trên MRI. Cửa sổ 2.5D là ba lát lân cận trong chuỗi "
               "đã lấy mẫu, ghép thành ba kênh ảnh. Backbone EfficientNet-B3 hoặc EfficientNetV2-B2 trích đặc trưng, "
               "khởi tạo từ ImageNet. Head phía sau cộng thông tin mặt phẳng, dùng attention gộp cửa sổ riêng từng "
               "bệnh, rồi lớp phân loại cho 12 logit. Sigmoid đổi chúng thành điểm từ không đến một; tổng 12 điểm "
               "không cần bằng một. Mỗi ca sau tiền xử lý có ba mặt phẳng, mỗi mặt phẳng 24 lát 256 pixel. Huấn luyện "
               "lấy tám cửa sổ mỗi mặt phẳng để tiết kiệm bộ nhớ, suy luận dùng đủ 72 cửa sổ. Hai CNN đầu tiên được "
               "gộp theo hạng để chấm; bản cuối mở rộng thành sáu CNN. Cách huấn luyện ở slide tiếp sau phần attention.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="c13">
  <span class="eyebrow">7 · Giai đoạn 2: CNN 2.5D</span>
  <h2>CNN 2.5D: từ cửa sổ ảnh tới 12 dự đoán</h2>
  <div class="cnn-moi">
    <div class="cnn-luot">
      <div class="the"><span class="muc-nho">01 · ĐẦU VÀO</span><h3>Cửa sổ 2.5D</h3>
        <div class="cnn-lat"><i>Lát trước</i><i>Lát giữa</i><i>Lát sau</i></div>
        <p>Ba lát lân cận → ba kênh ảnh cho CNN 2D.</p><span class="gc">Mỗi cửa sổ: 3 × 256 × 256.</span></div>
      <div class="the"><span class="muc-nho">02 · BACKBONE</span><h3>EfficientNet</h3>
        <div class="cnn-model"><b>B3</b><span>hoặc</span><b>V2-B2</b></div>
        <p>Trích đặc trưng từ mỗi cửa sổ.</p><span class="gc">Khởi tạo ImageNet; huấn luyện toàn bộ trên MRI.</span></div>
      <div class="the"><span class="muc-nho">03 · HEAD</span><h3>Attention + phân loại</h3>
        <p>Gộp đặc trưng các cửa sổ, riêng cho từng bệnh.</p><div class="cnn-dau-ra">12 logit → sigmoid → 12 điểm</div>
        <span class="gc">Một ca có thể có nhiều bệnh; tổng điểm không cần bằng 1.</span></div>
    </div>
    <div class="hai cnn-thong-so">
      <div class="the"><b>Khối ảnh của một ca</b><span>3 mặt phẳng × 24 lát × 256 × 256</span><p class="gc">Ưu tiên series nhạy dịch; chuẩn hoá phân vị 1–99 theo cả series.</p></div>
      <div class="the"><b>Số cửa sổ dùng trong mạng</b><span>Train: 3 × 8 = 24 · Suy luận: 3 × 24 = 72</span><p class="gc">Mỗi lát làm tâm một cửa sổ khi suy luận; lặp lát tại biên.</p></div>
    </div>
    <p class="giai-nghia"><b>Backbone</b> trích đặc trưng; <b>head</b> gộp và dự đoán. Giai đoạn 2 huấn luyện cả hai phần.</p>
  </div>
  {chan()}
</section>'''


def slide_attention() -> str:
    ghi_chu = ("Head là phần gộp đặc trưng và dự đoán phía sau backbone. Mỗi cửa sổ qua EfficientNet thành vector "
               "f, cộng nhúng mặt phẳng rồi chuẩn hoá. Mạng nhỏ hai lớp chấm điểm s cho từng bệnh; softmax theo chiều "
               "cửa sổ tạo trọng số a. Mỗi bệnh có một bộ trọng số riêng, dùng để cộng các vector thành g của chính "
               "bệnh đó. Lớp tuyến tính rồi sigmoid tạo điểm p. Softmax ở đây phân phối chú ý giữa các cửa sổ; sigmoid "
               "tạo điểm riêng cho 12 bệnh. Mặt phẳng thiếu được mask nên trọng số bằng 0. Trọng số chú ý chỉ ra cửa "
               "sổ được dùng nhiều, chưa chứng minh vị trí tổn thương. Loss huấn luyện là BCE với logits trên nhãn mềm.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="attention">
  <span class="eyebrow">7 · Giai đoạn 2: CNN 2.5D</span>
  <h2>Attention: weight riêng cho từng bệnh</h2>
  <div class="att-moi">
    <div class="hai">
      <div class="the ct-the">
        <div><span>01 · Backbone mô tả cửa sổ ảnh</span>
          <code class="ct">f<sub>k</sub> = LayerNorm( E(x<sub>k</sub>) + e<sub>p(k)</sub> )</code></div>
        <div><span>02 · Head chấm điểm, softmax theo cửa sổ</span>
          <code class="ct">s<sub>k</sub> = MLP(f<sub>k</sub>)<br>a<sub>k,l</sub> = softmax<sub>k</sub>(s<sub>k,l</sub>)</code></div>
        <div><span>03 · Gộp riêng từng bệnh, rồi sigmoid</span>
          <code class="ct">g<sub>l</sub> = Σ<sub>k</sub> a<sub>k,l</sub> f<sub>k</sub><br>p<sub>l</sub> = σ( w<sub>l</sub> · g<sub>l</sub> + b<sub>l</sub> )</code></div>
      </div>
      <div class="the att-giai-thich">
        <h3>Các ký hiệu cần hiểu</h3>
        <div><b>f<sub>k</sub> · Đặc trưng</b><p>Vector mô tả cửa sổ thứ k; có thêm thông tin mặt phẳng.</p></div>
        <div><b>a<sub>k,l</sub> · Mức chú ý</b><p>Trọng số cửa sổ k cho bệnh l; tổng trên các cửa sổ bằng 1.</p></div>
        <div><b>g<sub>l</sub> → p<sub>l</sub> · Dự đoán</b><p>Vector gộp riêng của bệnh l → điểm trong khoảng 0–1.</p></div>
        <p class="gc">MLP: mạng nhỏ hai lớp, lớp ẩn 256. σ: sigmoid. k: cửa sổ; l: bệnh.</p>
      </div>
    </div>
    <div class="giai-nghia"><b>Softmax:</b> chia chú ý giữa các cửa sổ. <b>Sigmoid:</b> cho điểm riêng từng bệnh.
      Mặt phẳng thiếu có trọng số 0; attention chưa phải khoanh vùng tổn thương.</div>
  </div>
  {chan()}
</section>'''


def slide_giao_thuc(hang: str) -> str:
    ghi_chu = ("Bài học từ lần đo lại được đưa thành giao thức cho giai đoạn 2, chốt trước khi chấm. Huấn luyện bằng nhãn "
               "LLM mềm, 58 ca bác sĩ không vào huấn luyện, và bỏ cả ca có báo cáo trùng với ca bác sĩ. Số epoch cố định, "
               "lấy trọng số EMA ở epoch cuối, không chọn epoch theo điểm ca bác sĩ. Hai mô hình chạy song song trên hai "
               "GPU T4 đám mây. Khoảng tin cậy tính bằng bootstrap 2.000 lần trên 58 ca.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="giao_thuc">
  <span class="eyebrow">7 · Giai đoạn 2: CNN 2.5D</span>
  <h2>Chốt cách huấn luyện trước khi chấm 58 ca bác sĩ</h2>
  <div style="display:grid; gap:44px; min-height:0; align-content:start">
    <div class="ong">{hang}
    </div>
    <div class="luu-y"><b>Rút kinh nghiệm từ lần đo lại</b><p>Ở giai đoạn 1, chọn epoch theo điểm của chính các ca đang chấm làm điểm lạc quan: 0,811 đo lại chỉ còn 0,764. Ở giai đoạn 2, số epoch, trọng số EMA và cách gộp các CNN đều chốt trước; khoảng tin cậy tính bằng bootstrap 2.000 lần.</p>
      <p><b>Loss:</b> BCEWithLogits trên soft label · <b>Optimizer:</b> AdamW · <b>EMA:</b> 0,999</p></div>
  </div>
  {chan()}
</section>'''


# Ca 1 la ca mau 1 tren web; ca 3 khong len web (mo hinh bat 1/3) - cung hai ca voi hinh 5.x cua bao cao
CA_PHAN_TICH = ((1, "Baker's", "Nang Baker"), (3, "Synovitis", "Viêm màng hoạt dịch"))


def slide_phan_tich_ca(D: dict) -> str:
    """Trong so chu y cua 1 benh tren 72 cua so, ve bang HTML (cung so voi muc 5.6 cua bao cao)."""
    import pandas as pd
    goc = REPO / "data" / "web_demo"
    uid = dict(enumerate((goc / "ca_mau" / "danh_sach.txt").read_text().split(), 1))
    tr = pd.read_csv(REPO / "data" / "raw" / "train.csv", dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
    mau = ("var(--chinh)", "var(--phu)", "var(--cu)")
    ca = []
    for k, ma, ten in CA_PHAN_TICH:
        f = goc / "phan_tich_ca" / f"ca_{k}.json"
        if not f.exists():
            raise SystemExit(f"Thieu {f.relative_to(REPO)}: chay scripts/71_xuat_word_pbl6.py truoc (web demo dang chay)")
        d = json.loads(f.read_text(encoding="utf-8"))
        b = next(x for x in d["benh"] if x["ma"] == ma)
        tong = sum(map(sum, b["chu_y"]))
        a = [[v / tong for v in hang] for hang in b["chu_y"]]
        j, t = b["lat_chinh"]["mat_phang"], b["lat_chinh"]["lat"]
        ca.append(dict(ten=ten, p=b["p"], bac_si=int(tr.loc[uid[k], ma]), a=a, j=j, t=t, w=b["lat_chinh"]["trong_so"],
                       anh=d["mat_phang"][j]["lat"][t], mp=d["mat_phang"][j]["mat_phang"]))
    cao = max(max(map(max, c["a"])) for c in ca) * 1.08
    deu = 1 / 72
    hang = []
    for i, c in enumerate(ca):
        cot = "".join(f'<i style="height:{100 * v / cao:.2f}%; background:{mau[jj]}"></i>'
                      for jj in range(3) for v in c["a"][jj])
        gap = round(c["w"] * 72)
        y = (f"Chú ý dồn vào vài lát liền nhau; lát mạnh nhất nặng gấp khoảng {gap} lần mức chia đều." if i == 0 else
             f"Chú ý trải gần đều trên cả ba mặt phẳng. Đây cũng là bệnh có AUC thấp nhất "
             f"({so_vn(D['cuoi']['tung_benh'][CA_PHAN_TICH[1][1]], 3)}).")
        hang.append(f'''<div class="pt-hang">
      <figure><img src="data:image/jpeg;base64,{c["anh"]}" alt=""><figcaption>{c["mp"]}, lát {c["t"] + 1}</figcaption></figure>
      <div class="pt-bd"><b>Ca {"AB"[i]} · {c["ten"]}</b><span>bác sĩ ghi {"có" if c["bac_si"] else "không"}, mô hình {so_vn(c["p"], 2)}</span>
        <div class="pt-cot">{cot}<em style="bottom:{100 * deu / cao:.2f}%">{"<s>chia đều (1/72)</s>" if i == 0 else ""}</em></div>
        <div class="pt-truc"><span>Sagittal</span><span>Coronal</span><span>Axial</span></div></div>
      <p>{y}</p>
    </div>''')
    ghi_chu = ("Macro AUC cho biết mô hình xếp hạng tốt đến đâu nhưng không cho biết mô hình nhìn vào đâu. Mỗi cột là trọng "
               "số chú ý của một bệnh trên 72 cửa sổ, ba màu là ba mặt phẳng; vạch chấm là mức chia đều. Ca A là ca mẫu "
               "trên web: với nang Baker, chú ý dồn vào hai cụm vài lát ở Sagittal và Coronal. Ca B: với viêm màng hoạt "
               "dịch, chú ý trải gần đều, mô hình chỉ cho 0,39 dù bác sĩ ghi có. Tám ca mẫu quá ít để kết luận chung, nên "
               "đây là quan sát, chưa phải kiểm định.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="phan_tich_ca">
  <span class="eyebrow">7 · Giai đoạn 2: model cuối</span>
  <h2>Mô hình nhìn vào đâu: trọng số chú ý trên 72 cửa sổ</h2>
  <div class="pt">{"".join(hang)}</div>
  {chan()}
</section>'''


def slide_gioi_han() -> str:
    cac_y = [
        ("01 · TẬP ĐÁNH GIÁ", "Chỉ 58 ca", "Không có ca hoàn toàn lành; trung bình 4,1 bệnh/ca. Khoảng tin cậy còn rộng."),
        ("02 · TÍNH ĐỘC LẬP", "Đánh giá nội bộ", "58 ca đã được xem khi phát triển; giai đoạn 1 dùng kiểm định chéo. Chưa có tập test độc lập."),
        ("03 · CHẤT LƯỢNG NHÃN", "Nhãn LLM có nhiễu", "Khớp bác sĩ khoảng 81% số ô. Điểm dự đoán chưa được hiệu chỉnh xác suất."),
        ("04 · KIỂM CHỨNG KIẾN TRÚC", "Chưa làm ablation", "Chưa tách đóng góp của 2.5D và attention; chưa đo ảnh hưởng của lối tắt theo hãng máy."),
    ]
    the = "".join(f'<div class="the"><span class="muc-nho">{a}</span><h3>{b}</h3><p>{c}</p></div>' for a, b, c in cac_y)
    ghi_chu = ("Nhóm nêu bốn giới hạn. Tập bác sĩ chỉ có 58 ca, không có ca hoàn toàn lành nên kết quả chưa đại diện "
               "cho toàn bộ dữ liệu. Tập này không vào train giai đoạn 2 nhưng đã dùng kiểm định chéo ở giai đoạn 1 và "
               "được xem khi phát triển, nên đây là đánh giá nội bộ. Nhãn LLM có nhiễu và xác suất chưa hiệu chỉnh. "
               "Nhóm cũng chưa ablation, tức bỏ từng thành phần để đo đóng góp riêng của 2.5D và attention, hoặc đo "
               "ảnh hưởng của hãng máy. Việc chọn CNN thay bản gộp 50/50 sau khi xem điểm cũng được ghi rõ; chênh lệch "
               "là 0,033 trên tập này. Mô hình hiện phục vụ nghiên cứu, chưa được kiểm chứng cho sử dụng lâm sàng.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="gioi_han">
  <span class="eyebrow">9 · Giới hạn và hướng tiếp</span>
  <h2>Giới hạn: kết quả hiện là đánh giá nội bộ</h2>
  <div class="gh-moi"><div class="gh-luoi">{the}</div>
    <p class="gc gh-minh-bach">Lựa chọn CNN thay bản gộp 50/50 sau khi xem điểm được ghi rõ trong báo cáo. Chưa đánh giá lâm sàng độc lập.</p>
  </div>
  {chan()}
</section>'''


def slide_huong_tiep() -> str:
    cac_y = [
        ("01", "Tập kiểm tra độc lập", "Bổ sung ca có nhãn bác sĩ, gồm cả ca hoàn toàn lành và đa dạng hãng máy.", "Ưu tiên cao nhất"),
        ("02", "Hiệu chỉnh và chọn ngưỡng", "Hiệu chỉnh xác suất, chọn ngưỡng riêng từng bệnh trên tập tách biệt; đánh giá độ nhạy và độ đặc hiệu.", "Để diễn giải đầu ra"),
        ("03", "Kiểm chứng rồi cải thiện mô hình", "Ablation 2.5D, attention; thử thêm số lát, độ phân giải và các backbone hoặc seed khác.", "Đo đóng góp từng thay đổi"),
    ]
    hang = "".join(f'<div class="ht-hang"><span class="ht-so">{a}</span><div><h3>{b}</h3><span>{d}</span></div><p>{c}</p></div>'
                   for a, b, c, d in cac_y)
    ghi_chu = ("Ba hướng phát triển theo thứ tự ưu tiên. Trước tiên là tập kiểm tra lớn hơn, độc lập, có ca hoàn toàn "
               "lành và đa dạng hãng máy. Thứ hai là hiệu chỉnh xác suất và chọn ngưỡng riêng từng bệnh trên tập phát "
               "triển tách biệt, rồi đánh giá trên tập test độc lập. Cuối cùng là ablation: bỏ từng thành phần để đo "
               "đóng góp, sau đó thử thêm số lát, độ phân giải, backbone và seed. Đây là hướng đề xuất, chưa phải các "
               "thí nghiệm nhóm đã hoàn thành; không khẳng định tăng độ phân giải sẽ cải thiện mọi bệnh.")
    return f'''<section class="slide" data-ghi-chu="{h.escape(ghi_chu)}" data-k="huong_tiep">
  <span class="eyebrow">9 · Giới hạn và hướng tiếp</span>
  <h2>Ba hướng phát triển theo thứ tự ưu tiên</h2>
  <div class="ht-moi">{hang}</div>
  {chan()}
</section>'''


def slide_cam_on(tt: dict) -> str:
    ten = " · ".join(h.escape(sv["ten"]) for sv in tt["sinh_vien"])
    ghi_chu = "Nhóm em xin cảm ơn quý thầy trong hội đồng đã lắng nghe. Nhóm em xin nhận các câu hỏi và góp ý ạ."
    return f'''<section class="slide toi" data-ghi-chu="{h.escape(ghi_chu)}" data-k="cam_on">
  <div class="goc"><div>RSNA KNEE · PBL6</div><div>PHÁT HIỆN BẤT THƯỜNG ĐẦU GỐI TRÊN MRI</div></div>
  <div class="cam-on"><span class="cam-nhan">CẢM ƠN HỘI ĐỒNG</span>
    <h1>Cảm ơn quý thầy<br>đã lắng nghe</h1>
    <p>Nhóm xin nhận câu hỏi và góp ý.</p>
    <div class="cam-ten">{ten}</div>
  </div>
  <div class="goc"><div>MRI đa mặt phẳng · Nhãn yếu từ báo cáo · CNN 2.5D</div><div class="trang"></div></div>
</section>'''


def roc_svg(D: dict) -> str:
    """Ve lai dung ROC cua scripts/71, bang SVG: chu >= 18px, so kieu Viet.

    Chi doc du lieu cuc bo; khong ghi de roc.png. Kiem thu tu ca va AUC truoc khi ve.
    """
    import numpy as np
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score, roc_curve

    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.config import LABELS
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu

    y, _, uid = gold_theo_fold()
    with np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz") as z:
        if str(z["uid_md5"]) != ma_thu_tu(uid):
            raise SystemExit("ROC: thu tu ca du doan khac thu tu ca bac si")
        P = np.mean([np.column_stack([rankdata(z[f"model_{s}"][:, j]) for j in range(12)])
                     for s in range(1, 7)], axis=0)
    ten = ("Dây chằng chéo trước", "Dây chằng bên trong", "Sụn chêm trong", "Sụn chêm ngoài",
           "Thoái hoá khoang trong", "Thoái hoá khoang ngoài", "Thoái hoá bánh chè – đùi", "Tràn dịch khớp",
           "Viêm màng hoạt dịch", "Nang Baker", "Dập xương", "Gãy xương")
    if y.shape != (58, 12) or P.shape != y.shape or len(LABELS) != len(ten):
        raise SystemExit("ROC: mong doi 58 ca, 12 benh")
    auc = [roc_auc_score(y[:, j], P[:, j]) for j in range(12)]
    if abs(float(np.mean(auc)) - D["cuoi"]["nhom"]["gop_6_cnn"]["auc"]) > 5e-4:
        raise SystemExit("ROC: macro AUC tinh lai lech so lieu bao cao")
    for j, k in enumerate(LABELS):
        if abs(auc[j] - D["cuoi"]["tung_benh"][k]) > 5e-4:
            raise SystemExit(f"ROC: AUC benh {k} lech so lieu bao cao")

    # 1040 x 730 duoc hien thi 1:1 tren slide 17; title 20px, chu trong o 18px.
    svg = ['<svg class="roc" viewBox="0 0 1040 730" role="img" aria-label="ROC">']
    for j, t in enumerate(ten):
        ox, oy = 36 + (j % 4) * 250, 8 + (j // 4) * 224
        x, top, w, ht = ox + 36, oy + 54, 200, 148
        for k, line in enumerate(textwrap.wrap(t, 23, break_long_words=False, break_on_hyphens=False)):
            svg.append(f'<text class="roc-tieu-de" x="{ox + 136}" y="{oy + 20 + k * 23}" text-anchor="middle">{h.escape(line)}</text>')
        svg.append(f'<path d="M{x},{top}V{top + ht}H{x + w}" fill="none" stroke="var(--muc-2)" stroke-width="1.5"/>')
        svg.append(f'<path d="M{x},{top + ht}L{x + w},{top}" stroke="var(--truc)" stroke-width="1.5" stroke-dasharray="3 3"/>')
        fpr, tpr, _ = roc_curve(y[:, j], P[:, j])
        points = " ".join(f"{x + a * w:.3f},{top + (1 - b) * ht:.3f}" for a, b in zip(fpr, tpr))
        svg.append(f'<polygon points="{x},{top + ht} {points} {x + w},{top + ht}" fill="var(--phu)" fill-opacity="0.08"/>')
        svg.append(f'<polyline points="{points}" fill="none" stroke="var(--phu)" stroke-width="2.5"/>')
        for v in (0, 0.5, 1):
            if j % 4 == 0:
                svg.append(f'<text x="{x - 8}" y="{top + (1 - v) * ht + 6}" text-anchor="end">{so_vn(v, 1)}</text>')
            if j // 4 == 2:
                svg.append(f'<text x="{x + v * w}" y="{top + ht + 25}" text-anchor="middle">{so_vn(v, 1)}</text>')
        svg.append(f'<text x="{x + w - 6}" y="{top + ht - 40}" text-anchor="end">{int(y[:, j].sum())} ca dương</text>')
        svg.append(f'<text x="{x + w - 6}" y="{top + ht - 14}" text-anchor="end">AUC {so_vn(auc[j], 3)}</text>')
    svg.append('<text x="540" y="724" text-anchor="middle" class="roc-truc">Tỷ lệ dương tính giả (1 − độ đặc hiệu)</text>')
    svg.append('<text transform="translate(20 350) rotate(-90)" text-anchor="middle" class="roc-truc">Độ nhạy</text></svg>')
    return "".join(svg)


def thay_dung_mot(s: str, tim: str, thay: str) -> str:
    """Khong am tham bo qua khi HTML/JS nguon thay doi."""
    if s.count(tim) != 1:
        raise SystemExit(f"Can khop dung 1 lan, thay {s.count(tim)}: {tim[:180]}")
    return s.replace(tim, thay, 1)


def so_viet_trong_chu(s: str) -> str:
    """Chi doi so thap phan trong van ban; giu 4.407, 2.5D, IP va ten file.

    Khong goi tren CSS, JSON hay bieu thuc JS: chung van can dau cham cu phap.
    """
    def doi(m: re.Match) -> str:
        t = m.group(0)
        if re.fullmatch(r"[1-9]\d{0,2}(?:\.\d{3})+", t):
            return t
        return t.replace(".", ",")
    # dau cham, phay cuoi cau ("0.764, ...", "... 0.885.") van la so; "127.0.0.1" thi khong
    return re.sub(r"(?<![\w.,])\d+\.\d+(?![\w]|[.,]\w)", doi, s)


CSS_THEM = """
.logo { display:flex; gap:10px; background:#fff; padding:8px 10px; border-radius:8px; }
.logo img { height:96px; display:block; }
.nhom { display:grid; grid-template-columns: auto auto; gap:70px; align-items:start; justify-content:start;
  font: 400 34px/1.5 var(--f-chu); color: var(--phim-chu); }
.nhom .nh { display:block; font: 500 19px/1.4 var(--f-so); letter-spacing:0.12em; text-transform:uppercase; color: var(--phim-mo); margin-bottom:8px; }
.nhom b { font-weight:600; color:#f3f7fa; }
.nhom table { border-collapse: collapse; }
.nhom th { font: 500 19px/1.4 var(--f-so); letter-spacing:0.12em; text-transform:uppercase; color: var(--phim-mo); text-align:left; padding:0 40px 8px 0; }
.nhom td { padding:4px 40px 4px 0; color:#f3f7fa; }
.nhom td + td { font-family: var(--f-so); font-size:26px; color: var(--phim-chu); }
.ml { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:34px 56px; align-content:center; }
.ml > div { border-top:1.5px solid var(--ke); padding-top:20px; display:grid; gap:6px; }
.ml .so { font-size:40px; color: var(--chinh); line-height:1; }
.ml b { font-size:32px; }
.ml span:last-child { font-size:23px; color: var(--muc-2); }
.ba-anh { display:grid; grid-template-columns: repeat(3, minmax(0,1fr)); gap:18px; align-content:start; }
.ba-anh figure, .bon-anh figure { margin:0; display:grid; gap:12px; align-content:start; }
.ba-anh img, .bon-anh img { width:100%; aspect-ratio:1; object-fit:cover; display:block; border-radius:8px; background:#000; }
.ba-anh figcaption { font-size:22px; color: var(--muc-2); display:grid; gap:2px; }
.ba-anh figcaption b { color: var(--muc); }
.ba-anh figcaption span, .bon-anh figcaption span { font-size:20px; color: var(--muc-3); }
.bon-anh { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:30px; }
.bon-anh figcaption { display:grid; gap:4px; font-size:24px; }
.bon-anh figure + figure { position:relative; }
.bon-anh figure + figure::before { content:"→"; position:absolute; left:-26px; top:150px; font:28px var(--f-so); color: var(--muc-3); }
.thanh.hep .dong { grid-template-columns: 150px minmax(0,1fr) 92px; font-size:22px; }
.qt { display:grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap:36px 52px; align-content:center; }
.qt .b { background: var(--mat); border:1.5px solid var(--ke); border-radius:10px; padding:24px 26px; display:grid; gap:8px; align-content:start; position:relative; min-height:190px; }
.qt .b.dich { border-color: var(--phu); box-shadow: inset 5px 0 0 var(--phu); }
.qt .b .so { font-size:22px; color: var(--muc-3); }
.qt .b b { font-size:28px; line-height:1.2; }
.qt .b span:last-child { font-size:22px; color: var(--muc-2); line-height:1.4; }
.qt .b:not(:nth-child(4n))::after { content:"→"; position:absolute; right:-40px; top:50%; transform:translateY(-50%); font:28px var(--f-so); color: var(--muc-3); }

/* May chieu 1920 x 1080: rong tieu de, san chu va tuong phan. */
:root { --muc-2:#334155; --muc-3:#4b5866; --ke:#a6b2bf; --truc:#8493a3; --phim-mo:#cbd5e1; }
h2 { width:100%; max-width:100%; font-size:58px; text-wrap:balance; word-break:normal; overflow-wrap:normal; }
.slide.toi:first-of-type h1 { width:1700px; max-width:100% !important; font-size:82px !important; text-wrap:balance; }
.nhom .nh, .nhom th, th, .ong .nh, .ong .b .so { font-size:20px; }
.slide .chu-giai { font-size:22px !important; }
.eyebrow { font-size:21px; }
.chan { font-size:18px; }
code { font-size:max(20px, 0.88em); border-width:1.5px; }
.the, .ong .b, .qt .b { border-width:1.5px; }
.ong .b.may { border-color:#8493a3; }
.ong .m, .qt .b::after, .bon-anh figure::before { font-size:30px; font-weight:600; color:var(--muc-2); }
.slide.toi { --muc-2:#cbd5e1; --muc-3:#cbd5e1; }
.slide.toi .phu { opacity:1; }

/* Be Vietnam Pro co chu so deu, dau phay hep; giu font chinh va font ma lenh. */
.so, td.so, th.so, .so-lon, .dai-so .gt, .doi .gt, .ba-so .gt,
.thanh .gt, .luoi .the .gt { font-family:var(--f-chu) !important; font-variant-numeric:tabular-nums; letter-spacing:0; }
svg .chu, svg .chu-so, svg .chu-dam, svg .chu-phu { font-size:18px; }
svg .chu-so { font-family:var(--f-chu); font-variant-numeric:tabular-nums; }
svg .chu, svg .chu-so { fill:var(--muc-3); }
.roc { width:1040px; max-width:100%; height:auto; display:block; }
.roc text { font:400 18px var(--f-chu); font-variant-numeric:tabular-nums; fill:var(--muc-2); }
.roc .roc-tieu-de, .roc .roc-truc { font-size:20px; fill:var(--muc); }

/* Dau cham nam ngoai khoi chu: moi dong xuong hang thang voi chu dong dau. */
ul.ds { padding-left:0; list-style:none; }
ul.ds > li { position:relative; padding-left:1.05em; }
ul.ds > li::before { content:"•"; position:absolute; left:0; top:0; color:var(--muc-3); }

/* Selector theo ten slide (data-k), khong theo vi tri: them, bot slide khong lam lech. */
.slide[data-k="du_lieu"] > .hai { align-self:start; }
.ba-anh { align-content:stretch; grid-template-rows:minmax(0,1fr); }
.ba-anh figure { grid-template-rows:minmax(0,1fr) auto; }
.ba-anh img { height:100%; min-height:0; aspect-ratio:auto; object-fit:contain; }
.slide[data-k="c3"] .thanh .dong { grid-template-columns:190px minmax(0,1fr) 70px; gap:12px; }
.qt { align-content:start; padding-top:12px; }
.slide[data-k="giao_thuc"] .ong .m { visibility:hidden; }
.slide[data-k="giao_thuc"] .ong .b { padding:28px 30px; gap:12px; min-height:220px; }
.slide[data-k="giao_thuc"] .ong .b b { font-size:30px; }
.slide[data-k="giao_thuc"] .ong .b span { font-size:24px; }
.slide[data-k="c13"] .ong { gap:22px; align-content:start; }
.slide[data-k="c13"] .ong .b { min-height:200px; padding:24px 26px; }
.slide[data-k="c13"] .ong .b b { font-size:28px; }
.slide[data-k="c13"] .ong .b span { font-size:23px; }
.slide[data-k="c17"] > .hai { align-self:start; align-items:start; }
.slide[data-k="roc"] > .hai { grid-template-columns:1040px minmax(0,1fr); align-self:start; align-items:start; }
.slide[data-k="roc"] .the { align-self:start; }
.hai.lq { grid-template-columns: minmax(0,1fr) minmax(0,1.15fr); align-items:start; }
.hai.lq table { font-size:21px; }
.hai.lq td { padding:10px 14px 10px 0; vertical-align:top; line-height:1.35; }
.hai.lq td:first-child { white-space:nowrap; }
.ct-the { gap:30px; align-self:start; padding:34px 40px; }
.ct-the > div { display:grid; gap:8px; }
.ct-the > div > span { font-size:23px; color:var(--muc-2); }
code.ct { font:400 40px/1.4 var(--f-tieu-de); background:none; border:0; padding:0; color:var(--muc); }
code.ct sub { font-size:0.62em; }
.slide[data-k="attention"] > .hai { align-self:start; align-items:start; }
.pt { display:grid; gap:30px; align-content:start; min-height:0; }
.pt-hang { display:grid; grid-template-columns: 300px minmax(0,1fr) 400px; gap:40px; align-items:center; }
.pt figure { margin:0; display:grid; gap:8px; }
.pt img { width:300px; height:300px; object-fit:cover; border-radius:8px; display:block; background:#000; }
.pt figcaption { font-size:20px; color:var(--muc-3); }
.pt-bd { display:grid; gap:4px; }
.pt-bd > b { font-size:27px; }
.pt-bd > span { font-size:22px; color:var(--muc-2); }
.pt-cot { position:relative; height:200px; display:flex; align-items:flex-end; gap:2px; border-bottom:1.5px solid var(--muc-2); margin-top:12px; }
.pt-cot i { flex:1; display:block; min-height:1px; }
.pt-cot em { position:absolute; left:0; right:0; border-top:2px dotted var(--muc-3); font-style:normal; }
.pt-cot em s { position:absolute; right:0; bottom:4px; text-decoration:none; font-size:19px; color:var(--muc-3); }
.pt-truc { display:grid; grid-template-columns:repeat(3,1fr); text-align:center; font-size:20px; color:var(--muc-2); padding-top:6px; }
.pt-hang > p { font-size:25px; color:var(--muc-2); line-height:1.45; }
.slide[data-k="gioi_han"] > .the { max-width:100%; }
.qt.ht { grid-template-columns: repeat(3, minmax(0,1fr)); }
.qt.ht .b { min-height:300px; padding:32px 34px; gap:14px; }
.qt.ht .b b { font-size:32px; }
.qt.ht .b span:last-child { font-size:25px; }
.qt.ht .b:not(:nth-child(4n))::after { content:none; }
.qt.ht.wk .b:not(:last-child)::after { content:"→"; right:-44px; }
.qt.ht.wk .b .so { letter-spacing:0.08em; text-transform:uppercase; }
.qt.ht.wk .b { min-height:0; padding:28px 32px; }
.slide[data-k="web_kien_truc"] > div { gap:36px !important; }
.qt.wk-luot { grid-template-columns: repeat(5, minmax(0,1fr)); padding-top:0; }
.qt.wk-luot .b { min-height:0; padding:20px 22px; }
.qt.wk-luot .b b { font-size:25px; }
.qt.wk-luot .b span:last-child { font-size:21px; }
.qt.wk-luot .b:not(:nth-child(4n))::after { content:none; }
.qt.wk-luot .b:not(:last-child)::after, .qt.ht.wk .b:not(:last-child)::after { content:"→"; position:absolute; right:-44px; top:50%; transform:translateY(-50%); font-family:var(--f-so); }
.qt.wk-luot code { font:inherit; white-space:nowrap; color:var(--muc); background:none; border:0; padding:0; }
"""

CSS_THEM += """
/* Các slide được biên tập cho máy chiếu: khối nội dung cố định, chữ thân >= 25 px. */
.muc-nho { font:500 20px/1.35 var(--f-so); letter-spacing:0.06em; color:var(--muc-3); }
.giai-nghia { font-size:25px; line-height:1.45; color:var(--muc-2); padding:18px 24px; border-left:5px solid var(--chinh); background:#eaf1f8; }
.giai-nghia b { color:var(--muc); }
.lq-moi, .kt-moi, .cnn-moi, .att-moi, .gh-moi { display:grid; align-content:start; gap:26px; min-height:0; }
.lq-moi > .hai { align-items:stretch; }
.lq-nhanh { padding:30px 34px; gap:22px; min-height:355px; }
.lq-nhanh h3 { font-size:35px; line-height:1.25; }
.lq-nhanh p { font-size:28px; line-height:1.45; color:var(--muc-2); }
.lq-nhanh p.gc, .lq-moi > .gc { font-size:23px; color:var(--muc-3); }
.lq-diem { display:flex; align-items:center; gap:28px; padding:18px 0; border-top:1px solid var(--ke); border-bottom:1px solid var(--ke); }
.lq-diem b { color:var(--chinh); font-size:44px; white-space:nowrap; }
.lq-diem span { font-size:25px; color:var(--muc-2); }
.lq-chuoi { display:flex; flex-wrap:wrap; gap:10px; }
.lq-chuoi span { font-size:22px; padding:6px 12px; border:1px solid var(--ke); border-radius:6px; background:var(--nen); }
.lq-de-tai { border-left:6px solid var(--phu); padding:20px 28px; display:grid; gap:8px; background:#e8f5ef; }
.lq-de-tai > span { color:#117653; font:500 19px var(--f-so); letter-spacing:0.08em; }
.lq-de-tai b { font-size:34px; }
.lq-de-tai p { font-size:27px; color:var(--muc-2); }
.kt-luot { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:34px; }
.kt-luot > div { position:relative; display:grid; gap:12px; align-content:start; background:var(--mat); border:1.5px solid var(--ke); border-radius:9px; padding:24px; min-height:168px; }
.kt-luot b { font-size:28px; line-height:1.25; }
.kt-luot span { font-size:24px; line-height:1.4; color:var(--muc-2); }
.kt-luot > div:not(:last-child)::after { content:"→"; position:absolute; right:-29px; top:60px; font-size:28px; color:var(--muc-2); }
.kt-luot .kt-hoc { border-color:var(--chinh); box-shadow:inset 4px 0 var(--chinh); }
.kt-duoi { grid-template-columns:1.15fr 1fr; gap:30px; align-items:stretch; }
.kt-duoi h3 { font-size:31px; }
.head-bang { font-size:23px; }
.head-bang th { font-size:20px; }
.head-bang td { padding:10px 12px 10px 0; }
.head-bang th:first-child, .head-bang td:first-child { width:70px; }
.head-giai-thich { gap:18px; }
.head-giai-thich p { font-size:26px; line-height:1.45; color:var(--muc-2); }
.head-giai-thich p.gc { font-size:22px; }
.head-chot { color:var(--chinh); font-size:25px; border-top:1px solid var(--ke); padding-top:16px; }
.cnn-luot { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:36px; }
.cnn-luot .the { position:relative; gap:22px; padding:28px 30px; min-height:320px; }
.cnn-luot .the:not(:last-child)::after { content:"→"; position:absolute; right:-31px; top:130px; font-size:30px; color:var(--muc-2); }
.cnn-luot h3 { font-size:34px; line-height:1.2; }
.cnn-luot p { font-size:27px; line-height:1.4; color:var(--muc-2); }
.cnn-luot .gc { font-size:23px; }
.cnn-lat { display:flex; gap:10px; }
.cnn-lat i { padding:18px 12px; flex:1; text-align:center; background:#d9e7f6; border:1px solid #a6c5e8; border-radius:5px; font-style:normal; font-size:22px; color:#155397; }
.cnn-lat i:nth-child(2) { background:#2a78d6; color:white; }
.cnn-model { display:flex; gap:22px; align-items:center; color:var(--chinh); }
.cnn-model b { font-size:45px; }
.cnn-model span { font-size:24px; color:var(--muc-3); }
.cnn-dau-ra { font-size:25px; color:var(--chinh); border-top:1px solid var(--ke); padding-top:14px; }
.cnn-thong-so { gap:30px; }
.cnn-thong-so .the { gap:8px; padding:22px 28px; }
.cnn-thong-so b { font-size:26px; }
.cnn-thong-so span { font-size:29px; color:var(--chinh); }
.cnn-thong-so .gc { font-size:22px; }
.att-moi .hai { align-items:stretch; gap:32px; }
.att-moi .ct-the { gap:26px; padding:28px 32px; }
.att-moi .ct-the > div { gap:12px; }
.att-moi code.ct { font-size:35px; line-height:1.35; }
.att-giai-thich { gap:24px; padding:30px 34px; }
.att-giai-thich h3 { font-size:32px; }
.att-giai-thich > div { display:grid; gap:8px; }
.att-giai-thich b { font-size:29px; color:var(--chinh); }
.att-giai-thich p { font-size:26px; line-height:1.4; color:var(--muc-2); }
.att-giai-thich p.gc { font-size:23px; padding-top:16px; border-top:1px solid var(--ke); }
.gh-luoi { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:26px; }
.gh-luoi .the { min-height:240px; padding:28px 32px; gap:14px; }
.gh-luoi h3 { font-size:39px; line-height:1.2; }
.gh-luoi p { font-size:28px; line-height:1.45; color:var(--muc-2); }
.gh-minh-bach { border-left:5px solid var(--cu); padding:12px 22px; font-size:24px; color:var(--muc-2); }
.ht-moi { display:grid; gap:24px; align-content:start; }
.ht-hang { display:grid; grid-template-columns:76px 490px minmax(0,1fr); gap:28px; align-items:center; padding:30px 34px; min-height:180px; border:1.5px solid var(--ke); border-radius:10px; background:var(--mat); }
.ht-hang:first-child { border-color:var(--phu); box-shadow:inset 5px 0 var(--phu); }
.ht-so { font-size:48px; color:var(--chinh); font-variant-numeric:tabular-nums; }
.ht-hang h3 { font-size:33px; line-height:1.25; }
.ht-hang > div > span { display:block; margin-top:10px; font-size:22px; color:var(--muc-3); }
.ht-hang p { font-size:28px; line-height:1.45; color:var(--muc-2); }
.cam-on { display:grid; gap:30px; align-content:center; position:relative; padding-left:70px; }
.cam-on .cam-nhan { font:500 22px var(--f-so); letter-spacing:0.15em; color:#7fb6f5; }
.slide.toi .cam-on h1 { max-width:none; font-size:120px; line-height:1.08; }
.cam-on > p { font-size:36px; color:var(--phim-chu); }
.cam-ten { width:max-content; max-width:100%; margin-top:30px; padding-top:22px; border-top:1px solid #46576a; font-size:27px; color:var(--phim-mo); }
"""

# Slide noi dung dồn len tren, trong 150-520 px o nua duoi (do 28/11): phong noi dung (zoom) toi muc lon nhat
# con vua khung, chua >= 70 px toi chan trang va khong tran le phai; toi da 1,4 lan. Chay sau khi JS ve xong
# bieu do (data-xong). Slide anh chup/ROC/phan tich ca da day, slide toi (bia, ket luan) giu nguyen.
VUA_KHUNG = """<script>
(() => {
  const BO = ["web", "roc", "phan_tich_ca", "lien_quan", "c4", "c13", "attention", "gioi_han", "huong_tiep"], TRAN = 1812, DEM = 70;
  const TRAN_ZOOM = { huong_tiep: 1.6, giao_thuc: 1.6, gioi_han: 1.5 };   // slide it chu: cho phong hon
  const do_la = (sec, chan) => {
    const r0 = sec.getBoundingClientRect(); let day = 0, phai = 0;
    sec.querySelectorAll("*").forEach(e => {
      const t = e.tagName.toLowerCase();
      if (e === chan || chan.contains(e) || (t !== "svg" && e.closest("svg"))) return;
      if (e.children.length && t !== "svg" && t !== "img") return;
      const r = e.getBoundingClientRect();
      if (r.width && r.height) { day = Math.max(day, r.bottom - r0.top); phai = Math.max(phai, r.right - r0.left); }
    });
    sec.querySelectorAll(".the, .b, .luu-y").forEach(e => {   // vien khung cung phai nam trong khung slide
      const r = e.getBoundingClientRect();
      if (r.height) { day = Math.max(day, r.bottom - r0.top); phai = Math.max(phai, r.right - r0.left); }
    });
    return [day, phai];
  };
  const vua = () => document.querySelectorAll("section.slide[data-k]").forEach(sec => {
    const chan = sec.querySelector(".chan"), h2 = sec.querySelector("h2");
    if (BO.includes(sec.dataset.k) || sec.classList.contains("toi") || !chan || !h2 || !sec.getClientRects().length) return;
    const nd = [...sec.children].filter(e => e !== chan && (h2.compareDocumentPosition(e) & Node.DOCUMENT_POSITION_FOLLOWING));
    const gioi = chan.getBoundingClientRect().top - sec.getBoundingClientRect().top - DEM;
    const ve = () => sec.querySelectorAll(".hinh").forEach(e => e.__ve && e.__ve());   // bieu do ve theo be rong moi
    for (let z = TRAN_ZOOM[sec.dataset.k] || 1.4; z > 1.001; z = Math.round((z - 0.04) * 100) / 100) {
      nd.forEach(e => { e.style.zoom = z; e.style.alignSelf = "start"; });   // khoi cao vua noi dung, khong gian ca o
      ve();
      const [day, phai] = do_la(sec, chan);
      if (day <= gioi && phai <= TRAN) { sec.dataset.zoom = z; return; }
    }
    nd.forEach(e => { e.style.zoom = ""; e.style.alignSelf = ""; });
    ve();
  });
  const cho = () => document.body.dataset.xong === "1" ? vua() : setTimeout(cho, 50);
  document.fonts.ready.then(cho);
})();
</script>
"""


def main() -> None:
    if not NGUON.exists():
        raise SystemExit("Chua co reports/slide/slide.html: chay scripts/70_xuat_bao_cao.py --slide truoc")
    if not ANH_WEB.exists():
        raise SystemExit("Chua co anh web demo: chay scripts/71_xuat_word_pbl6.py truoc (web demo dang chay)")
    tt = json.loads(THONG_TIN.read_text(encoding="utf-8"))
    goc = NGUON.read_text(encoding="utf-8")
    # AUC tu dien thong nhat voi bao cao (0,731, day15_nhan_llm.json, bo tu dien ban cuoi); slide.html cua
    # scripts/70 lay 0,736 tu day10a (ban tu dien som hon) - thay trong khoi D truoc khi JS dien vao slide 11
    m_d = re.search(r"const D = (\{.*?\});\n", goc, re.DOTALL)
    D_goc = json.loads(m_d.group(1))
    D_goc["nguon_nhan"]["auc_tu_dien"] = json.loads(
        (REPO / "reports" / "day15_nhan_llm.json").read_text(encoding="utf-8"))["nguon"]["tu_dien"]["macro_auc"]
    goc = goc[:m_d.start(1)] + json.dumps(D_goc, ensure_ascii=False) + goc[m_d.end(1):]

    khoi = list(re.finditer(r'<section class="slide[^"]*".*?</section>', goc, re.S))
    if len(khoi) != 21:
        raise SystemExit(f"Mong doi 21 slide trong {NGUON.name}, thay {len(khoi)}")
    dau, cuoi = goc[:khoi[0].start()], goc[khoi[-1].end():]
    cu = [m.group(0) for m in khoi]

    def sua_slide(s: str) -> str:
        s = re.sub(r'(<span class="eyebrow">)(\d+)( · )', lambda m: m.group(1) + MUC.get(m.group(2), m.group(2)) + m.group(3), s)
        # bao cao PBL6 thong nhat "gan nhan" (khong "gan" dau nga)
        return s.replace("RSNA KNEE · PBL<", "RSNA KNEE · PBL6<").replace("gắn", "gán").replace("Gắn", "Gán")

    D = json.loads(re.search(r"const D = (\{.*?\});\n", goc, re.DOTALL).group(1))
    T = json.loads((ANH_SLIDE / "thong_ke.json").read_text(encoding="utf-8"))
    # Slide CNN 2.5D cu (13) qua day: tach hang "Giao thuc" sang slide rieng; cac id s13-* JS van dien theo id.
    gd2 = sua_slide(cu[12])
    m_gt = re.search(r'\n    <span class="nh">Giao thức, chốt trước khi chấm</span>\n    <div class="hang">\n.*?\n    </div>', gd2, re.S)
    if not m_gt:
        raise SystemExit("Khong tim thay hang Giao thuc trong slide CNN 2.5D")
    hang_gt = m_gt.group(0).replace('<span class="nh">Giao thức, chốt trước khi chấm</span>\n    ', "")
    gd2 = gd2.replace(m_gt.group(0), "")
    moi = {"muc_luc": slide_muc_luc, "lien_quan": slide_lien_quan, "du_lieu": lambda: slide_du_lieu(D, T),
           "eda": lambda: slide_eda(D, T), "quy_trinh": slide_quy_trinh, "tien_xu_ly": lambda: slide_tien_xu_ly(T),
           "attention": slide_attention, "giao_thuc": lambda: slide_giao_thuc(hang_gt), "roc": lambda: slide_roc(D),
           "phan_tich_ca": lambda: slide_phan_tich_ca(D), "web_kien_truc": slide_web_kien_truc, "web": lambda: slide_web(ANH_WEB),
           "gioi_han": slide_gioi_han, "huong_tiep": slide_huong_tiep, "cam_on": lambda: slide_cam_on(tt)}
    hien = [bia(tt, logo_tu_mau(tt["mau_docx"]))]
    for g in GIU:
        s = moi[g]() if isinstance(g, str) else (gd2 if g == 13 else sua_slide(cu[g - 1]))
        # khoa CSS theo ten slide (khong theo vi tri): .slide[data-k="c13"], [data-k="roc"]...
        k = g if isinstance(g, str) else f"c{g}"
        if 'data-k="' not in s[:s.index(">")]:
            s = re.sub(r'^(<section class="slide[^"]*" data-ghi-chu="[^"]*")', rf'\1 data-k="{k}"', s, count=1)
        hien.append(s)
    if sorted(i for _, r, _ in NGUOI_NOI for i in r) != list(range(1, len(hien) + 1)):
        raise SystemExit(f"NGUOI_NOI khong chia dung {len(hien)} slide: sua NGUOI_NOI")
    # slide ket luan: ghi chu cap nhat 0.896
    hien[-2] = re.sub(r'data-ghi-chu="[^"]*"', f'data-ghi-chu="{h.escape(GHI_CHU_KET)}"', hien[-2], count=1)
    hien[-2] = hien[-2].replace("CẢM ƠN · HỎI ĐÁP", "PHÁT HIỆN BẤT THƯỜNG ĐẦU GỐI TRÊN MRI")
    an = [re.sub(r'^<section class="slide[^"]*"', '<div hidden data-bo="1"', s).replace("</section>", "</div>")
          for i, s in enumerate(cu, 1) if i not in GIU and i != 1]
    an.append(re.sub(r'^<section class="slide[^"]*"', '<div hidden data-bo="1"', cu[0]).replace("</section>", "</div>")
              .replace('id="bia-so"', 'id="bia-so-cu"'))

    than = "\n\n".join(hien)
    for tim, thay in SUA:
        than = thay_dung_mot(than, tim, thay)
    # thong nhat thuat ngu voi bao cao: "ca gold" -> "ca bac si"; ghi chu thuyet trinh doc bang tieng Viet
    than = than.replace("58 ca gold", "58 ca bác sĩ").replace("ca gold", "ca bác sĩ").replace("báo cáo gold", "báo cáo ca bác sĩ")

    def viet_hoa(m: re.Match) -> str:
        g = m.group(1).replace("chấm CV", "kiểm định chéo")
        g = re.sub(r"\bModel\b", "Mô hình", re.sub(r"\bmodel\b", "mô hình", g))
        return 'data-ghi-chu="' + re.sub(r"\btrain\b(?![._])", "huấn luyện", g) + '"'
    than = re.sub(r'data-ghi-chu="([^"]*)"', viet_hoa, than)
    # Ghi chu GD2 cu noi ca phan giao thuc (nay o slide sau): bo cau cuoi
    than = thay_dung_mot(than, " Giao thức chốt trước: 12 epoch, trọng số EMA ở epoch cuối, 58 ca bác sĩ không bao giờ vào train.\"",
                         " Cách huấn luyện được chốt trước, ở slide sau.\"")
    # Bien tap lai kien truc sau cac phep thay legacy; giu id JS can dien so lieu.
    for khoa, html_moi in (("c4", slide_dinov2()), ("c13", slide_cnn())):
        mau = rf'<section class="slide[^\"]*"[^>]*data-k="{khoa}"[^>]*>.*?</section>'
        than, n_thay = re.subn(mau, lambda _: html_moi, than, flags=re.S)
        if n_thay != 1:
            raise SystemExit(f"Khong tim thay dung mot slide {khoa} de bien tap")
    # Xu ly tung nut chu/ghi chu, khong doi thuoc tinh width, du lieu D hay cu phap JS.
    for m in list(re.finditer(r'data-ghi-chu="[^"]*"|>[^<>]+<', than)):
        tim = m.group(0)
        thay = so_viet_trong_chu(tim)
        if tim != thay:
            than = thay_dung_mot(than, tim, thay)
    # Ghi chu moi slide mo dau bang [ten nguoi trinh bay]; slide cuoi phan dau co cau chuyen loi.
    goi = [sv["ten"].split()[-1] for sv in tt["sinh_vien"]]
    khoi_moi = list(re.finditer(r'<section class="slide[^"]*"[^>]*?data-ghi-chu="', than))
    for i, m in reversed(list(enumerate(khoi_moi, 1))):
        ai = next(sv for sv, r, _ in NGUOI_NOI if i in r)
        than = than[:m.end()] + f"[{h.escape(goi[ai])}] " + than[m.end():]
    for (_, r, chuyen), (sau, _, _) in reversed(list(zip(NGUOI_NOI, NGUOI_NOI[1:]))):
        m = list(re.finditer(r'<section class="slide[^"]*"[^>]*?data-ghi-chu="[^"]*', than))[max(r) - 1]
        than = than[:m.end()] + f" Phần tiếp theo, bạn {h.escape(goi[sau])} trình bày {chuyen}." + than[m.end():]
    dau = thay_dung_mot(dau, "</style>", CSS_THEM + "</style>")
    dau = thay_dung_mot(dau, "<title>Slide MRI gối 58 nhãn</title>", "<title>Slide PBL6 MRI gối</title>")
    trang_html = dau + than + "\n\n" + "\n".join(an) + cuoi
    anh_roc = f'<img src="{uri("roc.png")}" alt="ROC" style="width:100%; height:100%; object-fit:contain; object-position:left top; min-height:0">'
    trang_html = thay_dung_mot(trang_html, anh_roc, roc_svg(D))

    # JS: dinh dang so hien thi, khong sua Number, toFixed toa do hay JSON.
    trang_html = thay_dung_mot(
        trang_html, 'const f = (x, d = 3) => Number(x).toFixed(d);',
        'const f = (x, d = 3) => Number(Number(x).toFixed(d)).toLocaleString("vi-VN", { minimumFractionDigits: d, maximumFractionDigits: d });')
    # Do nhan cot sau khi font tai xong; van dat data-xong o cuoi de bo chup doi duoc.
    trang_html = thay_dung_mot(trang_html, '(() => {', 'document.fonts.ready.then(() => {')
    trang_html = thay_dung_mot(trang_html, '})();', '});')
    # Cung mien [0.45, 0.95], cung chieu cao vung ve 318px (H=440, top=32, bottom=90).
    for tim, thay in (
        ('y: [0.55, 0.80], tick: [0.55, 0.05], w: 340', 'y: [0.45, 0.95], tick: [0.45, 0.05], w: 340'),
        ('y: [0.65, 0.95], tick: [0.65, 0.05], w: 620, h: 330, b: 40, bw: 62, d: 3, aria: "Giai đoạn 2 so với giai đoạn 1"',
         'y: [0.45, 0.95], tick: [0.45, 0.05], w: 620, h: 330, b: 40, bw: 62, d: 3, aria: "Giai đoạn 2 so với giai đoạn 1"'),
        ('y: [0.65, 0.95], tick: [0.65, 0.05], w: 620, h: 330, b: 40, bw: 62, d: 3, aria: "Model cuối so với các nhóm"',
         'y: [0.45, 0.95], tick: [0.45, 0.05], w: 620, h: 330, b: 40, bw: 62, d: 3, aria: "Model cuối so với các nhóm"'),
    ):
        trang_html = thay_dung_mot(trang_html, tim, thay)
    trang_html = thay_dung_mot(trang_html,
        'const W = o.w || 520, H = o.h || 220, m = { l: 46, r: 12, t: 26, b: o.b || 46 };',
        '''const cungTruc = ["s5-cot", "s6-buoc", "s14-cot", "s18-cot"].includes(host.id);
    host.__ve = () => { host.innerHTML = ""; cot(host, rows, o); };   // VUA_KHUNG ve lai sau khi phong
    const W = cungTruc ? host.clientWidth : (o.w || 520), H = cungTruc ? 440 : (o.h || 220);
    const m = cungTruc ? { l: 64, r: 20, t: 32, b: 90 } : { l: 46, r: 12, t: 26, b: o.b || 46 };''')
    # Qua ta slide 14: noi cot ten va hai cot so de chu 18px khong de len nhau.
    trang_html = thay_dung_mot(trang_html,
        'const W = o.w || 620, hang = o.hang || 26, m = { l: o.l || 128, r: 104, t: 6, b: 30 };',
        'const W = o.w || 620, hang = o.hang || 26, m = { l: o.l || 190, r: 170, t: 6, b: 30 };')
    # Chen SVG truoc khi do chu; wrap theo be rong that, khong cat hay bo nhan cot.
    trang_html = thay_dung_mot(trang_html,
        'const lines = r.ten.split("\\n");\n      lines.forEach((t, k) => { el("text", { x: X(i), y: H - m.b + 18 + k * 15, "text-anchor": "middle", class: k ? "chu" : "chu-phu" }, g).textContent = t; });',
        '''host.appendChild(svg);
      const lines = [];
      const probe = el("text", { class: "chu-phu", visibility: "hidden" }, svg);
      const maxWidth = (W - m.l - m.r) / n - 12;
      for (const line of r.ten.split("\\n")) {
        let current = "";
        for (const word of line.split(/ |(?<=-)/)) {   // ten dai (EfficientNet-B3) xuong dong o dau gach noi
          probe.textContent = current ? current + (current.endsWith("-") ? "" : " ") + word : word;
          if (current && probe.getComputedTextLength() > maxWidth) { lines.push(current); current = word; }
          else current = probe.textContent;
        }
        lines.push(current);
      }
      probe.remove();
      lines.forEach((t, k) => { el("text", { x: X(i), y: H - m.b + 26 + k * 23, "text-anchor": "middle", class: k ? "chu" : "chu-phu" }, g).textContent = t; });''')
    # nhan truc bieu do hanh trinh (trong JS): "DINOv2 dong bang" dinh vao nhan cot ke ben
    nhan_cu = 'ten: "DINOv2 đóng băng\\n58 ca, 1 mặt phẳng"'
    trang_html = thay_dung_mot(trang_html, nhan_cu, 'ten: "DINOv2\\n58 ca, 1 mặt phẳng"')
    # chu do JS dien (chan trang, dong phu slide ket luan) cung thong nhat thuat ngu
    trang_html = (trang_html.replace("58 ca gold", "58 ca bác sĩ").replace("tự gắn", "tự gán").replace("Tự gắn", "Tự gán")
                  .replace("điểm gold", "điểm ca bác sĩ").replace("CA GOLD`", "CA BÁC SĨ`"))
    # Thuật ngữ trên slide và speaker notes giữ tiếng Anh theo yêu cầu chủ project.
    # Thay cả chuỗi JS tạo nhãn biểu đồ; không sửa số liệu hay identifier.
    for cu, moi in (
        ("đóng băng", "frozen"), ("Đóng băng", "Frozen"), ("ĐÓNG BĂNG", "FROZEN"),
        ("hàm mất mát", "loss function"), ("Hàm mất mát", "Loss function"),
        ("Mất mát", "Loss"), ("mất mát", "loss"),
        ("huấn luyện", "train"), ("Huấn luyện", "Train"),
        ("kiểm định chéo", "cross-validation"),
        ("vector đặc trưng", "feature vector"), ("Đặc trưng", "Feature"), ("đặc trưng", "feature"),
        ("nhúng mặt phẳng", "plane embedding"),
        ("trọng số chú ý", "attention weight"), ("Trọng số chú ý", "Attention weight"),
        ("Mức chú ý", "Attention weight"), ("mức chú ý", "attention weight"),
        ("điểm chú ý", "attention score"),
        ("trọng số EMA", "EMA weights"), ("Trọng số EMA", "EMA weights"),
        ("trọng số", "weight"), ("Trọng số", "Weight"),
        ("Hiệu chỉnh xác suất", "Calibration"), ("hiệu chỉnh xác suất", "calibration"),
        ("Hiệu chỉnh và chọn ngưỡng", "Calibration và chọn threshold"), ("ngưỡng", "threshold"),
    ):
        trang_html = trang_html.replace(cu, moi)
    trang_html = trang_html.replace(
        "DINOv2 yếu hơn quá xa nên chỉ thêm nhiễu.",
        "Phép gộp này không cải thiện kết quả trên tập đánh giá.")
    trang_html = trang_html.replace(
        "Nhưng CNN học từ nhãn tự gán vẫn tốt ngang", "CNN: chưa thấy khác biệt rõ giữa hai nguồn nhãn")
    trang_html = trang_html.replace(
        'CNN nhãn công khai <span class="so">${f(g2.gop_2_cnn_cong_khai.auc, 3)}</span>.`;',
        'CNN nhãn công khai <span class="so">${f(g2.gop_2_cnn_cong_khai.auc, 3)}</span>. KTC hiệu số [${f(D.cuoi.so_sanh.gop_2_cnn_tu_gan.ci[0], 3)}; +${f(D.cuoi.so_sanh.gop_2_cnn_tu_gan.ci[1], 3)}] chứa 0.`;')
    RA.mkdir(parents=True, exist_ok=True)
    trang_html = thay_dung_mot(trang_html, "</html>", VUA_KHUNG + "</html>")
    trang = RA / "slide.html"
    trang.write_text(trang_html, encoding="utf-8")
    print(f"{len(hien)} slide -> {trang.relative_to(REPO)}")

    if "--html-only" in sys.argv:
        return

    spec = importlib.util.spec_from_file_location("xuat70", REPO / "scripts" / "70_xuat_bao_cao.py")
    m70 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m70)
    m70.chup_slide(trang, RA, "Slide_PBL6")


if __name__ == "__main__":
    main()
