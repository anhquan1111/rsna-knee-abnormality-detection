"""Xuat bao cao Word PBL6 theo khuon cua truong (lay file bao cao PBL5 lam goc: style, bia, logo).

    uv run --extra bao-cao python scripts/71_xuat_word_pbl6.py          # -> reports/pbl6/Bao_Cao_PBL6.docx
    uv run --extra bao-cao python scripts/71_xuat_word_pbl6.py --pdf    # them PDF qua Word tren Windows

Thong tin sinh vien, GVHD, ten hoc phan, duong dan file mau va cac cau trich bao cao vi du (Bang 2.1:
[cau, nghia, nhan|null]) nam o reports/pbl6/thong_tin.json.
Thu muc reports/pbl6/ KHONG len git (repo cong khai: bao cao co ten, MSSV va anh MRI cua cuoc thi).

So lieu doc tu reports/slide/slide.html (khoi `const D = {...}` do scripts/70 tinh tu reports/*.json)
va reports/day15_*.json, khong go tay; vai so do trong nhat ky (thoi gian chay, ty le chon series) nam
o SO_NHAT_KY kem nguon; thoi gian chay Kaggle doc tu log notebook trong data/kaggle_cnn*/. Hinh ve bang
matplotlib; anh web demo chup bang Chrome headless khi web dang chay o 127.0.0.1:8790 (khong chay thi dung
anh cu neu co). Khi web chay, kiem_thu_web() con goi API that (curl), dieu khien giao dien bang Playwright
(Chromium headless, `uv run --no-project --offline --with playwright`), chup 2 kich ban tai len / thieu mat
phang va ghi reports/pbl6/kiem_thu_web.json cho bang kiem thu chuc nang.

Trich dan kieu IEEE: viet {r:khoa} trong bai, so [n] tu danh theo thu tu xuat hien lan dau, danh muc
cuoi bai chi gom muc da trich. Hinh/bang viet {h:khoa}/{b:khoa}, so tu danh theo chuong.

--pdf: chep docx sang thu muc tam cua Windows, Word (an, khong hien cua so) cap nhat muc luc, luu lai,
xuat PDF va dem trang, roi chep ca hai ve reports/pbl6/.
"""
from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import docx
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

REPO = Path(__file__).resolve().parents[1]
RA = REPO / "reports" / "pbl6"
HINH = RA / "hinh"
THONG_TIN = RA / "thong_tin.json"
DOCX = RA / "Bao_Cao_PBL6.docx"
CHROME = "/mnt/c/Program Files/Google/Chrome/Application/chrome.exe"
WEB = "http://127.0.0.1:8790/?mau=mau1"

# So do trong nhat ky va README (khong co trong file ket qua JSON)
SO_NHAT_KY = {
    "dung_luong_gb": 569,          # README.vi.md: toan bo DICOM cua cuoc thi
    "cache_gb": 13,                # scripts/81 (ghi chu cache): output notebook tien xu ly 13 GB, 4.407 file
    "n_val_llm": 212,              # ca nhan LLM giu lai lam val trong notebook 81 (5%)
    "dp_giay": "10,7", "mot_gpu_giay": "0,47",   # kernel chan doan nn.DataParallel (ngay 14)
    "hang_may": "82,8",            # dac trung DINOv2 doan dung hang may (ngay 10)
    "auc_journey_1mp": 0.5256,     # day8_experiment.csv: DINOv2, 58 ca, 1 mat phang
    "n_test": 116,                 # uv run pytest --co
    "n_file_tai": "1.500",         # README.vi.md: tai thu ~1.500 file .dcm + >4.000 request liet ke ...
    "n_lenh_liet_ke": "4.000",
    "giay_cho_429": "179.280",     # ... thi bi HTTP 429, retry-after 179280 s (~50 gio)
}

TEN_VI = {
    "ACL": "Dây chằng chéo trước (ACL)", "MCL": "Dây chằng bên trong (MCL)",
    "Medial Meniscus": "Sụn chêm trong", "Lateral Meniscus": "Sụn chêm ngoài",
    "Medial OA": "Thoái hoá khoang trong", "Lateral OA": "Thoái hoá khoang ngoài",
    "PF OA": "Thoái hoá bánh chè – đùi", "Effusion": "Tràn dịch khớp",
    "Synovitis": "Viêm màng hoạt dịch", "Baker's": "Nang Baker",
    "Contusion": "Dập xương", "Fracture": "Gãy xương",
}

TAI_LIEU = {
    # Chu nhan: bao cao khong gioi thieu day la cuoc thi, chi mo ta du lieu -> khong ghi trang cuoc thi
    "rsna": 'Radiological Society of North America (RSNA), "RSNA Knee Abnormality Detection," bộ dữ liệu '
            "MRI khớp gối kèm báo cáo chẩn đoán, 2026.",
    "mrnet": 'N. Bien et al., "Deep-learning-assisted diagnosis for knee magnetic resonance imaging: '
             'Development and retrospective validation of MRNet," PLOS Medicine, vol. 15, no. 11, '
             "Art. no. e1002699, 2018.",
    "snorkel": 'A. Ratner, S. H. Bach, H. Ehrenberg, J. Fries, S. Wu, and C. Ré, "Snorkel: Rapid '
               'training data creation with weak supervision," Proc. VLDB Endowment, vol. 11, no. 3, '
               "pp. 269–282, 2017.",
    "gemini": 'Gemini Team, Google, "Gemini: A family of highly capable multimodal models," '
              "arXiv:2312.11805, 2023.",
    "dinov2": 'M. Oquab et al., "DINOv2: Learning robust visual features without supervision," '
              "Transactions on Machine Learning Research, 2024.",
    "ilse": 'M. Ilse, J. M. Tomczak, and M. Welling, "Attention-based deep multiple instance '
            'learning," in Proc. 35th Int. Conf. Machine Learning (ICML), 2018, pp. 2127–2136.',
    "effnet": 'M. Tan and Q. V. Le, "EfficientNet: Rethinking model scaling for convolutional neural '
              'networks," in Proc. 36th Int. Conf. Machine Learning (ICML), 2019, pp. 6105–6114.',
    "effv2": 'M. Tan and Q. V. Le, "EfficientNetV2: Smaller models and faster training," in Proc. '
             "38th Int. Conf. Machine Learning (ICML), 2021, pp. 10096–10106.",
    "hanley": 'J. A. Hanley and B. J. McNeil, "The meaning and use of the area under a receiver '
              'operating characteristic (ROC) curve," Radiology, vol. 143, no. 1, pp. 29–36, 1982.',
    "efron": "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: "
             "Chapman & Hall, 1993.",
    "pytorch": 'A. Paszke et al., "PyTorch: An imperative style, high-performance deep learning '
               'library," in Advances in Neural Information Processing Systems 32 (NeurIPS), 2019, '
               "pp. 8024–8035.",
    "pydicom": 'D. Mason, "SU-E-T-33: Pydicom: An open source DICOM library," Medical Physics, '
               "vol. 38, no. 6, p. 3493, 2011.",
    "sklearn": 'F. Pedregosa et al., "Scikit-learn: Machine learning in Python," Journal of Machine '
               "Learning Research, vol. 12, pp. 2825–2830, 2011.",
    "adamw": 'I. Loshchilov and F. Hutter, "Decoupled weight decay regularization," in Proc. Int. '
             "Conf. Learning Representations (ICLR), 2019.",
    # 6 muc duoi da doi chieu tac gia, noi dang, trang voi trang xuat ban/PubMed/arXiv (25/11/2026)
    "kneemri": 'I. Štajduhar, M. Mamula, D. Miletić, and G. Ünal, "Semi-automated detection of anterior '
               'cruciate ligament injury from MRI," Computer Methods and Programs in Biomedicine, vol. 140, '
               "pp. 151–164, 2017.",
    "elnet": 'C.-H. Tsai, N. Kiryati, E. Konen, I. Eshed, and A. Mayer, "Knee injury detection using MRI with '
             'efficiently-layered network (ELNet)," in Proc. 3rd Conf. Medical Imaging with Deep Learning '
             "(MIDL), PMLR 121, 2020, pp. 784–794.",
    "chestxray8": 'X. Wang, Y. Peng, L. Lu, Z. Lu, M. Bagheri, and R. M. Summers, "ChestX-ray8: Hospital-scale '
                  "chest X-ray database and benchmarks on weakly-supervised classification and localization of "
                  'common thorax diseases," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), '
                  "2017, pp. 2097–2106.",
    "chexpert": 'J. Irvin et al., "CheXpert: A large chest radiograph dataset with uncertainty labels and expert '
                'comparison," in Proc. AAAI Conf. Artificial Intelligence, vol. 33, 2019, pp. 590–597.',
    "chexbert": 'A. Smit, S. Jain, P. Rajpurkar, A. Pareek, A. Y. Ng, and M. P. Lungren, "CheXbert: Combining '
                "automatic labelers and expert annotations for accurate radiology report labeling using BERT,\" "
                "in Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP), 2020, pp. 1500–1519.",
    "gpt4bc": 'L. C. Adams et al., "Leveraging GPT-4 for post hoc transformation of free-text radiology reports '
              'into structured reporting: A multilingual feasibility study," Radiology, vol. 307, no. 4, '
              "Art. no. e230725, 2023.",
    # 20 muc duoi: doi chieu tac gia, ten, noi dang, so trang qua Crossref / arXiv / PubMed (14/12/2026);
    # muc nao khong ghi so trang la vi nguon goc (ky yeu ICLR) khong danh so trang. guo: trang PMLR v70
    # (proceedings.mlr.press/v70/guo17a), ensemble: Metadata.json cua proceedings.neurips.cc (14/12/2026)
    "imagenet": 'J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, "ImageNet: A large-scale hierarchical '
                'image database," in Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR), 2009, pp. 248–255.',
    "vit": 'A. Dosovitskiy et al., "An image is worth 16x16 words: Transformers for image recognition at scale," in '
           "Proc. Int. Conf. Learning Representations (ICLR), 2021.",
    "bert": 'J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of deep bidirectional transformers '
            'for language understanding," in Proc. Conf. North American Chapter of the Association for Computational '
            "Linguistics (NAACL-HLT), 2019, pp. 4171–4186.",
    "adam": 'D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in Proc. Int. Conf. Learning '
            "Representations (ICLR), 2015.",
    "sgdr": 'I. Loshchilov and F. Hutter, "SGDR: Stochastic gradient descent with warm restarts," in Proc. Int. Conf. '
            "Learning Representations (ICLR), 2017.",
    "mixed": 'P. Micikevicius et al., "Mixed precision training," in Proc. Int. Conf. Learning Representations '
             "(ICLR), 2018.",
    "polyak": 'B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation by averaging," SIAM Journal '
              "on Control and Optimization, vol. 30, no. 4, pp. 838–855, 1992.",
    "fawcett": 'T. Fawcett, "An introduction to ROC analysis," Pattern Recognition Letters, vol. 27, no. 8, '
               "pp. 861–874, 2006.",
    "guo": 'C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in Proc. '
           "34th Int. Conf. Machine Learning (ICML), 2017, pp. 1321–1330.",
    "kaufman": 'S. Kaufman, S. Rosset, C. Perlich, and O. Stitelman, "Leakage in data mining: Formulation, detection, '
               'and avoidance," ACM Transactions on Knowledge Discovery from Data, vol. 6, no. 4, pp. 1–21, 2012.',
    "varoquaux": 'G. Varoquaux and V. Cheplygina, "Machine learning for medical imaging: Methodological failures and '
                 'recommendations for the future," npj Digital Medicine, vol. 5, Art. no. 48, 2022.',
    "dietterich": 'T. G. Dietterich, R. H. Lathrop, and T. Lozano-Pérez, "Solving the multiple instance problem with '
                  'axis-parallel rectangles," Artificial Intelligence, vol. 89, no. 1–2, pp. 31–71, 1997.',
    "roth": 'H. R. Roth et al., "A new 2.5D representation for lymph node detection using random sets of deep '
            'convolutional neural network observations," in Medical Image Computing and Computer-Assisted '
            "Intervention (MICCAI), LNCS, vol. 8673, 2014, pp. 520–527.",
    "shorten": 'C. Shorten and T. M. Khoshgoftaar, "A survey on image data augmentation for deep learning," Journal '
               "of Big Data, vol. 6, Art. no. 60, 2019.",
    "ensemble": 'B. Lakshminarayanan, A. Pritzel, and C. Blundell, "Simple and scalable predictive uncertainty '
                'estimation using deep ensembles," in Advances in Neural Information Processing Systems 30 (NIPS), '
                "2017, pp. 6402–6413.",
    "nyul": 'L. G. Nyúl and J. K. Udupa, "On standardizing the MR image intensity scale," Magnetic Resonance in '
            "Medicine, vol. 42, no. 6, pp. 1072–1081, 1999.",
    "worms": 'C. G. Peterfy et al., "Whole-Organ Magnetic Resonance Imaging Score (WORMS) of the knee in '
             'osteoarthritis," Osteoarthritis and Cartilage, vol. 12, no. 3, pp. 177–190, 2004.',
    "nhieu": 'H. Song, M. Kim, D. Park, Y. Shin, and J.-G. Lee, "Learning from noisy labels with deep neural '
             'networks: A survey," IEEE Transactions on Neural Networks and Learning Systems, vol. 34, no. 11, '
             "pp. 8135–8153, 2023.",
    "liu2018": 'F. Liu et al., "Deep learning approach for evaluating knee MR images: Achieving high diagnostic '
               'performance for cartilage lesion detection," Radiology, vol. 289, no. 1, pp. 160–169, 2018.',
    "pedoia": 'V. Pedoia, B. Norman, S. N. Mehany, M. D. Bucknor, T. M. Link, and S. Majumdar, "3D convolutional '
              "neural networks for detection and severity staging of meniscus and PFJ cartilage morphological "
              'degenerative changes in osteoarthritis and anterior cruciate ligament subjects," Journal of Magnetic '
              "Resonance Imaging, vol. 49, no. 2, pp. 400–410, 2019.",
}

# Website: muc rieng theo khuon khoa, trich bang {r:khoa} nhu tai lieu, so [W1], [W2]...
# Nam: ghi khi trang co ghi (14/12/2026): timm 2019, FastAPI 2018 (tu ghi), Kaggle dataset cap nhat 2026
# (kaggle datasets list: lastUpdated 2026-08-09), uv "March 13, 2026" cuoi trang; DICOM, PyTorch khong ghi -> n.d.
WEBSITE = {
    "llmlabels": 'stevenleehans, "RSNA Knee LLM Report Labels," Kaggle dataset, 2026. [Online]. Available: '
                 "https://www.kaggle.com/datasets/stevenleehans/rsna-knee-llm-report-labels. "
                 "[Accessed: Nov. 2026].",
    "timm": 'R. Wightman, "PyTorch Image Models," GitHub repository, 2019. [Online]. Available: '
            "https://github.com/huggingface/pytorch-image-models. [Accessed: Dec. 2026].",
    "fastapi": 'S. Ramírez, "FastAPI," 2018. [Online]. Available: https://fastapi.tiangolo.com. [Accessed: Dec. 2026].',
    "uv": 'Astral, "uv," official documentation, 2026. [Online]. Available: https://docs.astral.sh/uv/. '
          "[Accessed: Dec. 2026].",
    "dataparallel": 'PyTorch, "torch.nn.DataParallel," PyTorch 2.15 documentation, n.d. [Online]. Available: '
                    "https://docs.pytorch.org/docs/2.15/generated/torch.nn.DataParallel.html. [Accessed: Dec. 2026].",
    "dicom": 'NEMA, "DICOM: Digital Imaging and Communications in Medicine – About DICOM: Overview," n.d. [Online]. '
             "Available: https://www.dicomstandard.org/about-home. [Accessed: Dec. 2026].",
}


# ============================================================ so lieu
def nap_so_lieu() -> dict:
    html = (REPO / "reports" / "slide" / "slide.html").read_text(encoding="utf-8")
    m = re.search(r"const D = (\{.*?\});\n", html, re.S)
    if not m:
        raise SystemExit("Khong thay so lieu trong reports/slide/slide.html - chay scripts/70 --slide truoc")
    D = json.loads(m.group(1))
    D["llm"] = json.loads((REPO / "reports" / "day15_nhan_llm.json").read_text(encoding="utf-8"))
    D["cuoi_day"] = json.loads((REPO / "reports" / "day15_model_cuoi.json").read_text(encoding="utf-8"))
    return D


def f(x: float, n: int = 3) -> str:
    """So thap phan kieu Viet: 0,896."""
    return f"{x:.{n}f}".replace(".", ",")


def ci(c, n: int = 3) -> str:
    return f"[{f(c[0], n)}; {f(c[1], n)}]"


def ci_dau(c, n: int = 3) -> str:
    g = lambda x: ("+" if x >= 0 else "−") + f(abs(x), n)
    return f"[{g(c[0])}; {g(c[1])}]"


def pt(x: float, n: int = 1) -> str:
    return f(100 * x, n) + "%"


# ============================================================ hinh
def chuan_bi_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    for ten in ("times.ttf", "timesbd.ttf", "timesi.ttf", "arial.ttf", "arialbd.ttf"):
        p = Path("/mnt/c/Windows/Fonts") / ten
        if p.exists():
            font_manager.fontManager.addfont(str(p))
    plt.rcParams.update({"font.family": "Times New Roman", "font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 220, "savefig.bbox": "tight"})
    return plt


XAM, XANH, CAM, LUC = "#7f8c99", "#2b6cd4", "#e0662b", "#1f9d6a"


def ve_hop(ax, x, y, w, h, chu, mau="#eef3fb", vien=XANH, dam=False, co=10):
    from matplotlib.patches import FancyBboxPatch
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.06",
                                fc=mau, ec=vien, lw=1.2))
    ax.text(x + w / 2, y + h / 2, chu, ha="center", va="center", fontsize=co,
            fontweight="bold" if dam else "normal", linespacing=1.3)


def mui_ten(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=1.1, shrinkA=0, shrinkB=0))


def hinh_tong_quan(plt, D, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.75))
    ax.set_xlim(0, 10), ax.set_ylim(0, 5.6), ax.axis("off")
    n_khong = D["du_lieu"]["n_study"] - D["du_lieu"]["n_gold"]
    so = lambda n: f"{n:,}".replace(",", ".")
    # nhanh nhan
    ax.text(0.1, 5.35, "Nhánh nhãn", fontsize=9, fontweight="bold", color="#555")
    ve_hop(ax, 0.1, 4.2, 2.6, 0.95, f"Báo cáo chẩn đoán\n{so(n_khong)} ca, 9 ngôn ngữ", co=8)
    ve_hop(ax, 3.1, 4.2, 2.6, 0.95, "Từ điển luật → LLM\nđọc báo cáo", co=8)
    ve_hop(ax, 6.1, 4.2, 3.8, 0.95, "Nhãn mềm 0–1 cho 12 bệnh\n(nhãn yếu để huấn luyện)", co=8)
    mui_ten(ax, 2.7, 4.67, 3.1, 4.67), mui_ten(ax, 5.7, 4.67, 6.1, 4.67)
    # nhanh anh
    ax.text(0.1, 3.75, "Nhánh ảnh", fontsize=9, fontweight="bold", color="#555")
    ve_hop(ax, 0.1, 2.45, 2.6, 1.1, f"DICOM 3 mặt phẳng\n{so(D['du_lieu']['n_series'])} series", co=8)
    ve_hop(ax, 3.1, 2.45, 2.6, 1.1, "Chọn series nhạy dịch,\nchuẩn hoá, 24 lát\n× 256 px", co=8)
    mui_ten(ax, 2.7, 3.0, 3.1, 3.0)
    ve_hop(ax, 6.1, 3.05, 3.8, 0.6, f"GĐ 1: DINOv2 đóng băng → {f(D['seed']['gop'])}",
           mau="#f1f2f4", vien=XAM, co=8)
    ve_hop(ax, 6.1, 2.25, 3.8, 0.6, "GĐ 2: CNN 2.5D, 6 model", mau="#e8f6ef", vien=LUC, co=8)
    mui_ten(ax, 5.7, 3.0, 6.1, 3.35), mui_ten(ax, 5.7, 3.0, 6.1, 2.55)
    mui_ten(ax, 8.0, 4.2, 8.0, 3.65)
    # gop va cham
    ve_hop(ax, 6.1, 1.05, 3.8, 0.8, f"Gộp theo hạng → 12 xác suất\nmacro AUC {f(D['cuoi']['nhom']['gop_6_cnn']['auc'])}",
           mau="#e8f6ef", vien=LUC, dam=True, co=8)
    mui_ten(ax, 8.0, 2.25, 8.0, 1.85)
    ve_hop(ax, 0.1, 1.05, 5.6, 0.8, f"{D['du_lieu']['n_gold']} ca bác sĩ gán nhãn: GĐ 2 không dùng để huấn luyện,\n"
           "chỉ dùng để chấm (macro AUC, KTC bootstrap 95%)", mau="#fdf1ea", vien=CAM, co=8)
    mui_ten(ax, 5.7, 1.45, 6.1, 1.45)
    ve_hop(ax, 6.1, 0.1, 3.8, 0.6, "Web demo cục bộ (127.0.0.1)", mau="#f1f2f4", vien=XAM, co=8)
    mui_ten(ax, 8.0, 1.05, 8.0, 0.7)
    fig.savefig(ra), plt.close(fig)


def hinh_kien_truc(plt, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 2.2))
    ax.set_xlim(0, 10), ax.set_ylim(0, 3.2), ax.axis("off")
    hop = [
        (0.0, "Một ca MRI:\n3 mặt phẳng\n× 24 lát\n× 256 px"),
        (2.0, "Cửa sổ\n3 lát liền kề\n= ảnh 3 kênh\n(2.5D)"),
        (4.0, "EfficientNet\n(ImageNet)\n→ 1 vector\nmỗi cửa sổ"),
        (6.0, "Attention\nriêng từng\nbệnh trên mọi\ncửa sổ (MIL)"),
        (8.0, "12 logit\n→ sigmoid\n→ 12 xác suất"),
    ]
    for x, chu in hop:
        ve_hop(ax, x + 0.05, 0.85, 1.75, 2.1, chu, co=8)
    for x, _ in hop[:-1]:
        mui_ten(ax, x + 1.8, 1.9, x + 2.05, 1.9)
    ax.text(5, 0.3, "Huấn luyện: lấy ngẫu nhiên 8 cửa sổ mỗi mặt phẳng. Suy luận: mỗi lát làm tâm một cửa sổ.",
            ha="center", fontsize=8, style="italic", color="#444")
    fig.savefig(ra), plt.close(fig)


def hinh_hanh_trinh(plt, D, ra: Path):
    nn, ce, cn, cf = D["nguon_nhan"], D["chon_epoch"], D["cnn"], D["cuoi"]["nhom"]["gop_6_cnn"]
    buoc = [
        ("Đoán\nmò", 0.5, None, XAM), ("DINOv2\n58 ca,\n1 mặt\nphẳng", SO_NHAT_KY["auc_journey_1mp"], None, XAM),
        ("+ 3 mặt\nphẳng", nn["A"], None, XAM), ("+ nhãn\ntừ điển", nn["B"], None, XAM),
        ("+ nhãn\nLLM", nn["D"], None, XAM), ("+ atten-\ntion\ntừng\nbệnh", D["thanh_phan"][3]["cv_cu"], None, XAM),
        ("5 head\n(đo cũ)", ce["cv_cu_bao_cao"], None, CAM),
        ("5 head\n× 3 seed\n(đo lại)", D["seed"]["gop"], D["seed"]["ci_gop"], XANH),
        ("CNN\n2.5D,\n2 model", cn["auc"], cn["ci"], LUC), ("Cuối:\n6 CNN", cf["auc"], cf["ci"], LUC),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 2.95))
    for i, (ten, v, c, mau) in enumerate(buoc):
        ax.bar(i, v, color=mau, width=0.66)
        if c:
            ax.errorbar(i, v, yerr=[[v - c[0]], [c[1] - v]], color="#222", capsize=3, lw=0.9)
        ax.text(i, (c[1] if c else v) + 0.008, f(v), ha="center", fontsize=8)
    ax.set_xticks(range(len(buoc)), [b[0] for b in buoc], fontsize=8)
    ax.set_ylim(0.45, 0.96), ax.set_ylabel("Macro AUC (58 ca bác sĩ)", fontsize=9)
    ax.tick_params(axis="y", labelsize=8)
    ax.yaxis.set_major_formatter(lambda x, _: f(x, 2))
    fig.savefig(ra), plt.close(fig)


def hinh_tung_benh(plt, D, ra: Path):
    dino = {r["nhan"]: r["dino"] for r in D["cnn"]["tung_nhan"]}
    cuoi = D["cuoi"]["tung_benh"]
    thu_tu = sorted(cuoi, key=lambda k: cuoi[k] - dino[k])
    fig, ax = plt.subplots(figsize=(6.2, 3.25))
    for i, k in enumerate(thu_tu):
        ax.plot([dino[k], cuoi[k]], [i, i], color="#bbb", lw=2, zorder=1)
        ax.scatter(dino[k], i, color=XAM, s=26, zorder=2, label="DINOv2 đóng băng (GĐ 1)" if i == 0 else None)
        ax.scatter(cuoi[k], i, color=LUC, s=26, zorder=2, label="Model cuối, gộp 6 CNN" if i == 0 else None)
        d = cuoi[k] - dino[k]
        ax.text(1.01, i, ("+" if d >= 0 else "−") + f(abs(d)), va="center", fontsize=8,
                transform=ax.get_yaxis_transform())
    ax.set_yticks(range(len(thu_tu)), [TEN_VI[k] for k in thu_tu], fontsize=8.5)
    ax.set_xlim(0.6, 1.0), ax.set_xticks([0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("AUC trên 58 ca bác sĩ", fontsize=9), ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.set_major_formatter(lambda x, _: f(x, 1))
    ax.legend(fontsize=8.5, frameon=False, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2)
    fig.savefig(ra), plt.close(fig)


# ------------------------------------------------------------ chuong du lieu
def thong_ke_du_lieu() -> dict:
    """So lieu kham pha du lieu, tinh lai tu cac bang o data/ (khong go tay).

    competition_files.csv la danh sach file lay qua API truoc khi tai khoan bi chan (khong du het
    24.371 series), nen so lat moi series tinh tren phan da liet ke va ghi ro co mau."""
    import pandas as pd
    dl = REPO / "data"
    L = list(TEN_VI)
    s = pd.read_csv(dl / "raw" / "train_series.csv")
    hd = pd.read_csv(dl / "manifest" / "dicom_headers.csv")
    ds = pd.read_csv(dl / "manifest" / "competition_files.csv")
    ds = ds[ds.name.str.startswith("train_series/")].name.str.split("/", expand=True)
    lat = ds.groupby(2).size()
    sm = pd.read_csv(dl / "interim" / "study_manifest.csv")
    gold = sm[sm.provenance == "human"]
    llm = pd.read_csv(dl / "external" / "rsna-knee-llm-report-labels" / "llm_labels_v4_blend.csv")
    vd = pd.read_csv(dl / "raw" / "train.csv").iloc[0]   # bao cao vi du: dong dau cua train.csv
    llm_vd = llm.set_index("StudyInstanceUID").loc[vd.StudyInstanceUID]
    llm = llm[~llm.StudyInstanceUID.isin(gold.StudyInstanceUID)]
    tt = s.groupby("StudyInstanceUID").size()
    tu = hd.MagneticFieldStrength.round(1)
    nd = s.groupby(["StudyInstanceUID", "Anatomical_Plane"]).Fluid_Sensitive.max().unstack()
    return {
        "series_moi_ca": tt.value_counts().sort_index().to_dict(), "series_mode_ti_le": float((tt == 5).mean()),
        "series_min": int(tt.min()), "series_max": int(tt.max()),
        "mat_phang": {pl: {"tong": int((s.Anatomical_Plane == pl).sum()),
                           "nhay": int(((s.Anatomical_Plane == pl) & (s.Fluid_Sensitive == 1)).sum())}
                      for pl in ("Sagittal", "Coronal", "Axial")},
        "nhay_dich": float(s.Fluid_Sensitive.mean()),
        "du_3_mp": float(nd.notna().all(axis=1).mean()), "nhay_3_mp": float((nd == 1).all(axis=1).mean()),
        "nhay_tung_mp": {pl: float((nd[pl] == 1).mean()) for pl in ("Sagittal", "Coronal", "Axial")},
        "hang": pd.read_csv(dl / "manifest" / "study_manufacturer.csv").manufacturer_norm.value_counts().to_dict(),
        "n_header": len(hd), "tu_truong": tu.value_counts().to_dict(),
        "rows": hd.Rows.to_numpy(), "day_lat": hd.SliceThickness.to_numpy(),
        "lat": lat.to_numpy(), "n_series_liet_ke": len(lat),
        "so_tu": sm.report_words.to_numpy(),
        "ty_le_gold": {k: float(gold[k].mean()) for k in L},
        "ty_le_llm": {k: float((llm[k] > 0.5).mean()) for k in L}, "n_llm": len(llm),
        "duong_moi_ca_gold": float(gold[L].sum(axis=1).mean()),
        "gold_khong_benh": int((gold[L].sum(axis=1) == 0).sum()),
        "vi_du": {"bao_cao": vd.Report, "llm": {k: float(llm_vd[k]) for k in L},
                  "co_nhan_bac_si": bool(vd[L].notna().any())},
    }


def nap_ca_mau(k: int = 7):
    """Mot ca gold dong goi cho web demo (khong ca nao vao train CNN): lat goc va khoi da chuan hoa.

    Doc dung duong cua web demo (src/rsna_knee/demo.py) va ham doc_series cua notebook train, nen
    hinh minh hoa la dung du lieu mo hinh nhin thay."""
    sys.path.insert(0, str(REPO / "src"))
    import numpy as np
    import pydicom

    from rsna_knee import demo
    z = REPO / "data" / "web_demo" / "ca_mau" / f"ca_mau_{k}.zip"
    series, tam, _ = demo.tach_series_tai_len([(z.name, z.read_bytes())])
    nb = demo._nap_81()
    ra = {}
    try:
        for pl in ("Sagittal", "Coronal", "Axial"):
            d = series[pl][0]
            lat = sorted(((int(getattr(x, "InstanceNumber", 0) or 0), x) for x in
                          (pydicom.dcmread(str(p)) for p in d.glob("*.dcm"))), key=lambda t: t[0])
            giua = lat[len(lat) // 2][1]
            khoi, n = nb.doc_series(d)
            ra[pl] = {"goc": giua.pixel_array.astype(np.float32), "khoi": khoi, "n": n,
                      "co": giua.pixel_array.shape,
                      "tat_ca": np.concatenate([x.pixel_array.ravel() for _, x in lat]).astype(np.float32)}
    finally:
        demo.don(tam)
    return ra


def hinh_quy_trinh(plt, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.05))
    ax.set_xlim(0, 10), ax.set_ylim(0, 4.5), ax.axis("off")
    m = MUC_TREN_HINH
    buoc = [("Thu thập dữ liệu", "4.407 ca, 569 GB;\nđọc header DICOM", f"Mục {m['dulieu']}"),
            ("Phân tích dữ liệu", "ảnh, báo cáo, nhãn;\nrút ra hướng xử lý", f"Mục {m['dulieu']}"),
            ("Tiền xử lý ảnh", "chọn series nhạy dịch,\nchuẩn hoá 3 × 24 × 256²", f"Mục {m['tienxuly']}"),
            ("Rút nhãn yếu", "từ điển luật, LLM\ncho 4.349 báo cáo", f"Mục {m['tienxuly']}, {m['huanluyen']}"),
            ("Giai đoạn 1", "DINOv2 đóng băng\n+ head attention", f"Mục {m['kientruc']}, {m['huanluyen']}"),
            ("Đánh giá, đo lại", "macro AUC, bootstrap;\nsửa chọn epoch", f"Mục {m['thucnghiem']}"),
            ("Giai đoạn 2", "CNN 2.5D huấn luyện\ntoàn mạng, 6 mô hình", f"Mục {m['kientruc']}, {m['huanluyen']}"),
            ("Gộp và triển khai", "gộp theo hạng,\nweb demo cục bộ", f"Mục {m['kientruc']}; chương {m['thiet_ke']}–{m['he_thong']}")]
    w, h, xs = 2.2, 1.75, [0.05, 2.6, 5.15, 7.7]
    vi_tri = [(xs[i], 2.6) for i in range(4)] + [(xs[3 - i], 0.2) for i in range(4)]
    for i, ((ten, ct, muc), (x, y)) in enumerate(zip(buoc, vi_tri)):
        mau, vien = ("#e8f6ef", LUC) if i >= 6 else ("#eef3fb", XANH)
        ve_hop(ax, x, y, w, h, "", mau=mau, vien=vien)
        ax.text(x + w / 2, y + h - 0.3, f"{i + 1}. {ten}", ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 0.08, ct, ha="center", va="center", fontsize=8, linespacing=1.25)
        ax.text(x + w / 2, y + 0.2, muc, ha="center", va="center", fontsize=7.5, style="italic", color="#555")
    for i in range(3):
        mui_ten(ax, xs[i] + w, 3.47, xs[i + 1], 3.47)
        mui_ten(ax, xs[3 - i], 1.07, xs[2 - i] + w, 1.07)
    mui_ten(ax, xs[3] + w / 2, 2.6, xs[3] + w / 2, 1.95)
    fig.savefig(ra), plt.close(fig)


def hinh_cau_truc(plt, D, ra: Path):
    du = D["du_lieu"]
    so = lambda n: f"{n:,}".replace(",", ".")
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    ax.set_xlim(0, 10), ax.set_ylim(0, 4.3), ax.axis("off")
    ve_hop(ax, 0.05, 1.55, 1.9, 1.2, "Bộ dữ liệu\nMRI khớp gối", mau="#f1f2f4", vien=XAM, dam=True, co=9)
    tep = [(3.25, "train.csv", f"{so(du['n_study'])} dòng, mỗi dòng một ca:\nmã ca, báo cáo chẩn đoán,\n12 cột nhãn (chỉ {du['n_gold']} ca có giá trị)"),
           (1.75, "train_series.csv", f"{so(du['n_series'])} dòng, mỗi dòng một series:\nmã ca, mã series, mặt phẳng,\ncờ nhạy dịch, cờ xoá mỡ"),
           (0.25, "train_series/", "<mã ca>/<mã series>/<lát>.dcm\nmỗi lát cắt là một file DICOM\n(ảnh + header thông số máy)")]
    for y, ten, ct in tep:
        ve_hop(ax, 2.55, y, 1.85, 0.85, ten, dam=True, co=9)
        ve_hop(ax, 4.55, y - 0.1, 5.4, 1.05, ct, mau="#ffffff", vien="#c5cdd6", co=8)
        mui_ten(ax, 1.95, 2.15, 2.55, y + 0.42)
        ax.plot([4.4, 4.55], [y + 0.42, y + 0.42], color="#999", lw=0.8)
    fig.savefig(ra), plt.close(fig)


def hinh_eda_anh(plt, T, ra: Path):
    import numpy as np
    fig, axs = plt.subplots(2, 3, figsize=(6.4, 3.95))
    for a in axs.flat:
        a.tick_params(labelsize=7.5)
    so = lambda n: f"{n:,}".replace(",", ".")
    # (a) so series moi ca
    a = axs[0, 0]
    k, v = zip(*sorted(T["series_moi_ca"].items()))
    a.bar(k, v, color=XANH, width=0.75)
    a.set_title("(a) Số series mỗi ca", fontsize=8.5), a.set_xticks(range(3, 15, 2))
    a.set_ylabel("Số ca", fontsize=8)
    a.yaxis.set_major_formatter(lambda x, _: so(int(x)))
    # (b) mat phang x nhay dich
    a = axs[0, 1]
    mp = T["mat_phang"]
    ten = list(mp)
    nh = [mp[t]["nhay"] for t in ten]
    kh = [mp[t]["tong"] - mp[t]["nhay"] for t in ten]
    a.bar(ten, nh, color=XANH, width=0.6, label="nhạy dịch")
    a.bar(ten, kh, bottom=nh, color="#c5d6ef", width=0.6, label="khác")
    a.set_title("(b) Series theo mặt phẳng", fontsize=8.5)
    a.set_ylim(0, 12500)
    a.legend(fontsize=7, frameon=False, loc="upper right", ncol=2, handlelength=1, columnspacing=0.8)
    a.yaxis.set_major_formatter(lambda x, _: so(int(x)))
    # (c) so lat moi series
    a = axs[0, 2]
    lat = np.clip(T["lat"], 0, 80)
    a.hist(lat, bins=range(10, 82, 3), color=XANH)
    a.axvline(np.median(T["lat"]), color=CAM, lw=1.2, ls="--")
    a.set_title("(c) Số lát mỗi series", fontsize=8.5)
    a.text(0.97, 0.92, f"trung vị {int(np.median(T['lat']))}", transform=a.transAxes, ha="right", fontsize=7.5, color=CAM)
    a.yaxis.set_major_formatter(lambda x, _: so(int(x)))
    # (d) hang may
    a = axs[1, 0]
    h = sorted(T["hang"].items(), key=lambda t: t[1])
    tong = sum(v for _, v in h)
    a.barh([t.title() if t != "GE" else "GE" for t, _ in h], [v for _, v in h], color=LUC, height=0.6)
    for i, (_, v) in enumerate(h):
        a.text(v + tong * 0.01, i, f(100 * v / tong, 1) + "%", va="center", fontsize=7)
    a.set_xlim(0, max(v for _, v in h) * 1.35)
    a.set_title("(d) Hãng máy (theo ca)", fontsize=8.5)
    a.xaxis.set_major_formatter(lambda x, _: so(int(x)))
    # (e) tu truong
    a = axs[1, 1]
    tt = sorted(T["tu_truong"].items())
    a.bar([f(t, 1) + " T" for t, _ in tt], [v for _, v in tt], color=LUC, width=0.6)
    for i, (_, v) in enumerate(tt):
        a.text(i, v + 80, so(v), ha="center", fontsize=7)
    a.set_title("(e) Từ trường (series đã chọn)", fontsize=8.5)
    a.yaxis.set_major_formatter(lambda x, _: so(int(x)))
    # (f) kich thuoc ma tran
    a = axs[1, 2]
    a.hist(T["rows"], bins=range(160, 1300, 64), color=LUC)
    a.set_title("(f) Kích thước ảnh (điểm ảnh)", fontsize=8.5)
    a.yaxis.set_major_formatter(lambda x, _: so(int(x)))
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fig.savefig(ra), plt.close(fig)


def hinh_eda_bao_cao(plt, D, T, ra: Path):
    import numpy as np
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.4, 2.5), gridspec_kw={"width_ratios": [1.1, 1]})
    nn = sorted(D["du_lieu"]["ngon_ngu"], key=lambda r: r["n"])
    a.barh([r["ten"] for r in nn], [r["n"] for r in nn], color=XANH, height=0.65)
    for i, r in enumerate(nn):
        a.text(r["n"] + 20, i, f"{r['n']:,}".replace(",", "."), va="center", fontsize=7)
    a.set_xlim(0, 2100), a.set_title("(a) Ngôn ngữ của báo cáo (số ca)", fontsize=8.5)
    a.tick_params(labelsize=7.5)
    a.xaxis.set_major_formatter(lambda x, _: f"{int(x):,}".replace(",", "."))
    b.hist(T["so_tu"], bins=range(0, 700, 25), color=XANH)
    b.axvline(np.median(T["so_tu"]), color=CAM, lw=1.2, ls="--")
    b.text(np.median(T["so_tu"]) + 15, b.get_ylim()[1] * 0.88, f"trung vị {int(np.median(T['so_tu']))} từ",
           fontsize=7.5, color=CAM)
    b.set_title("(b) Độ dài báo cáo (số từ)", fontsize=8.5), b.set_ylabel("Số ca", fontsize=8)
    b.tick_params(labelsize=7.5)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(ra), plt.close(fig)


def hinh_ty_le_nhan(plt, T, ra: Path):
    import numpy as np
    L = list(TEN_VI)
    thu_tu = sorted(L, key=lambda k: T["ty_le_gold"][k])
    y = np.arange(len(L))
    fig, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.barh(y + 0.19, [100 * T["ty_le_gold"][k] for k in thu_tu], height=0.38, color=CAM,
            label="58 ca có nhãn bác sĩ")
    ax.barh(y - 0.19, [100 * T["ty_le_llm"][k] for k in thu_tu], height=0.38, color=XANH,
            label=f"{T['n_llm']:,}".replace(",", ".") + " ca nhãn LLM (xác suất > 0,5)")
    ax.set_yticks(y, [TEN_VI[k] for k in thu_tu], fontsize=8.5)
    ax.set_xlabel("Tỷ lệ ca dương tính (%)", fontsize=9), ax.tick_params(axis="x", labelsize=8)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.savefig(ra), plt.close(fig)


def hinh_mri(plt, M, ra: Path):
    import numpy as np
    fig, axs = plt.subplots(1, 3, figsize=(6.4, 2.45))
    ten = {"Sagittal": "Sagittal (đứng dọc)", "Coronal": "Coronal (đứng ngang)",
           "Axial": "Axial (nằm ngang)"}
    for a, pl in zip(axs, ("Sagittal", "Coronal", "Axial")):
        g = M[pl]["goc"]
        lo, hi = np.percentile(M[pl]["tat_ca"], (1, 99))
        a.imshow(np.clip((g - lo) / (hi - lo), 0, 1), cmap="gray")
        a.set_title(ten[pl], fontsize=8.5)
        a.text(0.5, -0.07, f"{M[pl]['n']} lát gốc · {M[pl]['co'][0]} × {M[pl]['co'][1]} điểm ảnh",
               transform=a.transAxes, ha="center", va="top", fontsize=7.5)
        a.axis("off")
    fig.tight_layout(w_pad=0.6)
    fig.savefig(ra), plt.close(fig)


def hinh_tien_xu_ly(plt, M, ra: Path):
    import numpy as np
    m = M["Sagittal"]
    g, khoi = m["goc"], m["khoi"]
    lo, hi = np.percentile(m["tat_ca"], (1, 99))
    fig = plt.figure(figsize=(6.4, 3.05))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.5, 0.78], hspace=0.42, wspace=0.28)
    a = fig.add_subplot(gs[0, 0])
    a.imshow(g, cmap="gray"), a.axis("off")
    a.set_title(f"(a) Lát gốc {g.shape[0]}×{g.shape[1]},\nhiển thị min–max", fontsize=8)
    a = fig.add_subplot(gs[0, 1])
    v = m["tat_ca"]
    a.hist(v[v > 0], bins=80, color=XAM, log=True)
    for x in (lo, hi):
        a.axvline(x, color=CAM, lw=1.1, ls="--")
    a.set_title("(b) Cường độ cả series,\ncắt ở phân vị 1 và 99", fontsize=8)
    a.tick_params(labelsize=6.5), a.set_yticks([]), a.minorticks_off()
    a.spines["left"].set_visible(False)
    a = fig.add_subplot(gs[0, 2])
    k = 12
    a.imshow(khoi[k], cmap="gray", vmin=0, vmax=255), a.axis("off")
    a.set_title("(d) Sau chuẩn hoá,\n256×256, uint8", fontsize=8)
    a = fig.add_subplot(gs[0, 3])
    a.imshow(np.stack([khoi[k - 1], khoi[k], khoi[k + 1]], -1)), a.axis("off")
    a.set_title("(e) Cửa sổ 2.5D: lát\nk−1, k, k+1 → R, G, B", fontsize=8)
    con = gs[1, :].subgridspec(1, 8, wspace=0.06)
    for j, i in enumerate(range(2, 24, 3)):
        a = fig.add_subplot(con[0, j])
        a.imshow(khoi[i], cmap="gray", vmin=0, vmax=255), a.axis("off")
        a.set_title(f"lát {i + 1}", fontsize=7)
    fig.text(0.5, 0.0, f"(c) 24 lát lấy cách đều theo chiều sâu từ {m['n']} lát gốc (hiện 8 lát, cách nhau 3)",
             ha="center", fontsize=8)
    fig.savefig(ra), plt.close(fig)


def hinh_roc(plt, D, ra: Path, k: float = 1.0, cham: bool = False, co=(6.4, 3.95), gon: bool = False) -> float:
    """ROC tung benh cua mo hinh cuoi (gop hang 6 CNN). Tra macro AUC de doi chieu voi file ket qua.

    cham=True: so thap phan dau cham. gon=True (ban slide): bo dong "x ca duong" va so truc o cac o trong,
    de chu con lai du to khi chieu."""
    fm = (lambda x, n=3: f"{x:.{n}f}") if cham else f
    import numpy as np
    from scipy.stats import rankdata
    from sklearn.metrics import roc_auc_score, roc_curve
    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu
    y, _, uid = gold_theo_fold()
    z = np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz")
    if str(z["uid_md5"]) != ma_thu_tu(uid):
        raise SystemExit("Thu tu ca trong day15_model_cuoi_du_doan.npz khac thu tu gold hien tai")
    P = np.mean([np.column_stack([rankdata(z[f"model_{s}"][:, j]) for j in range(12)]) for s in range(1, 7)], 0)
    fig, axs = plt.subplots(3, 4, figsize=co, sharex=True, sharey=True)
    auc = []
    for j, (ten, a) in enumerate(zip(TEN_VI, axs.flat)):
        fpr, tpr, _ = roc_curve(y[:, j], P[:, j])
        auc.append(roc_auc_score(y[:, j], P[:, j]))
        a.plot([0, 1], [0, 1], color="#bbb", lw=0.8, ls=":")
        a.plot(fpr, tpr, color=LUC, lw=1.4)
        a.fill_between(fpr, tpr, step=None, color=LUC, alpha=0.08)
        a.set_title(TEN_VI[ten].split(" (")[0], fontsize=8 * k)
        a.text(0.96, 0.05, f"AUC {fm(auc[-1])}", ha="right", fontsize=7.5 * k, transform=a.transAxes)
        if not gon:
            a.text(0.96, 0.05 + 0.13 * k, f"{int(y[:, j].sum())} ca dương", ha="right", fontsize=7 * k, color="#555",
                   transform=a.transAxes)
        a.tick_params(labelsize=7 * k)
        a.set_xticks([0, 1] if gon else [0, 0.5, 1]), a.set_yticks([0, 1] if gon else [0, 0.5, 1])
        if gon:
            a.label_outer()
        a.xaxis.set_major_formatter(lambda x, _: fm(x, 1)), a.yaxis.set_major_formatter(lambda x, _: fm(x, 1))
    fig.supxlabel("Tỷ lệ dương tính giả (1 − độ đặc hiệu)", fontsize=8.5 * k)
    fig.supylabel("Độ nhạy", fontsize=8.5 * k)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    fig.savefig(ra), plt.close(fig)
    return float(np.mean(auc))


def hinh_web_kien_truc(plt, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.set_xlim(0, 10), ax.set_ylim(0, 4.6), ax.axis("off")
    for x, ten in ((0.1, "Lớp giao diện"), (3.5, "Lớp máy chủ"), (6.9, "Lớp suy luận")):
        ax.text(x, 4.4, ten, fontsize=9, fontweight="bold", color="#555")
    ve_hop(ax, 0.1, 1.6, 2.7, 2.6, "Trình duyệt\n(trang HTML tĩnh)\n\n• chọn ca mẫu,\n  tải zip DICOM\n• bảng 12 xác suất\n"
           "• khung xem lát\n  mô hình chú ý", co=7.5)
    ve_hop(ax, 3.5, 1.6, 2.7, 2.6, "FastAPI\n127.0.0.1:8790\n\nGET  /\nGET  /api/ca-mau\nPOST /api/du-doan\n\n"
           "giới hạn 400 MB", mau="#f1f2f4", vien=XAM, co=7.5)
    for i, chu in enumerate(("1. Gom file theo series,\nsuy mặt phẳng từ header",
                             "2. Đọc, chuẩn hoá: hàm tiền\nxử lý lúc huấn luyện",
                             "3. 5 CNN trên GPU, trung\nbình xác suất, lát chính")):
        ve_hop(ax, 6.9, 3.4 - i * 0.9, 3.0, 0.78, chu, mau="#e8f6ef", vien=LUC, co=7.5)
    for i in range(2):
        mui_ten(ax, 8.4, 3.4 - i * 0.9, 8.4, 3.18 - i * 0.9)
    ax.annotate("", xy=(3.5, 3.1), xytext=(2.8, 3.1), arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 1.1})
    ax.annotate("", xy=(2.8, 2.7), xytext=(3.5, 2.7), arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 1.1, "ls": "--"})
    ax.text(3.15, 3.22, "HTTP", ha="center", fontsize=7), ax.text(3.15, 2.45, "JSON", ha="center", fontsize=7)
    ax.annotate("", xy=(6.9, 2.9), xytext=(6.2, 2.9), arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 1.1})
    for x, chu in ((0.1, "Trọng số 5 CNN\n(trọng số EMA, epoch 12)"), (3.5, "Ca mẫu: zip DICOM\n+ nhãn bác sĩ"),
                   (6.9, "Thư mục tạm cho ca tải\nlên, xoá sau mỗi lượt")):
        ve_hop(ax, x, 0.15, 2.7 if x < 6 else 3.0, 0.85, chu, mau="#fdf1ea", vien=CAM, co=7.5)
    ax.text(5.0, 1.22, "Lưu trên máy (không gửi ra ngoài)", ha="center", fontsize=7.5, style="italic", color="#555")
    fig.savefig(ra), plt.close(fig)


def hinh_web_tuan_tu(plt, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.set_xlim(0, 10), ax.set_ylim(0, 11.4), ax.axis("off")
    cot = {"nd": 0.8, "td": 2.7, "api": 4.6, "sl": 6.6, "gpu": 8.9}
    for k, ten in (("nd", "Người dùng"), ("td", "Trình duyệt"), ("api", "FastAPI"), ("sl", "Lớp suy luận"),
                   ("gpu", "5 CNN (GPU)")):
        ve_hop(ax, cot[k] - 0.8, 10.55, 1.6, 0.7, ten, co=7.5, dam=True)
        ax.plot([cot[k]] * 2, [0.2, 10.55], color="#aaa", lw=0.8, ls=":")
    tin = [
        ("nd", "td", "chọn ca mẫu / kéo thả zip", False), ("td", "api", "POST /api/du-doan", False),
        ("api", "sl", "gom series, suy mặt phẳng", False), ("sl", "sl", "chọn series nhạy dịch, chuẩn hoá → 3×24×256²", False),
        ("sl", "gpu", "72 cửa sổ 2.5D, chạy lần lượt 5 mô hình", False),
        ("gpu", "sl", "mỗi mô hình: 12 logit + trọng số chú ý", True),
        ("sl", "sl", "sigmoid, trung bình 5 mô hình; lát chính mỗi bệnh", False),
        ("sl", "api", "12 bệnh + 72 lát JPEG", True), ("api", "td", "JSON (xoá thư mục tạm)", True),
        ("td", "nd", "bảng 12 xác suất + lát chú ý", True),
    ]
    for i, (a, b, chu, ve) in enumerate(tin):
        y = 9.75 - i * 1.0
        if a == b:
            x = cot[a]
            ax.plot([x, x + 0.35, x + 0.35, x], [y + 0.12, y + 0.12, y - 0.28, y - 0.28], color="#333", lw=0.9)
            ax.text(x - 0.1, y - 0.08, chu, ha="right", va="center", fontsize=7,
                    bbox={"fc": "white", "ec": "none", "pad": 0.5})
            continue
        ax.annotate("", xy=(cot[b], y), xytext=(cot[a], y),
                    arrowprops={"arrowstyle": "-|>", "color": "#333", "lw": 0.9, "ls": "--" if ve else "-"})
        ax.text((cot[a] + cot[b]) / 2, y + 0.16, chu, ha="center", fontsize=7,
                bbox={"fc": "white", "ec": "none", "pad": 0.3})
    fig.savefig(ra), plt.close(fig)


def phan_tich_ca() -> dict:
    """Ket qua web demo tren 8 ca mau (data/web_demo/phan_tich_ca/ca_<k>.json, khong len git).

    Thieu file thi goi web dang chay (127.0.0.1:8790) bang curl, dung duong ca tai len."""
    import numpy as np
    import pandas as pd
    goc = REPO / "data" / "web_demo"
    ra = goc / "phan_tich_ca"
    ra.mkdir(parents=True, exist_ok=True)
    uid = dict(enumerate((goc / "ca_mau" / "danh_sach.txt").read_text().split(), 1))
    tr = pd.read_csv(REPO / "data" / "raw" / "train.csv", dtype={"StudyInstanceUID": str}).set_index("StudyInstanceUID")
    ca, tap_trung = {}, {}
    for k in uid:
        f = ra / f"ca_{k}.json"
        if not f.exists():
            subprocess.run(["curl", "-s", "-m", "180", "-F", f"tep=@{goc / 'ca_mau' / f'ca_mau_{k}.zip'}",
                            "http://127.0.0.1:8790/api/du-doan", "-o", str(f)], check=True)
        d = json.loads(f.read_text(encoding="utf-8"))
        if "benh" not in d:
            raise SystemExit(f"Web demo tra loi cho ca {k}: {d}")
        g = tr.loc[uid[k]]
        for b in d["benh"]:
            b["bac_si"] = int(g[b["ma"]])
            a = np.array(b["chu_y"], float).ravel()
            a = a / a.sum()
            tap_trung.setdefault(b["ma"], []).append(float(np.sort(a)[-5:].sum()))
        ca[k] = d
    return {"ca": ca, "tap_trung": {m: float(np.mean(v)) for m, v in tap_trung.items()},
            "n_cua_so": 3 * 24}


CA_TOT, CA_KEM = (1, "Baker's"), (3, "Synovitis")   # ca mau 1 tren web; ca 3 khong len web (mo hinh bat 1/3)


def hinh_phan_tich_ca(plt, PT, ra: Path):
    import base64
    import io

    import numpy as np
    from PIL import Image
    fig = plt.figure(figsize=(6.4, 4.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 2.1], hspace=0.55, wspace=0.18)
    mau_mp = (XANH, LUC, CAM)
    ymax = 0
    hang = []
    for r, (k, ma) in enumerate((CA_TOT, CA_KEM)):
        d = PT["ca"][k]
        b = next(x for x in d["benh"] if x["ma"] == ma)
        a = np.array(b["chu_y"], float)
        j, t = b["lat_chinh"]["mat_phang"], b["lat_chinh"]["lat"]
        anh = Image.open(io.BytesIO(base64.b64decode(d["mat_phang"][j]["lat"][t])))
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(np.asarray(anh), cmap="gray"), ax.axis("off")
        ax.set_title(f"{d['mat_phang'][j]['mat_phang']}, lát {t + 1}", fontsize=7.5)
        ax2 = fig.add_subplot(gs[r, 1])
        for jj in range(3):
            ax2.bar(np.arange(24) + 24 * jj, a[jj], color=mau_mp[jj], width=0.85,
                    label=d["mat_phang"][jj]["mat_phang"] if r == 0 else None)
        ax2.axhline(1 / PT["n_cua_so"], color="#555", lw=0.8, ls=":")
        ax2.set_xticks([12, 36, 60], ["Sagittal", "Coronal", "Axial"], fontsize=7.5)
        ax2.set_yticks(np.arange(0, 0.121, 0.02)), ax2.tick_params(axis="y", labelsize=7)
        ax2.yaxis.set_major_formatter(lambda x, _: f(x, 2))
        ymax = max(ymax, a.max())
        ten = "Ca A" if r == 0 else "Ca B"
        ax2.set_title(f"{ten} · {TEN_VI[ma]}: bác sĩ ghi {'có' if b['bac_si'] else 'không'}, mô hình "
                      f"{f(b['p'], 2)}", fontsize=8, loc="left")
        hang.append(ax2)
    for ax2 in hang:
        ax2.set_ylim(0, ymax * 1.12)
    hang[0].text(71, 1 / PT["n_cua_so"], "chia đều (1/72)", ha="right", va="bottom", fontsize=6.5, color="#555")
    fig.text(0.62, 0.0, "Trọng số chú ý của bệnh trên 72 cửa sổ (3 mặt phẳng × 24 lát)", ha="center", fontsize=8)
    fig.savefig(ra), plt.close(fig)


def ktc_tung_benh(D) -> dict:
    """AUC va KTC bootstrap 95% tung benh cua mo hinh cuoi, dung dung ham lay mau cua scripts/93."""
    import importlib.util

    import numpy as np
    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu
    sp = importlib.util.spec_from_file_location("cham93", REPO / "scripts" / "93_cham_model_cuoi.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    y, _, uid = gold_theo_fold()
    z = np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz")
    if str(z["uid_md5"]) != ma_thu_tu(uid):
        raise SystemExit("Thu tu ca trong day15_model_cuoi_du_doan.npz khac thu tu gold hien tai")
    g = m.gop([z[f"model_{s}"] for s in range(1, 7)])
    mau = list(m._mau(y, 2000, 0))
    ra = {}
    for j, ten in enumerate(m.L):
        auc = m._auc_nhanh(y[:, j], g[:, j])
        if abs(auc - D["cuoi"]["tung_benh"][ten]) > 5e-4:
            raise SystemExit(f"AUC {ten} tinh lai {auc:.4f} lech file ket qua")
        ra[ten] = [float(v) for v in np.percentile([m._auc_nhanh(y[i, j], g[i, j]) for i in mau], [2.5, 97.5])]
    return ra


def anh_slide(M, ra_thu_muc: Path) -> None:
    """Anh khong chu cho slide (chu dat bang HTML de cung font slide)."""
    import numpy as np
    from PIL import Image
    ra_thu_muc.mkdir(parents=True, exist_ok=True)
    for pl in ("Sagittal", "Coronal", "Axial"):
        g = M[pl]["goc"]
        lo, hi = np.percentile(M[pl]["tat_ca"], (1, 99))
        Image.fromarray((np.clip((g - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(ra_thu_muc / f"mri_{pl}.png")
    m = M["Sagittal"]
    g = m["goc"]
    Image.fromarray((255 * (g - g.min()) / (g.max() - g.min())).astype(np.uint8)).save(ra_thu_muc / "txl_goc.png")
    Image.fromarray(m["khoi"][12]).save(ra_thu_muc / "txl_chuan.png")
    Image.fromarray(np.stack([m["khoi"][11], m["khoi"][12], m["khoi"][13]], -1)).save(ra_thu_muc / "txl_rgb.png")
    o = list(m["khoi"]) + [np.zeros_like(m["khoi"][0])]   # 24 lat + 1 o trong -> luoi vuong 5 x 5
    luoi = np.vstack([np.hstack(o[r * 5:(r + 1) * 5]) for r in range(5)])
    Image.fromarray(luoi).save(ra_thu_muc / "txl_24_lat.png")


def chup_web(ra: Path) -> None:
    """Chup web demo bang Chrome headless (khong hien cua so). Web khong chay thi giu anh cu."""
    import urllib.request
    try:
        urllib.request.urlopen("http://127.0.0.1:8790/api/ca-mau", timeout=3)
    except OSError:
        if ra.exists():
            print("  web demo khong chay - dung anh chup cu", ra.name)
            return
        raise SystemExit("Web demo chua chay: uv run --extra demo python scripts/95_web_demo.py")
    doi = lambda p: subprocess.run(["wslpath", "-w", str(p)], capture_output=True, text=True,
                                   check=True).stdout.strip()
    ho_so = Path(tempfile.mkdtemp(prefix="chrome_pbl6_"))
    tam = ra.with_suffix(".tam.png")
    subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
                    f"--user-data-dir={doi(ho_so)}", "--virtual-time-budget=60000", "--window-size=1600,1080",
                    "--force-device-scale-factor=2", f"--screenshot={doi(tam)}", WEB],
                   capture_output=True, timeout=240)
    shutil.rmtree(ho_so, ignore_errors=True)
    if not tam.exists():
        raise SystemExit("Chrome khong chup duoc web demo")
    tam.replace(ra)


# ------------------------------------------------------------ nhat ky huan luyen, nguong 0,5, web (ban sua 14/12)
THU_MUC_KERNEL = {"rsna-knee-train-25d": "kaggle_cnn", "rsna-knee-train-25d-seed-moi": "kaggle_cnn_seed_moi",
                  "rsna-knee-train-25d-nhan-minh": "kaggle_cnn_nhan_minh"}
THAM_SO_CHUNG = ("PRETRAINED", "EPOCHS", "BS", "ACCUM", "T_TRAIN", "LR_ENC", "LR_HEAD", "WD", "WARMUP", "EMA_DECAY",
                 "VAL_FRAC", "SEED", "SIZE", "DEPTH")
TEN_MH = {"efficientnet_b3": "EfficientNet-B3", "tf_efficientnetv2_b2": "EfficientNetV2-B2"}
BENH_NHAM_LAN = ["ACL", "Effusion", "MCL", "Synovitis"]   # khu tru AUC cao; pho bien nhat; hiem nhat; AUC thap nhat


def nap_nhat_ky(D) -> list[dict]:
    """6 lan chay CNN cua ban cuoi: nhat_ky.json (loss, AUC moi epoch, cau hinh) theo thu tu #1-#6.
    Kiem: AUC epoch 12 trung file ket qua, cau hinh chung giong nhau, cung so ca train/val."""
    tm = {m["so"]: m for m in D["cuoi"]["tung_model"]}
    ra = []
    for m in D["cuoi_day"]["danh_sach"]:
        f_ = REPO / "data" / THU_MUC_KERNEL[m["kernel"]] / m["mo_hinh"] / "nhat_ky.json"
        nk = json.loads(f_.read_text(encoding="utf-8"))
        if abs(nk["epoch"][-1]["gold_ema"] - tm[m["so"]]["auc"]) > 5e-4:
            raise SystemExit(f"{f_}: AUC epoch cuoi lech day15_model_cuoi.json")
        bb, seed = m["mo_hinh"].rsplit("_s", 1)
        ra.append({**m, **nk, "backbone": bb, "seed_mh": int(seed), "auc": tm[m["so"]]["auc"], "ci": tm[m["so"]]["ci"]})
    for r in ra[1:]:
        for k in THAM_SO_CHUNG:
            if r["cau_hinh"][k] != ra[0]["cau_hinh"][k]:
                raise SystemExit(f"Tham so {k} khac nhau giua cac lan chay")
        for k in ("n_train", "n_val", "n_gold", "n_bo_trung_bao_cao", "n_bo_khong_anh"):
            if r[k] != ra[0][k]:
                raise SystemExit(f"{k} khac nhau giua cac lan chay")
    return ra


def hinh_huan_luyen(plt, NK, ra: Path):
    mau = [XANH, LUC, "#6f9fe6", "#62c49a", CAM, "#b0612e"]
    fig, axs = plt.subplots(1, 3, figsize=(6.6, 2.55))
    for r, c in zip(NK, mau):
        x = [e["epoch"] for e in r["epoch"]]
        ls = "-" if r["nhan"] == "cong_khai" else "--"
        nhan = f"#{r['so']} {TEN_MH[r['backbone']]}, seed {r['seed_mh']}" + (" (nhãn tự gán)" if r["nhan"] == "tu_gan" else "")
        axs[0].plot(x, [e["loss"] for e in r["epoch"]], color=c, lw=1.2, ls=ls, label=nhan)
        axs[1].plot(x, [e["val_llm_ema"] for e in r["epoch"]], color=c, lw=1.2, ls=ls)
        axs[2].plot(x, [e["gold_ema"] for e in r["epoch"]], color=c, lw=1.2, ls=ls)
    for a, t in zip(axs, ("a) Loss huấn luyện (BCE)", f"b) AUC {NK[0]['n_val']} ca nhãn LLM giữ lại",
                          f"c) AUC {NK[0]['n_gold']} ca bác sĩ (chỉ ghi lại)")):
        a.set_title(t, fontsize=8.5), a.set_xlabel("Epoch", fontsize=8)
        a.set_xticks([1, 4, 8, 12]), a.tick_params(labelsize=7.5)
        a.yaxis.set_major_formatter(lambda v, _: f(v, 2))
    axs[1].set_ylim(0.55, 0.92), axs[2].set_ylim(0.55, 0.92)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=7.5, frameon=False, loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.17))
    fig.tight_layout(w_pad=0.8)
    fig.savefig(ra), plt.close(fig)


def do_nguong(D) -> dict:
    """Do nhay, do dac hieu, ma tran nham lan o nguong minh hoa 0,5 tren xac suat TRUNG BINH 6 CNN (sigmoid
    cua logit trong day15_model_cuoi_du_doan.npz), va macro AUC cua trung binh 6 / 5 CNN (web dung 5)
    de doi chieu voi gop hang. Bootstrap dung ham lay mau cua scripts/93."""
    import importlib.util

    import numpy as np
    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu
    sp = importlib.util.spec_from_file_location("cham93", REPO / "scripts" / "93_cham_model_cuoi.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    y, _, uid = gold_theo_fold()
    z = np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz")
    if str(z["uid_md5"]) != ma_thu_tu(uid):
        raise SystemExit("Thu tu ca trong day15_model_cuoi_du_doan.npz khac thu tu gold hien tai")
    lg = [z[f"model_{s}"].astype(float) for s in range(1, 7)]
    sig = lambda a: 1 / (1 + np.exp(-a))
    p6, p5, hang6 = np.mean([sig(a) for a in lg], 0), np.mean([sig(a) for a in lg[:5]], 0), m.gop(lg)
    if abs(m._macro(y, hang6) - D["cuoi"]["nhom"]["gop_6_cnn"]["auc"]) > 5e-4:
        raise SystemExit("Gop hang 6 CNN tinh lai lech file ket qua")
    ra = {"n": len(y), "tb6": {"auc": m._macro(y, p6), "ci": m.ktc(y, p6)},
          "tb5": {"auc": m._macro(y, p5), "ci": m.ktc(y, p5), "chenh_ci": m.ktc_cap(y, hang6, p5)}}
    du = p6 >= 0.5
    ra["benh"] = {}
    for j, k in enumerate(m.L):
        tp, fn = int((du[:, j] & (y[:, j] == 1)).sum()), int((~du[:, j] & (y[:, j] == 1)).sum())
        tn, fp = int((~du[:, j] & (y[:, j] == 0)).sum()), int((du[:, j] & (y[:, j] == 0)).sum())
        ra["benh"][k] = {"tp": tp, "fn": fn, "tn": tn, "fp": fp, "nhay": tp / (tp + fn), "dac_hieu": tn / (tn + fp)}
    b = ra["benh"].values()
    ra["tong"] = {k: sum(x[k] for x in b) for k in ("tp", "fn", "tn", "fp")}
    ra["tb_nhay"] = float(np.mean([x["nhay"] for x in b]))
    ra["tb_dac_hieu"] = float(np.mean([x["dac_hieu"] for x in b]))
    ra["p_max"], ra["p_min"] = float(p6.max()), float(p6.min())
    # PR-AUC (average precision) tung benh cua mo hinh cuoi (gop hang 6 CNN; AP chi phu thuoc thu hang)
    from sklearn.metrics import average_precision_score
    ra["ap"] = {k: {"ap": float(average_precision_score(y[:, j], hang6[:, j])), "nen": float(y[:, j].mean())}
                for j, k in enumerate(m.L)}
    ra["ap_macro"] = float(np.mean([v["ap"] for v in ra["ap"].values()]))
    ra["nen_macro"] = float(np.mean([v["nen"] for v in ra["ap"].values()]))
    return ra


def thoi_gian_kaggle(NK) -> dict:
    """Thoi gian tung lan chay Kaggle doc tu log notebook (data/<thu muc>/<kernel>.log): phut tao bo nho dem
    (tien xu ly) va tong gio. Kiem: tong ~ bo nho dem + mo hinh lau nhat cua lan chay do."""
    ra = {}
    for kernel, thu_muc in THU_MUC_KERNEL.items():
        dong = "".join(x["data"] for x in json.loads((REPO / "data" / thu_muc / f"{kernel}.log").read_text()))
        cache = float(re.search(r"tien xu ly xong ([\d.]+) phut", dong).group(1))
        tong = float(re.search(r"XONG TAT CA sau ([\d.]+) gio", dong).group(1))
        gio = [r["gio"] for r in NK if r["kernel"] == kernel]
        if gio and abs(tong - (cache / 60 + max(gio))) > 0.06:
            raise SystemExit(f"{kernel}: tong {tong} gio khong khop bo nho dem + huan luyen")
        ra[kernel] = {"cache_phut": cache, "tong_gio": tong, "so": [r["so"] for r in NK if r["kernel"] == kernel]}
    return ra


def ca_mau_web() -> dict:
    """8 ca mau da dong goi, ca nao len web (THU_TU_MAU trong src/rsna_knee/demo.py) va vi sao: tinh lai so benh
    bac si ghi nhan ma trung binh xac suat 5 CNN (nhu web) xep vao top N, tu reports/day15_model_cuoi_du_doan.npz."""
    import numpy as np
    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu
    hien = [int(v) for v in re.search(r"THU_TU_MAU = \(([\d, ]+)\)",
                                       (REPO / "src" / "rsna_knee" / "demo.py").read_text()).group(1).split(",")]
    y, _, uid = gold_theo_fold()
    z = np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz")
    if str(z["uid_md5"]) != ma_thu_tu(uid):
        raise SystemExit("Thu tu ca trong day15_model_cuoi_du_doan.npz khac thu tu gold hien tai")
    p5 = np.mean([1 / (1 + np.exp(-z[f"model_{s}"].astype(float))) for s in range(1, 6)], 0)
    ds = (REPO / "data" / "web_demo" / "ca_mau" / "danh_sach.txt").read_text().split()
    ca = {}
    for k, u in enumerate(ds, 1):
        i = list(uid).index(u)
        n = int(y[i].sum())
        top = np.argsort(-p5[i])[:n]
        ca[k] = {"n": n, "trung": int(y[i, top].sum()), "hien": k in hien}
    ti = {k: v["trung"] / v["n"] for k, v in ca.items()}
    bo = [k for k in ca if not ca[k]["hien"]]
    if len(ca) != 8 or len(hien) != 6 or max(ti[k] for k in bo) >= min(ti[k] for k in hien):
        raise SystemExit("Ca mau tren web khong con dung ly do da ghi (bo cac ca mo hinh xep kem nhat)")
    return {"ca": ca, "hien": hien, "bo": bo}


def the_dicom_mau() -> dict:
    """PhotometricInterpretation, RescaleSlope/Intercept cua moi lat trong 8 ca mau co o may (header, khong doc anh)."""
    import collections
    import io
    import zipfile
    import pydicom
    pi, rs, n = collections.Counter(), collections.Counter(), 0
    for f_ in sorted((REPO / "data" / "web_demo" / "ca_mau").glob("ca_mau_*.zip")):
        z = zipfile.ZipFile(f_)
        for m in z.infolist():
            if m.is_dir():
                continue
            ds = pydicom.dcmread(io.BytesIO(z.read(m)), stop_before_pixels=True, force=True)
            n += 1
            pi[str(getattr(ds, "PhotometricInterpretation", "khong"))] += 1
            rs[(str(getattr(ds, "RescaleSlope", "khong")), str(getattr(ds, "RescaleIntercept", "khong")))] += 1
    return {"n_lat": n, "pi": dict(pi), "rescale": {f"{a}|{b}": v for (a, b), v in rs.items()}}


# Kich ban giao dien: tai zip len, doc bang xac suat, bam benh thu 3, chup man hinh (Chromium headless cua Playwright,
# khong mo cua so). Chay bang `uv run --no-project --offline --with playwright` (goi da co trong bo nho dem uv).
KICH_BAN_UI = r'''
import glob, json, os, sys
from playwright.sync_api import sync_playwright
vao, ra = json.loads(sys.argv[1]), sys.argv[2]
kq = {}
with sync_playwright() as pw:
    vo = glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell"))
    b = pw.chromium.launch(headless=True, executable_path=sorted(vo)[-1])
    pg = b.new_page(viewport={"width": 1600, "height": 1080}, device_scale_factor=2)
    pg.goto("http://127.0.0.1:8790/")
    pg.wait_for_selector("#fileInput", state="attached")
    for ten, z, anh in vao:
        with pg.expect_response(lambda r: "/api/du-doan" in r.url, timeout=180000) as rr:
            pg.set_input_files("#fileInput", z)
        data = rr.value.json()
        pg.wait_for_selector("#diseaseTableBody tr.disease-row")
        pg.wait_for_timeout(1500)
        pct = [int(t.rstrip("%")) for t in pg.locator("#diseaseTableBody .prob-num").all_inner_texts()]
        sx = sorted(data["benh"], key=lambda d: -d["p"])
        pg.locator("#diseaseTableBody tr.disease-row").nth(2).click()
        pg.wait_for_timeout(500)
        lat = int(pg.locator("#sliceRange").input_value())
        mp = pg.evaluate("[...document.querySelectorAll('.plane-btn')].findIndex(b => b.classList.contains('active'))")
        tat = pg.evaluate("[...document.querySelectorAll('.plane-btn')].map(b => b.disabled)")
        cb = pg.locator("#warningContainer")
        kq[ten] = {"n_dong": len(pct), "giam_dan": pct == sorted(pct, reverse=True),
                   "khop_json": pct == [round(d["p"] * 100) for d in sx],
                   "bam_dung_lat": [mp, lat] == [sx[2]["lat_chinh"]["mat_phang"], sx[2]["lat_chinh"]["lat"] + 1],
                   "nut_tat": tat, "canh_bao": cb.inner_text().strip() if cb.is_visible() else ""}
        pg.locator("#diseaseTableBody tr.disease-row").nth(0).click()
        pg.wait_for_timeout(800)
        pg.screenshot(path=anh)
    b.close()
json.dump(kq, open(ra, "w"), ensure_ascii=False)
'''


def kiem_thu_web(ra_tai: Path, ra_thieu: Path) -> dict:
    """Kiem thu chuc nang web demo bang API that va giao dien that (ung voi CN1-CN5, PCN1-PCN3 cua bang yeu cau),
    chup hai anh: tai zip len, ca thieu mat phang. Ghi reports/pbl6/kiem_thu_web.json. Web khong chay thi doc lai
    file da do (khong co thi dung). Ca thieu mat phang: zip ca mau 4 bo series Axial, tao trong thu muc tam."""
    import glob
    import io
    import time
    import urllib.request
    import zipfile

    import numpy as np
    import pydicom
    from PIL import Image
    f_ = RA / "kiem_thu_web.json"
    goc = "http://127.0.0.1:8790"
    try:
        urllib.request.urlopen(goc + "/api/ca-mau", timeout=3)
    except OSError:
        if f_.exists() and ra_tai.exists() and ra_thieu.exists():
            print("  web demo khong chay - dung ket qua kiem thu cu", f_.name)
            return json.loads(f_.read_text(encoding="utf-8"))
        raise SystemExit("Web demo chua chay: uv run --extra demo python scripts/95_web_demo.py")
    tam = Path(tempfile.mkdtemp(prefix="pbl6_kiem_web_"))
    mau = REPO / "data" / "web_demo" / "ca_mau"
    so_tam = lambda: len(glob.glob("/tmp/rsna_demo_*"))

    def goi(*a):
        t0 = time.perf_counter()
        r = subprocess.run(["curl", "-s", "-m", "300", "-o", str(tam / "tra"), "-w", "%{http_code}", *a],
                           capture_output=True, text=True)
        chu = (tam / "tra").read_text(encoding="utf-8", errors="replace")
        try:
            chu = json.loads(chu)
        except ValueError:
            pass
        return int(r.stdout or 0), chu, round(time.perf_counter() - t0, 2)

    kq = {}
    c, ds, _ = goi(goc + "/api/ca-mau")
    kq["ds"] = {"http": c, "n_ca": len(ds)}
    c, b, t = goi("-X", "POST", goc + "/api/du-doan?mau=" + ds[0]["id"])
    kq["mau"] = {"http": c, "n_benh": len(b["benh"]), "co_nhan": sum(x["nhan_bac_si"] is not None for x in b["benh"]),
                 "giay": t, "chu_y": list(np.array(b["benh"][0]["chu_y"]).shape),
                 "lat_chinh_argmax": all(np.unravel_index(int(np.argmax(x["chu_y"])), np.array(x["chu_y"]).shape)
                                         == (x["lat_chinh"]["mat_phang"], x["lat_chinh"]["lat"]) for x in b["benh"]),
                 "n_jpeg": sum(len(m["lat"]) for m in b["mat_phang"])}
    c, b, _ = goi("-X", "POST", goc + "/api/du-doan?mau=khong_co")
    kq["sai_ma"] = {"http": c, "loi": b["loi"]}
    zip_du = mau / "ca_mau_2.zip"
    c, b, t = goi("-F", f"tep=@{zip_du}", goc + "/api/du-doan")
    kq["tai_len"] = {"http": c, "n_benh": len(b["benh"]), "canh_bao": b["canh_bao"], "giay": t,
                     "co_nhan": sum(x["nhan_bac_si"] is not None for x in b["benh"])}
    c, b, _ = goi("-X", "POST", "-F", "khac=1", goc + "/api/du-doan")
    kq["khong_file"] = {"http": c, "loi": b["loi"]}
    to = tam / "to.bin"
    with open(to, "wb") as fh:
        fh.truncate(401 * 2**20)
    c, b, _ = goi("-F", f"tep=@{to}", goc + "/api/du-doan")
    to.unlink()
    kq["qua_400mb"] = {"http": c, "loi": b["loi"]}
    (tam / "a.txt").write_text("khong phai DICOM\n")
    c, b, _ = goi("-F", f"tep=@{tam / 'a.txt'}", goc + "/api/du-doan")
    kq["khong_dicom"] = {"http": c, "loi": b["loi"]}
    (tam / "hong.zip").write_bytes(b"PK\x03\x04 khong phai zip that")
    truoc = so_tam()
    c, b, _ = goi("-F", f"tep=@{tam / 'hong.zip'}", goc + "/api/du-doan")
    sot = sorted(set(glob.glob("/tmp/rsna_demo_*")))
    kq["zip_hong"] = {"http": c, "thu_muc_tam_them": so_tam() - truoc, "truoc": truoc,
                      "rong": all(not any(Path(d, "goc").iterdir()) for d in sot)}
    for d in sot:   # thu muc rong do chinh lan kiem nay de lai
        shutil.rmtree(d, ignore_errors=True)
    zt = zipfile.ZipFile(mau / "ca_mau_4.zip")
    zip_thieu, bo = tam / "ca_thieu_axial.zip", 0
    with zipfile.ZipFile(zip_thieu, "w") as w:
        for m in zt.infolist():
            if m.is_dir():
                continue
            du = zt.read(m)
            h = np.array(pydicom.dcmread(io.BytesIO(du), stop_before_pixels=True, force=True).ImageOrientationPatient,
                         float)
            if int(np.argmax(np.abs(np.cross(h[:3], h[3:])))) == 2:   # phap tuyen theo truc z: Axial
                bo += 1
                continue
            w.writestr(m.filename, du)
    c, b, t = goi("-F", f"tep=@{zip_thieu}", goc + "/api/du-doan")
    kq["thieu"] = {"http": c, "lat_bo": bo, "canh_bao": b["canh_bao"], "co": [m["co"] for m in b["mat_phang"]],
                   "n_benh": len(b["benh"]), "chu_y_axial": float(sum(np.sum(x["chu_y"][2]) for x in b["benh"]))}
    # PCN1: cong nghe va thu muc tam
    ss = subprocess.run(["ss", "-ltn"], capture_output=True, text=True).stdout
    kq["nghe"] = sorted({l.split()[3] for l in ss.splitlines() if ":8790" in l})
    kq["tam_con"] = so_tam()
    # PCN2: xac suat tung mo hinh tren web so voi du doan luc cham tren dam may (day15, cung trong so)
    sys.path.insert(0, str(REPO / "src"))
    from rsna_knee.config import LABELS
    from rsna_knee.oof import gold_theo_fold, ma_thu_tu
    _, _, uid = gold_theo_fold()
    npz = np.load(REPO / "reports" / "day15_model_cuoi_du_doan.npz")
    if str(npz["uid_md5"]) != ma_thu_tu(uid):
        raise SystemExit("Thu tu ca trong day15_model_cuoi_du_doan.npz khac thu tu gold hien tai")
    so_mh = {f"{d['mo_hinh']}{'__nhan_tu_gan' if d['nhan'] == 'tu_gan' else ''}": d["so"]
             for d in json.loads((REPO / "reports" / "day15_model_cuoi.json").read_text())["danh_sach"]}
    uid_k = dict(enumerate((mau / "danh_sach.txt").read_text().split(), 1))
    lech = []
    for ca in ds:
        _, b, _ = goi("-X", "POST", goc + "/api/du-doan?mau=" + ca["id"])
        i = list(uid).index(uid_k[int(ca["id"][3:])])
        for x in b["benh"]:
            j = list(LABELS).index(x["ma"])
            lech += [abs(p - 1 / (1 + np.exp(-float(npz[f"model_{so_mh[ten]}"][i, j])))) for ten, p in
                     x["p_tung_model"].items()]
    kq["pcn2"] = {"n": len(lech), "n_ca": len(ds), "max": float(max(lech)), "tb": float(np.mean(lech))}
    # giao dien + anh chup
    vao = [["tai_len", str(zip_du), str(tam / "a1.png")], ["thieu", str(zip_thieu), str(tam / "a2.png")]]
    r = subprocess.run(["uv", "run", "-q", "--no-project", "--offline", "--with", "playwright", "python", "-c",
                        KICH_BAN_UI, json.dumps(vao), str(tam / "ui.json")], capture_output=True, text=True,
                       timeout=600, stdin=subprocess.DEVNULL, cwd=tam,   # ngoai repo, bo VIRTUAL_ENV cua repo
                       env={k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "UV_RUN_RECURSION_DEPTH")})
    if r.returncode != 0:
        raise SystemExit("Kich ban giao dien loi:\n" + r.stderr[-2000:])
    kq["ui"] = json.loads((tam / "ui.json").read_text())
    for (_, _, anh), ra_ in zip(vao, (ra_tai, ra_thieu)):   # cat vung ket qua (bo the gioi thieu va cot ca mau)
        im = Image.open(anh)
        im.crop((int(im.width * 0.27), int(im.height * 0.27), int(im.width * 0.955), im.height)).save(ra_)
    # kiem thu tu dong lien quan (ten test ghi trong bang)
    ten_test = ["tests/test_web_demo.py::test_doan_mat_phang_tu_huong_anh_va_uu_tien_nhay_dich",
                "tests/test_web_demo.py::test_thieu_mat_phang_thi_canh_bao_chu_khong_im_lang",
                "tests/test_cnn_25d.py::test_81_ca_khong_co_mat_phang_nao_khong_ra_nan",
                "tests/test_cnn_25d.py::test_81_mat_phang_bi_che_khong_anh_huong_du_doan"]
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *ten_test], capture_output=True,
                       text=True, cwd=REPO, stdin=subprocess.DEVNULL)
    tom = re.search(r"(\d+) passed", r.stdout)
    kq["pytest"] = {"ma_thoat": r.returncode, "dong": f"{tom.group(1) if tom else 0}/{len(ten_test)} đạt",
                    "test": ten_test}
    shutil.rmtree(tam, ignore_errors=True)
    f_.write_text(json.dumps(kq, ensure_ascii=False, indent=1), encoding="utf-8")
    return kq


def hinh_nham_lan(plt, NG, ra: Path):
    import numpy as np
    fig, axs = plt.subplots(1, 4, figsize=(6.6, 1.95))
    for a, k in zip(axs, BENH_NHAM_LAN):
        b = NG["benh"][k]
        M = np.array([[b["tn"], b["fp"]], [b["fn"], b["tp"]]])
        a.imshow(M, cmap="Blues", vmin=0, vmax=NG["n"])
        for i in range(2):
            for j in range(2):
                a.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=10,
                       color="white" if M[i, j] > NG["n"] * 0.55 else "#111")
        a.set_title(TEN_VI[k].split(" (")[0], fontsize=8.5)
        a.set_xticks([0, 1], ["Âm", "Dương"], fontsize=7.5), a.set_yticks([0, 1], ["Âm", "Dương"], fontsize=7.5)
        a.set_xlabel("Mô hình (≥ 0,5)", fontsize=7.5)
        a.spines[:].set_visible(False)
    axs[0].set_ylabel("Bác sĩ", fontsize=8)
    fig.tight_layout(w_pad=0.6)
    fig.savefig(ra), plt.close(fig)


def do_web() -> dict:
    """Thoi gian mot luot du doan tren web demo (RTX 4060): moi ca mau chay 3 lan, ghi
    reports/pbl6/do_web.json. Web khong chay thi doc lai file da do (khong co thi dung)."""
    import time
    import urllib.request
    f_ = RA / "do_web.json"
    goc = "http://127.0.0.1:8790"
    try:
        ca = json.loads(urllib.request.urlopen(goc + "/api/ca-mau", timeout=3).read())
    except OSError:
        if f_.exists():
            print("  web demo khong chay - dung so do cu", f_.name)
            return json.loads(f_.read_text(encoding="utf-8"))
        raise SystemExit("Web demo chua chay: uv run --extra demo python scripts/95_web_demo.py")
    ms, tong, tb = [], [], None
    for c in ca:
        for _ in range(3):
            t0 = time.perf_counter()
            kq = json.loads(urllib.request.urlopen(urllib.request.Request(
                f"{goc}/api/du-doan?mau={c['id']}", method="POST"), timeout=120).read())
            tong.append(time.perf_counter() - t0)
            ms.append(kq["ms"])
            tb = kq["thiet_bi"]
    import numpy as np
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                         text=True).stdout.strip()
    ra = {"n_ca": len(ca), "n_luot": len(ms), "thiet_bi": tb, "gpu": gpu, "n_model": len(kq["model"]),
          "ms_mo_hinh_trung_vi": float(np.median(ms)), "ms_mo_hinh_min": float(min(ms)), "ms_mo_hinh_max": float(max(ms)),
          "giay_ca_luot_trung_vi": float(np.median(tong)), "giay_ca_luot_max": float(max(tong))}
    f_.write_text(json.dumps(ra, ensure_ascii=False, indent=1), encoding="utf-8")
    return ra


def hinh_xu_ly_nhan(plt, D, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 2.7))
    ax.set_xlim(0, 10), ax.set_ylim(0, 4.2), ax.axis("off")
    so = lambda n: f"{n:,}".replace(",", ".")
    ve_hop(ax, 0.05, 1.5, 1.9, 1.2, f"Báo cáo\nchẩn đoán\n{so(D['du_lieu']['n_study'])} ca,\n9 ngôn ngữ", co=7.5)
    ve_hop(ax, 2.3, 1.5, 2.1, 1.2, "Chuẩn hoá chữ:\nchữ thường, gộp\nkhoảng trắng\n→ mã MD5", co=7.5)
    ve_hop(ax, 4.75, 2.7, 2.5, 1.35, "Từ điển luật:\ntừ khoá 9 ngôn ngữ,\nphủ định trong 60 ký tự\nđứng trước",
           mau="#f1f2f4", vien=XAM, co=7.5)
    ve_hop(ax, 4.75, 0.15, 2.5, 1.35, "LLM đọc báo cáo,\ncho điểm 0–100 mỗi\nbệnh (JSON); sai định\ndạng thì gửi lại",
           mau="#e8f6ef", vien=LUC, co=7.5)
    ve_hop(ax, 7.6, 2.7, 2.35, 1.35, "Nhãn cứng 1 / 0 /\n\"chưa rõ\" (ô chưa rõ\nbỏ khỏi hàm\nmất mát)",
           mau="#f1f2f4", vien=XAM, co=7.5)
    ve_hop(ax, 7.6, 0.15, 2.35, 1.35, "Chia 100 →\nnhãn mềm 0–1\ncho 12 bệnh\n(nhãn huấn luyện)",
           mau="#e8f6ef", vien=LUC, dam=True, co=7.5)
    mui_ten(ax, 1.95, 2.1, 2.3, 2.1)
    mui_ten(ax, 4.4, 2.1, 4.75, 3.35), mui_ten(ax, 4.4, 2.1, 4.75, 0.85)
    mui_ten(ax, 7.25, 3.37, 7.6, 3.37), mui_ten(ax, 7.25, 0.82, 7.6, 0.82)
    ax.text(3.35, 1.35, "mã trùng → phát hiện\nbáo cáo trùng\n(chặn rò rỉ)", ha="center", va="top", fontsize=7,
            style="italic", color="#555")
    fig.savefig(ra), plt.close(fig)


def hinh_chia_tap(plt, D, NK, ra: Path):
    fig, ax = plt.subplots(figsize=(6.4, 2.45))
    ax.set_xlim(0, 10), ax.set_ylim(0, 3.7), ax.axis("off")
    so = lambda n: f"{n:,}".replace(",", ".")
    du, r = D["du_lieu"], NK[0]
    ngoai = du["n_study"] - du["n_gold"]
    ve_hop(ax, 0.05, 1.3, 1.9, 1.1, f"Toàn bộ dữ liệu\n{so(du['n_study'])} ca", dam=True, co=8)
    ve_hop(ax, 2.5, 2.45, 2.6, 1.05, f"{du['n_gold']} ca có nhãn bác sĩ\nchỉ dùng để chấm (GĐ 2)",
           mau="#fdf1ea", vien=CAM, co=8)
    ve_hop(ax, 2.5, 0.25, 2.6, 1.05, f"{so(ngoai)} ca chỉ có báo cáo\n→ nhãn LLM", co=8)
    ve_hop(ax, 5.6, 1.45, 1.9, 0.85, f"Loại {r['n_bo_trung_bao_cao']} ca trùng\nbáo cáo với ca chấm",
           mau="#f1f2f4", vien=XAM, co=7.5)
    ve_hop(ax, 7.95, 1.05, 2.0, 0.85, f"Huấn luyện\n{so(r['n_train'])} ca", mau="#e8f6ef", vien=LUC, co=8)
    ve_hop(ax, 7.95, 0.05, 2.0, 0.85, f"Theo dõi (val)\n{r['n_val']} ca, {pt(r['cau_hinh']['VAL_FRAC'], 0)}",
           mau="#e8f6ef", vien=LUC, co=8)
    mui_ten(ax, 1.95, 1.85, 2.5, 2.95), mui_ten(ax, 1.95, 1.85, 2.5, 0.78)
    mui_ten(ax, 5.1, 0.78, 5.6, 1.85)
    mui_ten(ax, 7.5, 1.85, 7.95, 1.47), mui_ten(ax, 7.5, 1.85, 7.95, 0.47)
    ax.text(7.0, 3.0, "Chia theo ca, không theo series;\nkhông ca bác sĩ nào vào huấn luyện\n"
            f"Ca bị loại vì không đọc được ảnh: {r['n_bo_khong_anh']}", ha="center", va="center", fontsize=7.5,
            style="italic", color="#444")
    fig.savefig(ra), plt.close(fig)


def hinh_use_case(plt, ra: Path):
    from matplotlib.patches import Ellipse, Rectangle
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    ax.set_xlim(0, 10), ax.set_ylim(0, 6.4), ax.axis("off"), ax.set_aspect("equal")
    # tac nhan: nguoi que
    x0, y0 = 0.8, 3.1
    ax.add_patch(plt.Circle((x0, y0 + 0.85), 0.2, fill=False, lw=1.2))
    ax.plot([x0, x0], [y0 + 0.65, y0 + 0.05], color="#222", lw=1.2)
    ax.plot([x0 - 0.35, x0 + 0.35], [y0 + 0.45, y0 + 0.45], color="#222", lw=1.2)
    ax.plot([x0, x0 - 0.3], [y0 + 0.05, y0 - 0.45], color="#222", lw=1.2)
    ax.plot([x0, x0 + 0.3], [y0 + 0.05, y0 - 0.45], color="#222", lw=1.2)
    ax.text(x0, y0 - 0.75, "Người dùng\n(sinh viên,\ngiảng viên)", ha="center", va="top", fontsize=8)
    ax.add_patch(Rectangle((2.05, 0.1), 7.85, 6.2, fill=False, ec="#555", lw=1.0))
    ax.text(5.97, 5.98, "Web demo phát hiện bất thường đầu gối", ha="center", fontsize=8.5, fontweight="bold")
    R = 1.175   # nua truc ngang elip
    trai = {"ds": (3.45, 5.15, "Xem danh sách\nca mẫu"), "mau": (3.45, 3.95, "Dự đoán\nca mẫu"),
            "tai": (3.45, 2.6, "Tải lên ca\nDICOM (zip)"), "kq": (3.45, 1.0, "Xem 12 xác suất\n(và nhãn bác sĩ)")}
    phai = {"xl": (7.75, 4.65, "Đọc, chuẩn hoá ảnh,\nchạy 5 CNN"), "mp": (7.75, 3.35, "Suy mặt phẳng,\nseries nhạy dịch"),
            "cb": (7.75, 2.05, "Cảnh báo thiếu\nmặt phẳng"), "lat": (7.75, 0.75, "Xem lát cắt được\nchú ý theo bệnh")}
    for d_, mau, vien in ((trai, "#eef3fb", XANH), (phai, "#e8f6ef", LUC)):
        for x, y, chu in d_.values():
            ax.add_patch(Ellipse((x, y), 2 * R, 0.95, fc=mau, ec=vien, lw=1.1))
            ax.text(x, y, chu, ha="center", va="center", fontsize=7.5, linespacing=1.2)
    for x, y, _ in trai.values():
        ax.plot([x0 + 0.4, x - R], [y0 + 0.4, y], color="#333", lw=0.9)

    def quan_he(a, b, chu, ve_trai=False):
        (xa, ya, _), (xb, yb, _) = trai[a], phai[b]
        p_t, p_p = (xa + R, ya), (xb - R, yb)
        dau, cuoi = (p_p, p_t) if ve_trai else (p_t, p_p)
        ax.annotate("", xy=cuoi, xytext=dau, arrowprops=dict(arrowstyle="-|>", ls="--", color="#555", lw=0.9))
        ax.text((p_t[0] + p_p[0]) / 2, (p_t[1] + p_p[1]) / 2 + 0.12, chu, ha="center", va="bottom", fontsize=6.8,
                color="#444", rotation=0, bbox={"fc": "white", "ec": "none", "pad": 0.2})
    quan_he("mau", "xl", "«include»")
    quan_he("tai", "xl", "«include»")
    quan_he("tai", "mp", "«include»")
    quan_he("tai", "cb", "«extend»", ve_trai=True)
    quan_he("kq", "lat", "«extend»", ve_trai=True)
    fig.savefig(ra), plt.close(fig)


def ve_hinh(D) -> dict[str, Path]:
    HINH.mkdir(parents=True, exist_ok=True)
    plt = chuan_bi_matplotlib()
    h = {k: HINH / f"{k}.png" for k in ("tong_quan", "kien_truc", "hanh_trinh", "huan_luyen", "tung_benh", "web",
                                         "quy_trinh", "cau_truc", "eda_anh", "eda_bao_cao", "ty_le_nhan",
                                         "mri", "tien_xu_ly", "roc", "web_kien_truc", "web_tuan_tu",
                                         "phan_tich_ca", "xu_ly_nhan", "chia_tap", "nham_lan", "use_case",
                                         "web_tai_len", "web_thieu")}
    for cu in ("epoch.png",):   # hinh cua ban truoc, nay thay bang huan_luyen.png
        (HINH / cu).unlink(missing_ok=True)
    import numpy as np
    (HINH / "slide").mkdir(parents=True, exist_ok=True)
    T = thong_ke_du_lieu()
    T["cau_vi_du"] = json.loads(THONG_TIN.read_text(encoding="utf-8"))["vi_du_bao_cao"]
    M = nap_ca_mau()
    chup_web(h["web"])
    hinh_tong_quan(plt, D, h["tong_quan"])
    hinh_kien_truc(plt, h["kien_truc"])
    hinh_hanh_trinh(plt, D, h["hanh_trinh"])
    T["nk"] = nap_nhat_ky(D)
    hinh_huan_luyen(plt, T["nk"], h["huan_luyen"])
    T["nguong"] = do_nguong(D)
    hinh_nham_lan(plt, T["nguong"], h["nham_lan"])
    T["web"] = do_web()
    T["kw"] = kiem_thu_web(h["web_tai_len"], h["web_thieu"])
    T["kaggle"] = thoi_gian_kaggle(T["nk"])
    T["mau_web"] = ca_mau_web()
    T["dicom"] = the_dicom_mau()
    hinh_xu_ly_nhan(plt, D, h["xu_ly_nhan"])
    hinh_chia_tap(plt, D, T["nk"], h["chia_tap"])
    hinh_use_case(plt, h["use_case"])
    hinh_tung_benh(plt, D, h["tung_benh"])
    hinh_quy_trinh(plt, h["quy_trinh"])
    hinh_cau_truc(plt, D, h["cau_truc"])
    hinh_eda_anh(plt, T, h["eda_anh"])
    hinh_eda_bao_cao(plt, D, T, h["eda_bao_cao"])
    hinh_ty_le_nhan(plt, T, h["ty_le_nhan"])
    hinh_mri(plt, M, h["mri"])
    hinh_tien_xu_ly(plt, M, h["tien_xu_ly"])
    hinh_web_kien_truc(plt, h["web_kien_truc"])
    hinh_web_tuan_tu(plt, h["web_tuan_tu"])
    T["pt"] = phan_tich_ca()
    hinh_phan_tich_ca(plt, T["pt"], h["phan_tich_ca"])
    T["ktc_benh"] = ktc_tung_benh(D)
    auc_roc = hinh_roc(plt, D, h["roc"])
    g6 = D["cuoi"]["nhom"]["gop_6_cnn"]["auc"]
    if abs(auc_roc - g6) > 5e-4:
        raise SystemExit(f"ROC tinh lai {auc_roc:.4f} lech file ket qua {g6:.4f}")
    # ban cho slide: chu Arial (gan font slide), co lon hon
    with plt.rc_context({"font.family": "Arial", "savefig.transparent": True}):
        hinh_roc(plt, D, HINH / "slide" / "roc.png", k=1.55, co=(8.6, 6.4), gon=True)
    anh_slide(M, HINH / "slide")
    T.update(n_lat_mau={pl: M[pl]["n"] for pl in M})
    (HINH / "slide" / "thong_ke.json").write_text(json.dumps({
        k: v for k, v in T.items() if k not in ("rows", "day_lat", "lat", "so_tu", "pt", "ktc_benh", "nk", "nguong",
                                                "web", "kw", "kaggle", "mau_web", "dicom")} | {
        "lat_trung_vi": float(np.median(T["lat"])),
        "rows_min": int(T["rows"].min()), "rows_max": int(T["rows"].max()),
        "so_tu_trung_vi": float(np.median(T["so_tu"]))}, ensure_ascii=False, indent=1,
        default=lambda o: o.item()), encoding="utf-8")
    return h, T


# ============================================================ noi dung
def kiem_nguon(tep: str, doan: list[str]) -> None:
    """Gia tri tham so viet trong bai phai con dung trong ma nguon (khong co trong file ket qua)."""
    chu = (REPO / tep).read_text(encoding="utf-8")
    thieu = [d for d in doan if d not in chu]
    if thieu:
        raise SystemExit(f"{tep} khong con {thieu} - sua lai bang tham so trong bao cao")


def kiem_bo_cuc(K) -> None:
    """(1) Muc co muc con phai co doan mo dau (khong de tieu de tron); (2) moi hinh/bang duoc nhac trong bai
    TRUOC khi xuat hien, va moi hinh/bang deu duoc nhac."""
    for a, b in zip(K, K[1:]):
        if a[0] == "h2" and b[0] == "h3":
            raise SystemExit(f"Muc '{a[1]}' chi co tieu de, thieu doan mo dau truoc muc con")
        if a[0] in ("h1", "h2", "h3") and b[0] in ("h1", "dm"):
            raise SystemExit(f"Muc '{a[1]}' khong co noi dung")
    da_nhac = set()
    for k in K:
        chu = " ".join(k[1]) if k[0] == "ul" else (k[1] if k[0] == "p" else
              (k[2] if k[0] == "bang" else (k[4] if k[0] == "hinh" else "")))
        if k[0] in ("bang", "hinh"):
            loai = "b" if k[0] == "bang" else "h"
            if (loai, k[1]) not in da_nhac:
                raise SystemExit(f"{k[0]} '{k[1]}' xuat hien truoc khi duoc nhac trong bai")
        for loai, khoa in re.findall(r"\{([hb]):(\w+)\}", chu if isinstance(chu, str) else ""):
            da_nhac.add((loai, khoa))
        if k[0] == "bang":   # o trong bang cung co the nhac hinh/bang khac
            for hang in k[4]:
                for o in hang:
                    da_nhac.update(re.findall(r"\{([hb]):(\w+)\}", o))


# Danh muc tu viet tat (viet tat, tieng Anh day du, nghia tieng Viet); kiem_viet_tat bat moi muc phai co trong bai
VIET_TAT = [
    ("API", "Application Programming Interface", "Giao diện lập trình ứng dụng"),
    ("AUC", "Area Under the ROC Curve", "Diện tích dưới đường cong ROC"),
    ("BCE", "Binary Cross-Entropy", "Entropy chéo nhị phân (hàm mất mát)"),
    ("CNN", "Convolutional Neural Network", "Mạng nơ-ron tích chập"),
    ("CT", "Computed Tomography", "Chụp cắt lớp vi tính"),
    ("DICOM", "Digital Imaging and Communications in Medicine", "Chuẩn lưu trữ và trao đổi ảnh y khoa"),
    ("EMA", "Exponential Moving Average", "Trung bình trượt hàm mũ"),
    ("fp16", "16-bit floating point", "Số thực dấu phẩy động 16 bit"),
    ("FS", "Fat Suppression", "Xoá mỡ (chuỗi xung)"),
    ("GĐ", "–", "Giai đoạn (GĐ 1, GĐ 2)"),
    ("GPU", "Graphics Processing Unit", "Bộ xử lý đồ hoạ"),
    ("HOG", "Histogram of Oriented Gradients", "Biểu đồ hướng gradient"),
    ("HTML", "HyperText Markup Language", "Ngôn ngữ đánh dấu siêu văn bản"),
    ("HTTP", "HyperText Transfer Protocol", "Giao thức truyền siêu văn bản"),
    ("JPEG", "Joint Photographic Experts Group", "Định dạng ảnh nén JPEG"),
    ("JSON", "JavaScript Object Notation", "Định dạng dữ liệu dạng văn bản có cấu trúc"),
    ("KTC", "Confidence Interval (CI)", "Khoảng tin cậy"),
    ("LLM", "Large Language Model", "Mô hình ngôn ngữ lớn"),
    ("MD5", "Message-Digest Algorithm 5", "Hàm băm MD5"),
    ("MIL", "Multiple Instance Learning", "Học đa thể hiện"),
    ("MRI", "Magnetic Resonance Imaging", "Chụp cộng hưởng từ"),
    ("NaN", "Not a Number", "Giá trị số không xác định"),
    ("PD", "Proton Density", "Chuỗi xung đậm độ proton"),
    ("PR-AUC", "Area Under the Precision–Recall Curve", "Diện tích dưới đường cong precision – độ nhạy"),
    ("ROC", "Receiver Operating Characteristic", "Đường cong đặc trưng hoạt động của bộ thu"),
    ("RSNA", "Radiological Society of North America", "Hội Điện quang Bắc Mỹ"),
    ("STIR", "Short Tau Inversion Recovery", "Chuỗi xung đảo phục hồi thời gian ngắn (xoá mỡ)"),
    ("TP, FP, TN, FN", "True Positive, False Positive, True Negative, False Negative",
     "Dương tính thật, dương tính giả, âm tính thật, âm tính giả"),
    ("UID", "Unique Identifier", "Mã định danh duy nhất"),
    ("ViT", "Vision Transformer", "Mạng Transformer cho ảnh"),
    ("WORMS", "Whole-Organ Magnetic Resonance Imaging Score", "Thang điểm MRI toàn khớp gối"),
]


def kiem_viet_tat(K) -> None:
    """Moi tu trong danh muc viet tat phai xuat hien trong than bai (doan, danh sach, cong thuc, bang, chu thich)."""
    phan = []
    for k in K:
        if k[0] == "p":
            phan.append(k[1])
        elif k[0] == "ul":
            phan += k[1]
        elif k[0] == "ct":
            phan.append(k[1])
        elif k[0] == "hinh":
            phan.append(k[4])
        elif k[0] == "bang":
            phan += [k[2], *k[3], *(o for h in k[4] for o in h)]
    chu = "\n".join(phan)
    thieu = [v for v, _, _ in VIET_TAT for t in v.split(", ")
             if not re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", chu)]
    if thieu:
        raise SystemExit(f"Tu viet tat khai bao ma khong dung trong bai: {thieu}")


# So muc ghi tren hinh quy trinh (hinh ve truoc khi danh so) - noi_dung kiem lai voi so muc that
MUC_TREN_HINH = {"dulieu": "2.2", "tienxuly": "2.3", "huanluyen": "2.4", "kientruc": "2.1", "thucnghiem": "2.5",
                 "thiet_ke": "3", "he_thong": "4"}


def noi_dung(D, H, T) -> list:
    """Danh sach khoi: (loai, ...). Loai: h1 h2 h3 p ul ct hinh bang dm.
    Tieu de: ("h1", ten, khoa, co_so); so muc tu danh, trong bai viet {m:khoa}."""
    import numpy as np
    du = D["du_lieu"]
    n_khong = du["n_study"] - du["n_gold"]
    nhom = D["cuoi"]["nhom"]
    g6, g4, g2t, g2c = nhom["gop_6_cnn"], nhom["gop_4_cnn_cong_khai"], nhom["gop_2_cnn_tu_gan"], nhom["gop_2_cnn_cong_khai"]
    ss = D["cuoi"]["so_sanh"]
    llm = D["llm"]["nguon"]
    cn = D["cnn"]
    ce = D["chon_epoch"]
    nk = SO_NHAT_KY
    NK, NG, W = T["nk"], T["nguong"], T["web"]
    KG, MW, DC, KW = T["kaggle"], T["mau_web"], T["dicom"], T["kw"]
    ch = NK[0]["cau_hinh"]
    so = lambda n: f"{n:,}".replace(",", ".")
    ti_le_gold = f(100 * du["n_gold"] / du["n_study"], 2)
    duong = {r["nhan"]: r["n"] for r in du["nhan_duong"]}
    dino = {r["nhan"]: r["dino"] for r in cn["tung_nhan"]}
    cnn2 = {r["nhan"]: r["cnn"] for r in cn["tung_nhan"]}
    tm = {m["so"]: m for m in D["cuoi"]["tung_model"]}
    hk = D["llm"]["hai_bo_llm_ngoai_gold"]
    mp, hg, tt = T["mat_phang"], T["hang"], T["tu_truong"]
    tong_hang = sum(hg.values())
    lat, so_tu, kt = T["lat"], T["so_tu"], T["rows"]
    tu_tong = sum(tt.values())
    nn_ = {r["ma"]: r for r in du["ngon_ngu"]}
    vd = T["vi_du"]
    tb = D["cuoi"]["tung_benh"]

    K = []
    h1 = lambda t, k=None, so_=True: K.append(("h1", t, k, so_))
    h2 = lambda t, k=None: K.append(("h2", t, k))
    h3 = lambda t, k=None: K.append(("h3", t, k))
    p = lambda t: K.append(("p", t))
    ul = lambda *t: K.append(("ul", list(t)))
    ct = lambda t, so_: K.append(("ct", t, so_))      # cong thuc dong rieng, so (chuong.thu tu) can phai

    K.append(("dm", "ChuThichBang", "DANH MỤC BẢNG BIỂU"))
    K.append(("dm", "ChuThichHinh", "DANH MỤC HÌNH ẢNH"))
    K.append(("vt", "DANH MỤC TỪ VIẾT TẮT", VIET_TAT))

    # ================================================= MO DAU
    h1("MỞ ĐẦU", so_=False)
    h2("Tính cấp thiết của đề tài")
    p("Chụp cộng hưởng từ (Magnetic Resonance Imaging, MRI) là phương tiện chính để đánh giá tổn thương mô mềm ở "
      "khớp gối như dây chằng, sụn chêm và sụn khớp. Một ca chụp gồm nhiều chuỗi ảnh (series) ở ba mặt phẳng, mỗi "
      "series vài chục lát cắt, nên việc đọc ảnh tốn nhiều thời gian của bác sĩ chẩn đoán hình ảnh. Các nghiên cứu "
      "như MRNet {r:mrnet} đã cho thấy mạng học sâu có thể phát hiện bất thường, rách dây chằng chéo trước và rách "
      "sụn chêm trên MRI gối khi được huấn luyện trên 1.370 ca có nhãn đầy đủ.")
    p(f"Trong thực tế, nhãn do bác sĩ gán cho từng ca rất đắt, còn báo cáo chẩn đoán viết tự do thì ca nào cũng có. "
      f"Bộ dữ liệu của đồ án phản ánh đúng tình huống này: chỉ {du['n_gold']} trên {so(du['n_study'])} ca "
      f"({ti_le_gold}%) có nhãn bác sĩ, các ca còn lại chỉ kèm báo cáo viết bằng 9 ngôn ngữ. Tận dụng được phần "
      "báo cáo này để huấn luyện mô hình là điều kiện để dùng học sâu trên những bộ dữ liệu y khoa tương tự.")
    h2("Mục tiêu của đề tài")
    p("Mục tiêu của đồ án là xây dựng trọn vẹn quy trình từ file DICOM thô tới 12 xác suất bệnh, tự viết toàn bộ mã "
      "và chỉ dùng trọng số tiền huấn luyện công khai (ImageNet, DINOv2), không dùng mô hình người khác đã huấn luyện "
      "cho bài toán này; đạt macro AUC cao nhất có thể trên tập có nhãn bác sĩ với cách đo trung thực; và có một web "
      "demo để minh hoạ mô hình trên ca thật.")
    h2("Đối tượng và phạm vi của đề tài")
    p("Đối tượng nghiên cứu là ảnh MRI khớp gối (ba mặt phẳng, định dạng DICOM) cùng báo cáo chẩn đoán đi kèm, các "
      "phương pháp rút nhãn yếu từ báo cáo, và các mô hình học sâu phân loại đa nhãn trên ảnh ba chiều.")
    p(f"Phạm vi: hệ thống là sản phẩm học tập ở mức chứng minh ý tưởng, không phải công cụ chẩn đoán lâm sàng. Kết quả "
      f"được đánh giá trên {du['n_gold']} ca có nhãn bác sĩ của bộ dữ liệu. Web demo chỉ chạy trên máy cục bộ; dữ "
      "liệu gốc không được phát tán lại.")
    h2("Nội dung thực hiện")
    ul("Tìm hiểu cơ sở lý thuyết: ảnh MRI gối, mạng tích chập và Vision Transformer, học đa thể hiện, học với nhãn "
       "yếu và các thước đo đánh giá.",
       "Thu thập và phân tích dữ liệu ảnh, báo cáo và nhãn; tiền xử lý ảnh và rút nhãn yếu từ báo cáo.",
       "Huấn luyện mô hình qua hai giai đoạn (DINOv2 đóng băng, rồi CNN 2.5D), đánh giá bằng macro AUC kèm khoảng "
       "tin cậy bootstrap.",
       "Phân tích, thiết kế và xây dựng web demo chạy cục bộ; viết kiểm thử tự động cho các bước dễ sai.")
    h2("Cấu trúc báo cáo")
    p("Ngoài phần mở đầu và kết luận, báo cáo gồm bốn chương. Chương {m:ly_thuyet} trình bày cơ sở lý thuyết và các "
      "nghiên cứu liên quan. Chương {m:phuong_phap} đề xuất phương pháp: kiến trúc mô hình, dữ liệu, tiền xử lý, "
      "huấn luyện và các kết quả thực nghiệm. Chương {m:thiet_ke} phân tích và thiết kế web demo. Chương "
      "{m:he_thong} giới thiệu môi trường, công cụ, giao diện và kiểm thử của hệ thống.")

    # ================================================= CHUONG 1
    h1("CƠ SỞ LÝ THUYẾT", "ly_thuyet")
    h2("Giới thiệu về đề tài", "gioithieu")
    p(f"Đồ án sử dụng bộ dữ liệu MRI khớp gối do Hội Điện quang Bắc Mỹ (Radiological Society of North America, "
      f"RSNA) công bố {{r:rsna}}. Đầu vào là một ca MRI gối, trung bình {f(du['series_moi_study'], 2)} series mỗi "
      f"ca; toàn bộ tập dữ liệu gồm {so(du['n_study'])} ca, {so(du['n_series'])} series, khoảng "
      f"{nk['dung_luong_gb']} GB file DICOM (mục {{m:dulieu}}). Đầu ra là 12 xác suất, mỗi xác suất ứng với một bất "
      "thường trong {b:benh} (phần sau gọi ngắn là \"bệnh\"). Đây là bài toán đa nhãn: một ca có thể mắc nhiều bệnh "
      "cùng lúc. Thước đo là trung bình AUC của 12 nhãn (macro AUC, mục {m:danhgia}).")
    rows = [[TEN_VI[k].split(" (")[0], k, str(duong[k])] for k in TEN_VI]
    K.append(("bang", "benh", f"12 bất thường cần dự đoán và số ca dương tính trong {du['n_gold']} ca có nhãn bác sĩ",
              ["Bất thường", "Tên trong dữ liệu", "Số ca dương tính"], rows, [7.0, 4.5, 4.0]))
    p("Bài toán có bốn khó khăn chính:")
    ul(f"**Nhãn rất hiếm.** Chỉ {du['n_gold']} trên {so(du['n_study'])} ca ({ti_le_gold}%) có nhãn do bác sĩ gán. "
       f"{so(n_khong)} ca còn lại không có nhãn bác sĩ, chỉ có báo cáo chẩn đoán viết tự do bằng 9 ngôn ngữ. Muốn "
       "dùng được phần dữ liệu này phải rút nhãn từ văn bản.",
       f"**Dữ liệu ảnh lớn và không đồng nhất.** Mỗi ca có số series, chuỗi xung, số lát và độ phân giải khác nhau, "
       f"đến từ máy của {len(T['hang'])} hãng với từ trường từ 1,0 đến 3,0 T (mục {{m:ptanh}}).",
       f"**Tập chấm rất nhỏ.** {du['n_gold']} ca có nhãn bác sĩ là thước đo duy nhất (phần sau gọi là tập chấm), nên "
       "khoảng tin cậy rộng và rất dễ vô tình chọn mô hình theo đúng tập dùng để chấm, làm điểm số lạc quan.",
       "**Tài nguyên tính toán giới hạn.** Nhóm chỉ có một laptop RTX 4060 8 GB và GPU đám mây miễn phí "
       "(2 × T4 16 GB, tối đa 12 giờ mỗi lần chạy).")

    h2("Ảnh MRI khớp gối và định dạng DICOM", "mri")
    p("Ảnh y khoa được lưu và trao đổi theo chuẩn DICOM (Digital Imaging and Communications in Medicine) {r:dicom}. "
      "Mỗi file DICOM chứa một lát cắt cùng phần header ghi thông số chụp: hãng máy, cường độ từ trường, kích thước "
      "ảnh, độ dày lát, hướng của lát trong không gian và số thứ tự lát (InstanceNumber). Một series là tập các lát "
      "chụp liên tiếp với cùng một chuỗi xung và cùng một mặt phẳng.")
    p("MRI gối thường được chụp ở ba mặt phẳng. Sagittal là mặt cắt đứng dọc, thấy rõ dây chằng chéo và sụn chêm; "
      "Coronal là mặt cắt đứng ngang, thấy dây chằng bên và hai khoang khớp trong, ngoài; Axial là mặt cắt nằm "
      "ngang, thấy rõ khớp bánh chè – đùi. Mỗi mặt phẳng lại có nhiều chuỗi xung. Chuỗi T1 cho giải phẫu rõ, còn "
      "các chuỗi nhạy dịch (fluid-sensitive) như PD hoặc T2 xoá mỡ làm dịch và phù tuỷ xương sáng lên, nên hay được "
      "dùng để tìm tràn dịch, dập xương và vết rách.")
    p("Khi đánh giá MRI gối có hệ thống, bác sĩ chấm theo từng cấu trúc của khớp. Thang WORMS {r:worms} là một ví dụ: "
      "nó gồm 14 đặc điểm, trong đó có sụn khớp, bất thường tuỷ xương dưới sụn, sụn chêm trong và ngoài, dây chằng "
      "chéo trước, chéo sau, dây chằng bên, viêm màng hoạt dịch và tràn dịch, cùng các nang quanh khớp. Mười hai "
      "bệnh của đồ án thuộc đúng các nhóm cấu trúc này.")
    p("Khác với ảnh CT có thang Hounsfield cố định, giá trị điểm ảnh MRI không có thang chuẩn: cùng một mô có thể "
      "cho cường độ khác nhau giữa các máy, các chuỗi xung, thậm chí giữa các lần chụp {r:nyul}. Vì vậy ảnh phải "
      "được chuẩn hoá cường độ trước khi đưa vào mô hình (mục {m:xlanh}).")

    h2("Mạng tích chập, Vision Transformer và học chuyển giao", "cnn")
    p("Mạng nơ-ron tích chập (Convolutional Neural Network, CNN) trích đặc trưng ảnh bằng các bộ lọc trượt trên ảnh, "
      "lớp sau ghép đặc trưng của lớp trước thành các mẫu phức tạp hơn. Khi dữ liệu có nhãn ít, cách phổ biến là học "
      "chuyển giao (transfer learning): khởi tạo mạng bằng trọng số đã huấn luyện trên bộ ảnh tự nhiên lớn ImageNet "
      "{r:imagenet} rồi huấn luyện tiếp trên dữ liệu của bài toán. EfficientNet {r:effnet} mở rộng đồng thời độ sâu, "
      "độ rộng và độ phân giải của mạng theo một hệ số chung; EfficientNetV2 {r:effv2} cải tiến tiếp để huấn luyện "
      "nhanh hơn. Đồ án dùng hai họ mạng này ở giai đoạn 2.")
    p("Vision Transformer (ViT) {r:vit} chia ảnh thành các mảnh vuông nhỏ (patch), biến mỗi mảnh thành một vector "
      "rồi cho các vector trao đổi thông tin bằng cơ chế tự chú ý (self-attention). DINOv2 {r:dinov2} là họ ViT học "
      "tự giám sát (self-supervised) trên khoảng 142 triệu ảnh, không cần nhãn, và cho đặc trưng dùng được cho nhiều "
      "tác vụ mà không phải huấn luyện lại. Giai đoạn 1 của đồ án dùng DINOv2 làm bộ trích đặc trưng đóng băng.")
    p("Ảnh MRI là khối ba chiều, nhưng CNN 3D tốn bộ nhớ hơn nhiều so với CNN 2D. Biểu diễn 2.5D là cách trung gian: "
      "đưa một phần thông tin ba chiều vào mạng 2D. Roth và cộng sự {r:roth} lấy ba lát cắt trực giao quanh một điểm "
      "nghi ngờ trên CT làm ba kênh của một ảnh để phát hiện hạch bạch huyết. Đồ án dùng một biến thể khác: ba lát "
      "liền kề trong cùng một mặt phẳng làm ba kênh (mục {m:gd2}).")
    p("Khi dữ liệu ít, mạng dễ quá khớp (overfitting), tức học thuộc tập huấn luyện mà dự đoán kém trên ca mới. Tăng "
      "cường dữ liệu (data augmentation) tạo thêm biến thể của ảnh huấn luyện bằng các phép biến đổi hình học và "
      "biến đổi cường độ {r:shorten}; phép biến đổi phải giữ nguyên nhãn, nên không phải phép nào cũng dùng được "
      "cho ảnh y khoa (mục {m:tangcuong}).")

    h2("Học đa thể hiện và attention pooling", "mil")
    p("Trong học đa thể hiện (Multiple Instance Learning, MIL), mỗi mẫu là một túi (bag) gồm nhiều thể hiện "
      "(instance), và nhãn chỉ có ở mức túi. Bài toán được Dietterich và cộng sự đặt ra khi dự đoán hoạt tính của "
      "phân tử có nhiều hình dạng {r:dietterich}: túi dương tính nếu ít nhất một thể hiện dương tính. Một ca MRI "
      "đúng là một túi như vậy: ca có nhãn bệnh, nhưng tổn thương thường chỉ thấy trên vài lát.")
    p("Ilse và cộng sự {r:ilse} đề xuất gom chú ý (attention pooling): mạng học một trọng số cho từng thể hiện, rồi "
      "lấy tổng có trọng số của các vector thể hiện làm vector đại diện cho cả túi. Với các vector thể hiện h₁, …, "
      "h_K, trọng số và vector túi là:")
    ct("aₖ = exp( wᵀ tanh(V hₖ) ) / Σⱼ exp( wᵀ tanh(V hⱼ) ),    z = Σₖ aₖ hₖ", "1.1")
    p("trong đó V và w là tham số học được. Trọng số aₖ còn cho biết thể hiện nào đóng góp nhiều vào kết luận, nên "
      "dùng được để chỉ ra lát cắt mô hình dựa vào. Đồ án mở rộng công thức này để mỗi bệnh có trọng số riêng (mục "
      "{m:gd2}).")

    h2("Học với nhãn yếu và nhãn nhiễu", "nhanyeu")
    p("Học với nhãn yếu (weak supervision) là dùng nhãn được sinh tự động, có nhiễu nhưng rẻ, thay cho nhãn do "
      "chuyên gia gán {r:snorkel}. Nguồn nhãn yếu có thể là luật viết tay, từ điển từ khoá hoặc một mô hình khác. "
      "Nhãn sinh tự động luôn có sai, và mạng sâu đủ lớn có thể học thuộc cả nhãn sai, làm giảm khả năng tổng quát "
      "hoá {r:nhieu}. Vì vậy chất lượng nhãn yếu phải được đo trên một tập có nhãn chuyên gia trước khi dùng.")
    p("Với dữ liệu y khoa, nguồn nhãn yếu tự nhiên nhất là báo cáo chẩn đoán đi kèm mỗi ca. Có hai cách rút nhãn: "
      "dùng luật và từ điển từ khoá, có xử lý câu phủ định; hoặc dùng mô hình ngôn ngữ đọc báo cáo và trả về nhãn. "
      "Mô hình ngôn ngữ lớn (Large Language Model, LLM) như Gemini {r:gemini} hiểu được nhiều ngôn ngữ và cách diễn "
      "đạt phủ định mà không cần viết luật cho từng trường hợp. Đồ án thử cả hai cách (mục {m:xlchu}).")

    h2("Đánh giá mô hình phân loại", "danhgia")
    p("Mục này trình bày các thước đo dùng ở mục {m:thucnghiem}: AUC cho khả năng xếp hạng, độ nhạy và độ đặc hiệu "
      "cho một ngưỡng cụ thể, khoảng tin cậy cho độ bất định do tập chấm nhỏ, và các lỗi đo cần tránh.")
    h3("AUC và macro AUC")
    p("Với một bệnh, đường cong ROC (Receiver Operating Characteristic) vẽ tỷ lệ dương tính thật theo tỷ lệ dương "
      "tính giả khi ngưỡng quyết định chạy từ cao xuống thấp {r:fawcett}. AUC là diện tích dưới đường cong, bằng xác "
      "suất một ca dương tính ngẫu nhiên được mô hình xếp điểm cao hơn một ca âm tính ngẫu nhiên {r:hanley}; 0,5 là "
      "đoán mò, 1,0 là xếp hạng hoàn hảo. Macro AUC là trung bình AUC của 12 bệnh. AUC không phụ thuộc ngưỡng và không "
      "đổi khi tỷ lệ bệnh thay đổi, trong khi độ chính xác (accuracy) của một mô hình luôn đoán \"không bệnh\" đã khá "
      "cao chỉ vì đa số ô là âm tính.")
    h3("Độ nhạy, độ đặc hiệu và ma trận nhầm lẫn")
    p("Khi cần quyết định có hay không có bệnh, ta chọn một ngưỡng t và coi ca có xác suất p ≥ t là dương tính. So với "
      "nhãn bác sĩ, mỗi ca rơi vào một trong bốn ô của ma trận nhầm lẫn (confusion matrix): dương tính thật (TP), âm "
      "tính giả (FN), âm tính thật (TN), dương tính giả (FP). Từ đó {r:fawcett}:")
    ct("Độ nhạy = TP / (TP + FN),    Độ đặc hiệu = TN / (TN + FP)", "1.2")
    p("Độ nhạy là tỷ lệ ca bệnh được phát hiện, độ đặc hiệu là tỷ lệ ca lành được báo đúng là lành. Hai đại lượng "
      "này phụ thuộc ngưỡng, và chỉ có ý nghĩa khi xác suất của mô hình đã được hiệu chỉnh (calibration), tức xác "
      "suất 0,7 ứng với khoảng 70% số ca thật sự mắc bệnh. Mạng nơ-ron hiện đại thường không được hiệu chỉnh tốt, "
      "hay quá tự tin {r:guo}.")
    h3("Khoảng tin cậy bootstrap")
    p(f"Với {du['n_gold']} ca, một con số AUC đơn lẻ dao động nhiều. Vì vậy các kết quả chính được báo cáo kèm khoảng "
      "tin cậy (KTC) 95% tính bằng bootstrap {r:efron}: lấy mẫu lại có hoàn lại 58 ca (1.000 lần ở giai đoạn 1, 2.000 lần ở giai đoạn 2), tính "
      "macro AUC mỗi lần, lấy phân vị 2,5% và 97,5%; mẫu nào làm một bệnh mất hết ca dương hoặc ca âm thì bị lấy lại. "
      "Khi so hai mô hình, dùng bootstrap bắt cặp: cùng một mẫu ca cho cả hai, tính hiệu số. Nếu khoảng tin cậy của "
      "hiệu số không chứa 0 thì chênh lệch được coi là có thật.")
    h3("Rò rỉ dữ liệu và chọn mô hình trên tập chấm")
    p("Rò rỉ dữ liệu (data leakage) là khi mô hình được tiếp cận thông tin về đáp án mà lúc dùng thật sẽ không có "
      "{r:kaufman}, ví dụ cùng một bệnh nhân nằm ở cả tập huấn luyện lẫn tập dùng để chấm. Một dạng rò rỉ khó thấy hơn là "
      "chọn mô hình, chọn epoch hay chọn cách gộp theo điểm trên chính tập dùng để báo cáo. Varoquaux và Cheplygina "
      "{r:varoquaux} chỉ ra rằng trong ảnh y khoa, tập chấm nhỏ cộng với việc chọn mô hình theo chính tập chấm là nguồn "
      "phổ biến của kết quả lạc quan. Đồ án gặp đúng lỗi này ở giai đoạn 1 (mục {m:hanhtrinh}).")

    h2("Các nghiên cứu liên quan", "lienquan")
    p("Hai bộ dữ liệu MRI gối công khai được dùng nhiều nhất là KneeMRI và MRNet. KneeMRI {r:kneemri} gồm 917 chuỗi "
      "ảnh Sagittal từ một bệnh viện ở Croatia, chỉ gán nhãn tổn thương dây chằng chéo trước; nhóm tác giả dùng đặc "
      "trưng HOG trên vùng quan tâm khoanh tay và máy vector hỗ trợ, đạt AUC 0,894 cho việc phát hiện tổn thương. "
      "MRNet {r:mrnet} gồm 1.370 ca có đủ ba mặt phẳng, nhãn cho ba câu hỏi (bất thường, rách dây chằng chéo trước, "
      "rách sụn chêm); mỗi mặt phẳng đi qua một CNN 2D tiền huấn luyện trên ImageNet, đặc trưng các lát được gộp "
      "bằng max pooling rồi kết hợp ba mặt phẳng bằng hồi quy logistic. ELNet {r:elnet} thiết kế một CNN nhỏ dưới "
      "1 MB, huấn luyện từ đầu trên cả hai bộ dữ liệu này, và cho thấy mô hình vẫn khoanh được vị trí tổn thương dù "
      "khi huấn luyện không có nhãn vị trí.")
    p("Một số nghiên cứu khác tập trung vào từng cấu trúc của khớp. Liu và cộng sự {r:liu2018} kết hợp CNN phân đoạn "
      "và CNN phân loại để phát hiện tổn thương sụn trên ảnh T2 xoá mỡ của 175 bệnh nhân, đạt AUC 0,917. Pedoia và "
      "cộng sự {r:pedoia} dùng U-Net 2D để phân đoạn sụn và sụn chêm, rồi CNN 3D để phát hiện và phân độ tổn thương "
      "trên 1.478 ca MRI 3 T, với độ nhạy 89,8% và độ đặc hiệu 82,0% cho tổn thương sụn chêm. Các công trình này "
      "cần nhãn chuyên gia chi tiết cho từng ca.")
    p("Các công trình trên đều có nhãn đầy đủ cho mọi ca và chỉ dự đoán một đến vài nhãn. Bài toán của đồ án khác ở "
      f"hai điểm: 12 nhãn cùng lúc, và chỉ {ti_le_gold.replace('.', ',')}% số ca có nhãn bác sĩ. Hướng gần nhất với "
      "điểm thứ hai đến từ ảnh X-quang ngực. ChestX-ray8 {r:chestxray8} rút 8 nhãn bệnh từ báo cáo chẩn đoán bằng xử lý "
      "ngôn ngữ tự nhiên cho hơn 100.000 ảnh rồi huấn luyện mô hình trên các nhãn này; CheXpert {r:chexpert} dùng bộ "
      "gán nhãn dựa trên luật, có xử lý câu phủ định và câu không chắc chắn, cho 14 nhãn; CheXbert {r:chexbert} thay "
      "bộ luật bằng mô hình ngôn ngữ BERT {r:bert}, học từ nhãn của bộ luật rồi tinh chỉnh trên một ít nhãn chuyên "
      "gia, và vượt bộ luật. Gần đây, mô hình ngôn ngữ lớn như GPT-4 được thử chuyển báo cáo tự do ở nhiều ngôn ngữ "
      "thành dữ liệu có cấu trúc {r:gpt4bc}. Đồ án đi theo đúng chuỗi này: từ điển luật trước, LLM sau (mục "
      "{m:xlchu}), và áp dụng cho báo cáo MRI gối viết bằng 9 ngôn ngữ.")

    # ================================================= CHUONG 2
    h1("ĐỀ XUẤT PHƯƠNG PHÁP", "phuong_phap")
    h2("Kiến trúc của mô hình đề xuất", "kientruc")
    p("Mô hình được phát triển qua hai giai đoạn dùng chung một cách gom lát (attention riêng từng bệnh) nhưng khác "
      "bộ trích đặc trưng. Mục này trình bày quy trình chung, kiến trúc từng giai đoạn và cách gộp các mô hình.")
    h3("Tổng quan và quy trình thực hiện", "tongquan")
    p("Đồ án đi theo tám bước, từ thu thập dữ liệu tới triển khai ({h:quytrinh}). Hai bước đầu tìm hiểu dữ liệu "
      "trước khi chọn mô hình: các đặc điểm đo được ở đây quyết định cách tiền xử lý, cách rút nhãn và cách đánh giá "
      "ở các mục sau. Bước 6 kiểm tra lại chính cách đo của nhóm và dẫn tới thay đổi lớn nhất về phương pháp (mục "
      "{m:hanhtrinh}). Màu xanh lá đánh dấu hai bước của mô hình cuối.")
    K.append(("hinh", "quytrinh", H["quy_trinh"], 15.5, "Quy trình thực hiện đồ án từ dữ liệu thô tới web demo"))
    p("Giải pháp gồm hai nhánh gặp nhau ở bước huấn luyện ({h:tongquan}). Nhánh nhãn biến báo cáo chẩn đoán của "
      f"{so(n_khong)} ca thành nhãn mềm cho 12 bệnh. Nhánh ảnh đọc DICOM, chọn series và chuẩn hoá thành khối ảnh cố "
      f"định cho mỗi ca. Mô hình được phát triển qua hai giai đoạn. Ở giai đoạn 1, {du['n_gold']} ca có nhãn bác sĩ được "
      "chia 5 fold để kiểm định chéo; ở giai đoạn 2, chúng được giữ riêng hoàn toàn, chỉ dùng để chấm.")
    K.append(("hinh", "tongquan", H["tong_quan"], 13.5, "Sơ đồ tổng quan hệ thống"))
    h3("Giai đoạn 1: DINOv2 đóng băng", "gd1")
    p("Ở giai đoạn 1, DINOv2 được giữ đóng băng: mỗi lát MRI đi qua mạng một lần để thành một vector đặc trưng "
      "(384 chiều với ViT-S/14). Phần huấn luyện chỉ là các \"head\" nhỏ phía sau, gom vector của các lát bằng "
      "attention riêng cho từng bệnh (mục {m:mil}), nên toàn bộ vòng thí nghiệm chạy được trên laptop 8 GB. Năm head "
      "được huấn luyện: ba head chỉ nhìn một mặt phẳng, hai head nhìn cả ba mặt phẳng với hai cỡ backbone. Kết quả "
      "của năm head được gộp theo hạng (mục {m:gop}).")
    h3("Giai đoạn 2: CNN 2.5D với attention riêng từng bệnh", "gd2")
    p("Đặc trưng của DINOv2 học từ ảnh thường nên không nhạy với tổn thương nhỏ trên MRI; giai đoạn 1 dừng ở mức "
      f"AUC khoảng {f(D['seed']['gop'], 2)}. Giai đoạn 2 huấn luyện toàn bộ mạng tích chập trên chính ảnh MRI "
      "({h:kientruc}). Backbone là EfficientNet-B3 và EfficientNetV2-B2, khởi tạo từ trọng số ImageNet qua thư viện "
      "timm {r:timm}.")
    K.append(("hinh", "kientruc", H["kien_truc"], 14.5, "Kiến trúc CNN 2.5D với attention riêng từng bệnh"))
    p("Gọi một ca có K cửa sổ (khi huấn luyện K = 3 × 8 = 24, khi suy luận mỗi lát làm tâm một cửa sổ nên "
      "K = 3 × 24 = 72). Cửa sổ thứ k là ảnh ba kênh xₖ ∈ ℝ³ˣ²⁵⁶ˣ²⁵⁶ ghép từ ba lát liền kề, thuộc mặt phẳng p(k). "
      "Backbone E biến nó thành một vector, cộng thêm vector nhúng học được của mặt phẳng rồi chuẩn hoá:")
    ct("fₖ = LayerNorm( E(xₖ) + e_p(k) ),   fₖ ∈ ℝᵈ", "2.1")
    p("với d = 1.536 (EfficientNet-B3) hoặc 1.408 (EfficientNetV2-B2). Một mạng nhỏ hai lớp cho điểm chú ý của mọi "
      "bệnh cùng lúc, rồi softmax được lấy theo chiều cửa sổ, riêng cho từng bệnh l:")
    ct("sₖ = U · tanh( W fₖ + b ) + c,   sₖ ∈ ℝ¹²,   W ∈ ℝ²⁵⁶ˣᵈ", "2.2")
    ct("aₖ,ₗ = exp(sₖ,ₗ) / Σⱼ exp(sⱼ,ₗ)", "2.3")
    ct("gₗ = Σₖ aₖ,ₗ · fₖ,    zₗ = wₗ · gₗ + bₗ,    pₗ = σ(zₗ)", "2.4")
    p("Cửa sổ của mặt phẳng bị thiếu nhận điểm −∞ trước softmax nên có trọng số 0. Điểm khác với công thức (1.1) "
      "là mỗi bệnh có một cột trọng số aₖ,ₗ và một vector gₗ riêng; logit zₗ của bệnh l chỉ phụ thuộc gₗ, nên lát "
      "quan trọng của bệnh phổ biến không lấn lát quan trọng của bệnh hiếm. Hàm mất mát là binary cross-entropy (BCE) trên "
      "nhãn mềm yₗ ∈ [0, 1] (nhãn LLM chia 100), lấy trung bình trên 12 bệnh:")
    ct("ℒ = −(1/12) Σₗ [ yₗ log pₗ + (1 − yₗ) log(1 − pₗ) ]", "2.5")
    p("Trọng số aₖ,ₗ còn cho biết cửa sổ nào được dùng để kết luận bệnh nào; web demo và mục {m:phantich} dùng nó "
      "để chỉ ra lát cắt mô hình chú ý.")
    h3("Gộp mô hình và chốt trước khi chấm", "gop")
    p("Gộp nhiều mạng huấn luyện độc lập (khác khởi tạo, khác thứ tự dữ liệu) thường cho dự đoán tốt và ổn định hơn "
      "từng mạng riêng {r:ensemble}. Các mô hình huấn luyện riêng nên thang xác suất không cùng gốc; lấy trung bình "
      "xác suất sẽ để mô hình \"tự tin\" hơn lấn át. Vì AUC chỉ quan tâm thứ hạng, nhóm gộp theo hạng: với từng "
      "bệnh, xếp hạng các ca theo xác suất của từng mô hình rồi lấy trung bình hạng, trọng số bằng nhau. Cách này "
      "cần cả một tập ca nên chỉ dùng khi chấm; web demo nhận từng ca nên lấy trung bình xác suất (mục {m:luong}).")
    p("Giai đoạn 1 cho thấy (mục {m:hanhtrinh}) con số sẽ lạc quan nếu các lựa chọn được quyết định dựa trên điểm "
      "của chính tập chấm. Vì vậy ở giai đoạn 2, số epoch, cách gộp và danh sách mô hình cuối đều được ghi vào file "
      "và commit lên GitHub trước khi có kết quả; điểm được báo cáo đúng như số đo, kể cả khi thấp hơn mong đợi.")

    # ------------------------------------------------ 2.2 du lieu
    h2("Giới thiệu về dữ liệu huấn luyện", "dulieu")
    p("Mục này mô tả nguồn và cấu trúc dữ liệu, cách thu thập, rồi phân tích lần lượt ảnh, báo cáo và nhãn. Các đặc "
      "điểm đo được ở đây quyết định cách tiền xử lý ở mục {m:tienxuly}.")
    h3("Nguồn và cấu trúc dữ liệu", "nguon")
    p(f"Bộ dữ liệu gồm ảnh MRI khớp gối và báo cáo chẩn đoán đi kèm của {so(du['n_study'])} ca chụp. Dữ liệu đã được "
      "ẩn danh trước khi công bố: mã ca và mã series là chuỗi UID sinh lại, ngày tháng trong báo cáo được thay bằng "
      "chuỗi [DATE], và tên series của một số ca được thay bằng chuỗi giả. Dữ liệu gồm ba phần ({h:cautruc}):")
    K.append(("hinh", "cautruc", H["cau_truc"], 14.5, "Cấu trúc bộ dữ liệu"))
    ul(f"**train.csv:** mỗi ca một dòng, gồm mã ca, toàn văn báo cáo chẩn đoán và 12 cột nhãn. Chỉ {du['n_gold']} "
       f"ca có giá trị ở các cột nhãn (0 hoặc 1, do bác sĩ gán); {so(n_khong)} ca còn lại để trống.",
       "**train_series.csv:** mỗi series một dòng, cho biết series thuộc ca nào, chụp ở mặt phẳng nào, có thuộc "
       "nhóm chuỗi xung nhạy dịch hay không và có xoá mỡ hay không.",
       "**Thư mục ảnh:** tổ chức theo <mã ca>/<mã series>/<lát>.dcm, mỗi file DICOM là một lát cắt.")
    p("Mỗi ca thường có series ở cả ba mặt phẳng ({h:mri}). Mỗi bệnh hiện rõ nhất trên một vài mặt phẳng, nên mô "
      "hình dùng cả ba.")
    K.append(("hinh", "mri", H["mri"], 15.5,
              "Ba mặt phẳng của một ca mẫu (lát giữa của series nhạy dịch, đã cắt cường độ theo phân vị 1–99)"))
    h3("Thu thập dữ liệu", "thuthap")
    p(f"Toàn bộ ảnh có dung lượng khoảng {nk['dung_luong_gb']} GB, vượt xa ổ cứng và đường truyền của nhóm. Nhóm thử "
      f"tải file DICOM về máy qua API của nền tảng lưu trữ: sau khoảng {nk['n_file_tai']} file và hơn "
      f"{nk['n_lenh_liet_ke']} lệnh liệt kê trong một buổi, tài khoản bị chặn với mã HTTP 429 và phải chờ "
      f"{nk['giay_cho_429']} giây (khoảng 50 giờ) mới được gọi tiếp. Danh sách file lấy được trước khi bị chặn phủ "
      f"{so(T['n_series_liet_ke'])} series và được dùng để thống kê số lát ở mục {{m:ptanh}}.")
    p(f"Vì vậy nhóm chuyển bước đọc ảnh lên notebook GPU đám mây, nơi bộ dữ liệu được gắn sẵn vào máy và không tốn "
      f"lượt gọi API. Trên đó, mỗi ca được đọc, chọn series và chuẩn hoá một lần (mục {{m:xlanh}}); header của series "
      f"được chọn ở mỗi mặt phẳng được ghi thành bảng ({so(T['n_header'])} series, tức 3 series cho mỗi ca). Về máy "
      "chỉ tải kết quả: bảng header, đặc trưng, dự đoán và trọng số mô hình, tổng cộng vài trăm MB. Riêng web demo "
      "cần ảnh gốc, nên 8 ca có nhãn bác sĩ được đóng gói thành file zip DICOM (mỗi mặt phẳng một series) để chạy "
      "trên máy. Trang web chỉ hiện 6 trong 8 ca này; lý do ở mục {m:gioithieuht}.")
    h3("Phân tích dữ liệu ảnh", "ptanh")
    p(f"{{h:edaanh}} tóm tắt dữ liệu ảnh. Mỗi ca có từ {T['series_min']} đến {T['series_max']} series, phổ biến "
      f"nhất là 5 series ({pt(T['series_mode_ti_le'])} số ca). Sagittal có nhiều series nhất "
      f"({so(mp['Sagittal']['tong'])}), Axial ít nhất ({so(mp['Axial']['tong'])}); {pt(T['nhay_dich'])} số series "
      f"thuộc nhóm nhạy dịch. Trên {so(T['n_series_liet_ke'])} series có trong danh sách file, số lát mỗi series có "
      f"trung vị {int(np.median(lat))} (khoảng tứ phân vị {int(np.percentile(lat, 25))}–{int(np.percentile(lat, 75))}), "
      f"nhưng có series tới {int(lat.max())} lát.")
    p(f"Header của {so(T['n_header'])} series được chọn cho thấy ảnh đến từ {len(hg)} hãng máy, nhiều nhất là Siemens "
      f"({pt(hg['SIEMENS'] / tong_hang)} số ca) và Philips ({pt(hg['PHILIPS'] / tong_hang)}). Phần lớn series chụp ở "
      f"từ trường 1,5 T ({pt(tt[1.5] / tu_tong)}) và 3,0 T ({pt(tt[3.0] / tu_tong)}). Kích thước ảnh từ "
      f"{int(kt.min())} đến {so(int(kt.max()))} điểm ảnh mỗi cạnh (trung vị {int(np.median(kt))}), độ dày lát từ "
      f"{f(T['day_lat'].min(), 1)} đến {f(T['day_lat'].max(), 0)} mm (trung vị {f(np.median(T['day_lat']), 0)} mm).")
    K.append(("hinh", "edaanh", H["eda_anh"], 15.5,
              "Đặc điểm dữ liệu ảnh: số series, mặt phẳng, số lát, hãng máy, từ trường và kích thước ảnh"))
    p("Dữ liệu không đồng nhất ở mọi chiều đo, nên không thể đưa thẳng vào mạng nơ-ron. Cần chọn một series cho mỗi "
      "mặt phẳng, đưa về cùng số lát và cùng kích thước, và chuẩn hoá cường độ vì mỗi máy cho thang giá trị điểm ảnh "
      f"khác nhau. Sự khác biệt giữa các hãng máy còn là một rủi ro: đặc trưng DINOv2 của giai đoạn 1 đủ để đoán đúng "
      f"hãng máy ở {nk['hang_may']}% số ca, tức mô hình có thể học lối tắt theo nơi chụp thay vì theo tổn thương.")
    h3("Phân tích báo cáo chẩn đoán", "ptbaocao")
    p(f"Báo cáo được viết tự do bằng 9 ngôn ngữ ({{h:edabaocao}}a). Tiếng Anh chiếm nhiều nhất "
      f"({so(nn_['en']['n'])} ca, {pt(nn_['en']['n'] / du['n_study'])}), tiếp theo là tiếng Tây Ban Nha, Thổ Nhĩ Kỳ "
      f"và Croatia. Độ dài trung vị là {int(np.median(so_tu))} từ, ngắn nhất {int(so_tu.min())} từ và dài nhất "
      f"{int(so_tu.max())} từ ({{h:edabaocao}}b). Cách viết cũng khác nhau giữa các nơi: có báo cáo chia rõ phần kỹ "
      "thuật, kết quả và kết luận; có báo cáo chỉ ghi câu hỏi lâm sàng và quy trình chụp mà không nêu kết luận nào.")
    K.append(("hinh", "edabaocao", H["eda_bao_cao"], 15.5, "Ngôn ngữ và độ dài của báo cáo chẩn đoán"))
    # cau trich tu bao cao (du lieu goc) nam o thong_tin.json - khong de trong repo cong khai
    cau = [tuple(c) for c in T["cau_vi_du"]]
    for c, _, _ in cau:
        if c.rstrip("…") not in vd["bao_cao"]:
            raise SystemExit(f"Bao cao vi du khong con cau: {c}")
    co = {k for _, _, k in cau if k}
    con_lai = [vd["llm"][k] for k in TEN_VI if k not in co]
    rows = [[c, ng, TEN_VI[k].split(" (")[0] if k else "Không thuộc 12 bệnh", f(vd["llm"][k]) if k else "–"]
            for c, ng, k in cau]
    rows.append(["(không nhắc tới)", "–", f"{len(con_lai)} bệnh còn lại", f"{f(min(con_lai))}–{f(max(con_lai))}"])
    p("{b:vidu} lấy một báo cáo tiếng Tây Ban Nha của một ca không có nhãn bác sĩ, đặt cạnh nhãn LLM của bộ nhãn "
      "công khai dùng để huấn luyện (mục {m:xlchu}). Báo cáo nêu ba bệnh thuộc danh sách và nhãn LLM cho cả ba xác "
      "suất trên 0,9; các bệnh không được nhắc tới nhận xác suất thấp. Một dấu hiệu khác (hoại tử vô mạch) không "
      "thuộc 12 bệnh nên bị bỏ qua. Như vậy báo cáo chứa đủ thông tin để rút nhãn, với điều kiện công cụ rút nhãn "
      "đọc được nhiều ngôn ngữ và hiểu câu phủ định.")
    if vd["co_nhan_bac_si"]:
        raise SystemExit("Bao cao vi du lai la ca co nhan bac si - doi vi du")
    K.append(("bang", "vidu", "Một báo cáo mẫu và nhãn LLM tương ứng",
              ["Câu trong báo cáo", "Nghĩa", "Bệnh tương ứng", "Nhãn LLM"], rows, [5.6, 4.4, 3.8, 2.2]))
    h3("Phân tích nhãn", "ptnhan")
    p(f"Trong {du['n_gold']} ca có nhãn bác sĩ, mỗi ca trung bình có {f(T['duong_moi_ca_gold'], 1)} bệnh và "
      f"{'không ca nào' if T['gold_khong_benh'] == 0 else str(T['gold_khong_benh']) + ' ca'} hoàn toàn bình thường. "
      f"Tràn dịch khớp phổ biến nhất ({duong['Effusion']} ca), dây chằng bên trong hiếm nhất ({duong['MCL']} ca) "
      f"({{b:benh}}). Vì phần lớn ô (ca, bệnh) là âm tính, một mô hình luôn đoán \"không bệnh\" đã đúng "
      f"{pt(1 - sum(duong.values()) / (12 * du['n_gold']))} số ô, nên độ chính xác (accuracy) không phải thước đo "
      "phù hợp. Với dây chằng bên trong, chia 5 fold thì mỗi fold chỉ còn 1–2 ca dương tính.")
    p(f"{{h:tylenhan}} so tỷ lệ dương tính giữa {du['n_gold']} ca bác sĩ và {so(T['n_llm'])} ca có nhãn LLM. Hai tập "
      f"lệch nhau rõ: viêm màng hoạt dịch chiếm {pt(T['ty_le_gold']['Synovitis'])} ở tập bác sĩ nhưng chỉ "
      f"{pt(T['ty_le_llm']['Synovitis'])} ở nhãn LLM; gãy xương là {pt(T['ty_le_gold']['Fracture'])} so với "
      f"{pt(T['ty_le_llm']['Fracture'])}. Có hai cách giải thích: tập có nhãn bác sĩ được chọn ra từ những ca nhiều "
      "bệnh hơn mức thường gặp (không ca nào lành), và báo cáo có thể không nhắc tới các dấu hiệu nhẹ mà người gán "
      "nhãn vẫn đánh dấu. Nhóm chưa tách được phần nào do nguyên nhân nào. Dù do nguyên nhân nào, tập chấm cũng không "
      "đại diện cho toàn bộ dữ liệu, nên điểm AUC chỉ nói về chính tập này.")
    K.append(("hinh", "tylenhan", H["ty_le_nhan"], 15.0, "Tỷ lệ ca dương tính theo bệnh: nhãn bác sĩ và nhãn LLM"))
    h3("Nhận xét và định hướng xử lý", "nhanxet")
    p("Các đặc điểm trên dẫn tới những quyết định thiết kế ở các mục sau:")
    ul("Ảnh không đồng nhất, nên mỗi mặt phẳng chọn một series nhạy dịch theo cờ trong train_series.csv (không theo "
       "tên series, vì tên có thể đã bị thay), lấy 24 lát cách đều, đưa về 256 × 256 và chuẩn hoá cường độ theo cả "
       "series (mục {m:xlanh}).",
       f"{f(100 * n_khong / du['n_study'], 1)}% số ca chỉ có báo cáo, nên nhãn được rút từ báo cáo; báo cáo đa "
       "ngôn ngữ và có câu phủ định, nên dùng LLM thay vì chỉ dùng từ điển luật (mục {m:xlchu}).",
       "Mỗi bệnh hiện trên mặt phẳng khác nhau và chỉ trên vài lát, nên mô hình dùng cả ba mặt phẳng và gom các lát "
       "bằng attention riêng cho từng bệnh (mục {m:gd1}, {m:gd2}).",
       "Tập chấm nhỏ và lệch, nên mọi kết quả đều kèm khoảng tin cậy bootstrap và mọi lựa chọn được chốt trước khi "
       "chấm (mục {m:gop}).",
       f"Dữ liệu nặng {nk['dung_luong_gb']} GB, nên ảnh được xử lý trên GPU đám mây và chỉ kết quả được tải về máy.")

    # ------------------------------------------------ 2.3 tien xu ly
    h2("Phương pháp tiền xử lý dữ liệu", "tienxuly")
    p("Dữ liệu có hai phần cần xử lý: báo cáo chẩn đoán (để rút nhãn) và ảnh DICOM (để đưa vào mạng). Mục này mô tả "
      "từng bước theo đúng thứ tự trong mã nguồn, kèm các con số sau xử lý.")
    h3("Xử lý dữ liệu chữ và rút nhãn yếu", "xlchu")
    p("{h:xulynhan} tóm tắt đường đi của báo cáo. Bước đầu là chuẩn hoá chữ: đưa về chữ thường và gộp mọi khoảng "
      "trắng liên tiếp thành một dấu cách, rồi băm thành mã MD5. Hai báo cáo có cùng mã được coi là trùng nhau; mã "
      "này dùng để chặn rò rỉ ở bước chia tập (mục {m:chiatap}).")
    K.append(("hinh", "xulynhan", H["xu_ly_nhan"], 15.0, "Xử lý báo cáo chẩn đoán thành nhãn yếu"))
    p("Cách rút nhãn thứ nhất là bộ từ điển do nhóm tự viết, gồm từ khoá và luật phủ định (phần sau gọi là từ điển "
      "luật). Báo cáo được tách thành câu; với mỗi bệnh, chương trình tìm từ "
      "khoá ở 9 ngôn ngữ, kèm biến thể hình thái của từng ngôn ngữ. Một từ khoá bị coi là phủ định nếu có từ phủ "
      "định (ví dụ \"no\", \"sin\", \"nema\") nằm trong 60 ký tự đứng ngay trước nó trong cùng câu; nhóm không quét "
      "cả câu vì báo cáo y khoa hay ghép nhiều mệnh đề, và chữ \"No\" ở đầu câu có thể lật nhầm kết luận ở cuối câu. "
      "Các từ như \"intact\" (còn nguyên) cho kết luận âm tính. Mỗi ô (ca, bệnh) nhận giá trị 1, 0 hoặc \"chưa rõ\"; ô "
      "chưa rõ không đóng góp vào hàm mất mát. "
      f"Trên {du['n_gold']} ca có nhãn bác sĩ, từ điển luật chỉ đưa ra kết luận cho {pt(D['llm']['do_phu_tu_dien_tren_gold'])} "
      f"số ô, và đạt AUC {f(llm['tu_dien']['macro_auc'])} khi so với bác sĩ.")
    p("Cách thứ hai là để LLM đọc báo cáo và cho điểm 0–100 cho từng bệnh; điểm chia 100 thành nhãn mềm trong khoảng "
      "0–1. Mô hình chính được huấn luyện bằng một bộ nhãn LLM do cộng đồng công bố {r:llmlabels}: phủ 100% số ca, "
      f"đạt AUC {f(llm['cong_khai']['macro_auc'])} so với bác sĩ. Vì bộ nhãn này không ghi rõ dùng LLM nào và prompt "
      "nào, nhóm tự gán lại nhãn cho cả 4.407 báo cáo bằng Gemini Flash với prompt tự viết để kiểm chứng (mục "
      "{m:tugan}, {m:nguonnhan}). Nhãn mềm giữ lại mức độ chắc chắn của báo cáo: câu \"có thể có rách\" cho khoảng "
      "0,5 thay vì bị ép thành 0 hoặc 1.")
    h3("Chia tập dữ liệu", "chiatap")
    r0 = NK[0]
    p(f"{{h:chiatap}} vẽ cách chia tập ở giai đoạn 2. {du['n_gold']} ca có nhãn bác sĩ chỉ dùng để chấm. Trong "
      f"{so(n_khong)} ca còn lại, {r0['n_bo_trung_bao_cao']} ca có báo cáo trùng từng ký tự (sau chuẩn hoá) với một "
      "ca có nhãn bác sĩ nên nhãn yếu của nó mang luôn đáp án; ca này bị loại {r:kaufman}. Số còn lại được chia ngẫu "
      f"nhiên theo ca: {so(r0['n_train'])} ca làm tập huấn luyện và {r0['n_val']} ca "
      f"({pt(ch['VAL_FRAC'], 0)}) làm tập theo dõi (val). Tập theo dõi cũng chỉ có nhãn LLM, nên mọi lựa chọn lúc huấn luyện "
      f"đều không nhìn ca bác sĩ. Không ca nào bị loại vì không đọc được ảnh ({r0['n_bo_khong_anh']} ca).")
    K.append(("hinh", "chiatap", H["chia_tap"], 15.0, "Chia tập dữ liệu ở giai đoạn 2"))
    p("Tập được chia theo ca, không theo series: khi thử chia theo series, 100% ca kiểm tra có series nằm bên tập "
      "huấn luyện, tức mô hình đã thấy chính ca đó. Ở giai đoạn 1, 58 ca bác sĩ được chia 5 fold theo ca để kiểm định "
      "chéo, và báo cáo trùng cũng được gộp vào cùng một nhóm khi chia.")
    h3("Xử lý ảnh", "xlanh")
    lo_vd = [int(v) for v in np.round(np.linspace(0, 49, int(ch["DEPTH"])))]
    lo_vd2 = [int(v) for v in np.round(np.linspace(0, 22, int(ch["DEPTH"])))]
    lap2 = int(ch["DEPTH"]) - len(set(lo_vd2))
    p("Một ca đi qua các bước dưới đây để từ file DICOM thô thành khối ảnh đầu vào của mô hình ({h:tienxuly}). "
      "Toàn bộ bước này chạy một lần trên GPU đám mây và lưu bộ nhớ đệm; web demo gọi lại đúng hàm đọc ảnh lúc huấn "
      "luyện để tránh lệch xử lý giữa hai nơi.")
    ul(f"**Chọn series.** Mỗi mặt phẳng chọn một series, ưu tiên series có cờ Fluid_Sensitive = 1 trong "
       f"train_series.csv, vì dịch và phù tuỷ xương hiện rõ trên chuỗi nhạy dịch. Theo bảng này, "
       f"{pt(T['du_3_mp'])} số ca có series ở cả ba mặt phẳng và {pt(T['nhay_3_mp'])} số ca có series nhạy dịch ở "
       f"cả ba (Sagittal {pt(T['nhay_tung_mp']['Sagittal'])}, Coronal {pt(T['nhay_tung_mp']['Coronal'])}, Axial "
       f"{pt(T['nhay_tung_mp']['Axial'])}); mặt phẳng không có series nhạy dịch thì lấy series khác của mặt phẳng "
       "đó. Nếu series được chọn đọc lỗi, chương trình lùi sang series kế tiếp của cùng mặt phẳng. Khi chạy web, "
       "ca tải lên không có bảng này, nên series nhạy dịch được đoán từ mô tả series trong header (mục {m:kientrucweb}).",
       "**Đọc và sắp lát.** Các file DICOM của series được đọc bằng pydicom {r:pydicom} và sắp theo số thứ tự lát "
       "(InstanceNumber) ghi trong header, không theo tên file. {h:tienxuly}a là một lát gốc của series Sagittal, "
       "hiển thị theo giá trị nhỏ nhất – lớn nhất.",
       "**Chuẩn hoá cường độ.** Gọi I là giá trị một điểm ảnh, q₁ và q₉₉ là phân vị 1% và 99% của mọi điểm ảnh "
       "trong cả series. Giá trị mới được tính theo công thức (2.6), rồi nhân 255 và lưu dạng số nguyên 8 bit "
       "({h:tienxuly}b).")
    ct("I′ = min( 1, max( 0, (I − q₁) / (q₉₉ − q₁) ) )", "2.6")
    p("Ví dụ, nếu một series có q₁ = 20 và q₉₉ = 820 thì điểm ảnh 420 thành 0,5; mọi điểm dưới 20 thành 0 và mọi "
      "điểm trên 820 thành 1. Phân vị được tính trên cả series chứ không theo từng lát để giữ độ sáng tương đối giữa "
      "các lát, và tính trước khi đổi kích thước vì phép nội suy tạo ra giá trị mới ở biên làm lệch phân vị. Cắt ở "
      "phân vị thay vì ở giá trị nhỏ nhất, lớn nhất giúp vài điểm ảnh quá sáng (nhiễu, kim loại) không kéo cả ảnh tối "
      "đi. Đây là cách chuẩn hoá đơn giản hơn phương pháp học biểu đồ cường độ của Nyúl và Udupa {r:nyul}, vì mỗi "
      "series được chuẩn hoá độc lập, không cần tập tham chiếu.")
    kiem_nguon("scripts/81_kaggle_train_25d.py", ["except Exception:\n            continue", "ds.pixel_array.astype(np.float32)",
                                                   'int(getattr(ds, "InstanceNumber", 0) or 0)',
                                                   "(hi - lo + np.float32(1e-8))"])
    chu81 = (REPO / "scripts" / "81_kaggle_train_25d.py").read_text(encoding="utf-8")
    if any(t in chu81 for t in ("Rescale", "Photometric", "MONOCHROME")):
        raise SystemExit("scripts/81 da xu ly Rescale/Photometric - sua lai doan truong hop dac biet DICOM")
    if set(DC["pi"]) != {"MONOCHROME2"} or not set(DC["rescale"]) <= {"1|0", "khong|khong"}:
        raise SystemExit(f"Header 8 ca mau khac ghi chu trong bai: {DC}")
    p("Hàm đọc ảnh xử lý các trường hợp đặc biệt của DICOM như sau. File nào trong series đọc lỗi thì lát đó bị bỏ "
      "qua; series không đọc được lát nào thì chương trình lùi sang series kế tiếp như ở bước chọn series; mặt phẳng "
      "không còn series nào đọc được thì cờ mặt phẳng bằng 0. Lát không có InstanceNumber được coi là số 0 khi sắp. "
      "Khi q₉₉ = q₁ (series gần như đồng màu), mẫu số trong công thức (2.6) được cộng thêm 10⁻⁸ nên không có phép "
      "chia cho 0: điểm ảnh bằng q₁ thành 0, điểm lớn hơn thành 1.")
    p("Hai trường hợp sau chưa được xử lý. Thứ nhất, giá trị điểm ảnh được lấy đúng như lưu trong file, chưa nhân "
      "RescaleSlope và cộng RescaleIntercept. Vì công thức (2.6) chuẩn hoá theo phân vị của chính series, kết quả "
      "không đổi nếu hai trường này giống nhau ở mọi lát của series và RescaleSlope dương, nhưng chương trình không "
      "kiểm điều kiện này. Thứ hai, trường PhotometricInterpretation không được đọc, nên một ảnh MONOCHROME1 (giá trị "
      f"lớn hiển thị tối) sẽ bị đảo sáng so với ảnh MONOCHROME2. Trong {so(DC['n_lat'])} lát của 8 ca mẫu có ở máy, "
      "mọi lát đều là MONOCHROME2 và RescaleSlope, nếu có, đều bằng 1; nhóm chưa đếm hai trường này trên toàn bộ dữ "
      "liệu.")
    ul(f"**Lấy mẫu lát.** Mỗi mặt phẳng giữ đúng {ch['DEPTH']} lát cách đều theo chiều sâu: chỉ số lát là "
       f"round(linspace(0, n − 1, {ch['DEPTH']})) với n là số lát gốc ({{h:tienxuly}}c). Series 50 lát giữ các lát "
       f"{', '.join(map(str, lo_vd[:4]))}, …, {lo_vd[-1]} (bỏ bớt 26 lát); series 23 lát thì lặp lại "
       f"{lap2} lát để đủ {ch['DEPTH']}. Số {ch['DEPTH']} gần trung vị số lát mỗi series "
       f"({int(np.median(lat))}), nên phần lớn series mất ít lát.",
       f"**Đổi kích thước.** Mỗi lát được đổi về {ch['SIZE']} × {ch['SIZE']} bằng nội suy song tuyến "
       f"({{h:tienxuly}}d). Mỗi ca thành "
       f"một khối 3 × {ch['DEPTH']} × {ch['SIZE']} × {ch['SIZE']} số nguyên 8 bit kèm cờ cho biết mặt phẳng nào có "
       "mặt; cờ này tạo mặt nạ −∞ ở công thức (2.3).",
       "**Cửa sổ 2.5D.** Khi đưa vào CNN, ba lát liền kề được ghép thành ba kênh màu của một ảnh ({h:tienxuly}e). "
       "Lát đầu và lát cuối không có lát bên cạnh nên lát biên được lặp lại: cửa sổ quanh lát 0 là (0, 0, 1). Phần "
       "màu trên ảnh ghép là chỗ ba lát khác nhau, tức thông tin về chiều sâu.")
    K.append(("hinh", "tienxuly", H["tien_xu_ly"], 15.5, "Các bước tiền xử lý trên series Sagittal của ca mẫu"))
    h3("Tăng cường dữ liệu", "tangcuong")
    kiem_nguon("scripts/81_kaggle_train_25d.py", ["(2 * math.pi * 10 / 180)", "1 / (0.9 + 0.2 * torch.rand",
                                                   "- 0.5) * 0.12", "* 0.4)", "0.85 + 0.3 * torch.rand",
                                                   "- 0.5) * 0.1\n"])
    p("Khi huấn luyện, mỗi cặp (ca, mặt phẳng) nhận một phép biến đổi ngẫu nhiên, dùng chung cho mọi cửa sổ của "
      "mặt phẳng đó để các lát vẫn thẳng hàng với nhau {r:shorten}: xoay trong khoảng ±10°, co giãn 0,9–1,1 lần, "
      "dịch tối đa ±6% cạnh ảnh, đổi gamma (số mũ từ e⁻⁰·² đến e⁰·²), độ tương phản 0,85–1,15 lần và độ sáng ±0,05. "
      "Nhóm không lật ảnh trái – phải, vì lật sẽ đổi bên trong và bên ngoài của khớp gối, biến sụn chêm trong thành "
      "sụn chêm ngoài trong khi nhãn giữ nguyên. Biên độ các phép biến đổi được chọn theo kinh nghiệm để ảnh vẫn "
      "trông như ảnh MRI thật; nhóm chưa thử biên độ khác.")
    h3("Thống kê sau tiền xử lý", "thongke")
    p("{b:sauxuly} tóm tắt dữ liệu sau các bước trên.")
    K.append(("bang", "sauxuly", "Dữ liệu sau tiền xử lý", ["Mục", "Giá trị", "Nguồn số"], [
        ["Số ca", so(du["n_study"]), "train.csv"],
        ["Ca có series ở cả ba mặt phẳng", pt(T["du_3_mp"]), "train_series.csv"],
        ["Ca có series nhạy dịch ở cả ba mặt phẳng", pt(T["nhay_3_mp"]), "train_series.csv"],
        ["Khối ảnh mỗi ca", f"3 × {ch['DEPTH']} × {ch['SIZE']} × {ch['SIZE']}, số nguyên 8 bit", "nhật ký huấn luyện"],
        ["Bộ nhớ đệm ảnh đã xử lý", f"{nk['cache_gb']} GB, {so(du['n_study'])} file nén", "ghi chú notebook"],
        ["Ca huấn luyện / theo dõi / chấm", f"{so(r0['n_train'])} / {r0['n_val']} / {r0['n_gold']}", "nhật ký huấn luyện"],
        ["Ca loại vì trùng báo cáo / vì lỗi ảnh", f"{r0['n_bo_trung_bao_cao']} / {r0['n_bo_khong_anh']}", "nhật ký huấn luyện"],
    ], [6.6, 5.4, 4.0]))

    # ------------------------------------------------ 2.4 huan luyen
    h2("Huấn luyện mô hình và lựa chọn tham số", "huanluyen")
    p("Mục này liệt kê tham số huấn luyện của hai giai đoạn kèm ý nghĩa và lý do chọn, rồi mô tả cách nhóm tự gán "
      "nhãn bằng Gemini Flash để kiểm chứng bộ nhãn công khai.")
    h3("Tham số giai đoạn 1", "thamso1")
    kiem_nguon("scripts/48_do_theo_epoch.py", ['"--lr", type=float, default=1e-3', "weight_decay=1e-4",
                                               "batch_size=4", "EPOCH_CHOT = 9"])
    kiem_nguon("src/rsna_knee/head.py", ["hidden: int = 128", "dropout: float = 0.2"])
    kd = D["khong_gold"]
    p("{b:thamso1} liệt kê tham số của các head giai đoạn 1. Các head nhỏ và đặc trưng đã tính sẵn, nên một lần "
      "huấn luyện chỉ mất vài phút trên laptop.")
    K.append(("bang", "thamso1", "Tham số huấn luyện head giai đoạn 1", ["Tham số", "Giá trị", "Ý nghĩa, lý do chọn"], [
        ["Bộ trích đặc trưng", "DINOv2 ViT-S/14 ở 224 px (384 chiều), ViT-B/14 ở 336 px (768 chiều), đóng băng",
         "Hai cỡ để so; trích một lần, không huấn luyện lại {r:dinov2}"],
        ["Head", "LayerNorm, attention riêng từng bệnh (lớp ẩn 128), dropout 0,2",
         "Theo kinh nghiệm, chưa thử giá trị khác"],
        ["Bộ tối ưu", "AdamW, learning rate 10⁻³, weight decay 10⁻⁴, batch 4 ca",
         "Theo kinh nghiệm, chưa thử giá trị khác"],
        ["Số epoch", f"{ce['epoch_chot']} (chốt)",
         f"Đỉnh AUC trên 10% ca nhãn LLM (epoch {kd['dinh']}/{len(kd['auc'])}), không nhìn ca bác sĩ"],
        ["Kiểm định", "5 fold chia theo ca trên 58 ca bác sĩ", "Mỗi ca được chấm một lần, ngoài fold"],
        ["Số head, seed", f"5 head × {D['seed']['n']} seed ({', '.join(str(m['seed']) for m in D['seed']['moi_seed'])})",
         f"Độ lệch chuẩn giữa seed {f(D['seed']['do_lech'], 3)}; gộp để giảm dao động"],
    ], [3.0, 7.0, 6.0]))
    h3("Tham số giai đoạn 2", "thamso2")
    p(f"Mỗi mô hình giai đoạn 2 được huấn luyện trên nhãn LLM của {so(r0['n_train'])} ca. {{b:thamso2}} liệt kê tham "
      "số, lấy từ cấu hình ghi trong nhật ký của cả 6 lần chạy (6 lần dùng chung một cấu hình, chỉ khác backbone, "
      "seed và bộ nhãn). Cột cuối ghi lý do chọn; chỗ nào chọn theo kinh nghiệm hoặc theo giới hạn GPU thì ghi rõ "
      "là chưa thử giá trị khác.")
    kiem_nguon("scripts/81_kaggle_train_25d.py", ["B3: 4 ca = 11 GB VRAM tren T4 16 GB", "nn.Linear(d, 256)",
                                                   "self.drop = nn.Dropout(0.2)", "g = self.drop(torch.einsum",
                                                   "nn.utils.clip_grad_norm_(net.parameters(), 2.0)",
                                                   "return (x01 - 0.45) / 0.225", "x_u8.float().div_(255)",
                                                   "F.binary_cross_entropy_with_logits(net(x, co.to(dev)).float(), y.to(dev))",
                                                   "drop_last=True", "lich.step()\n                ema.update(net)",
                                                   "moi_epoch = len(lt) // ACCUM"])
    if "pos_weight" in (REPO / "scripts" / "81_kaggle_train_25d.py").read_text(encoding="utf-8"):
        raise SystemExit("scripts/81 da dung pos_weight - sua bang tham so")
    buoc_ep = r0["n_train"] // ch["BS"] // ch["ACCUM"]
    tong_buoc = buoc_ep * ch["EPOCHS"]
    n_ema = round(1 / (1 - ch["EMA_DECAY"]))
    ema = [r["epoch"][-1]["gold_ema"] - r["epoch"][-1]["gold_tho"] for r in NK]
    gio = {bb: [r["gio"] for r in NK if r["backbone"] == bb] for bb in TEN_MH}
    K.append(("bang", "thamso2", "Tham số huấn luyện CNN 2.5D (giai đoạn 2)",
              ["Tham số", "Giá trị", "Ý nghĩa", "Lý do chọn"], [
        ["Backbone", "EfficientNet-B3, EfficientNetV2-B2, trọng số ImageNet {r:imagenet}",
         "Mạng trích đặc trưng mỗi cửa sổ", "Hai họ khác nhau để gộp; vừa bộ nhớ T4; chưa thử backbone khác"],
        ["Kích thước ảnh", f"{ch['SIZE']} × {ch['SIZE']}", "Cạnh mỗi lát sau đổi kích thước",
         "Giới hạn bộ nhớ và dung lượng bộ nhớ đệm; chưa thử giá trị khác"],
        ["Chuẩn hoá đầu vào", "Chia 255 về [0, 1], rồi (x − 0,45) / 0,225, cùng một giá trị cho cả ba kênh",
         "Đưa giá trị điểm ảnh về quanh 0 trước khi vào backbone",
         "Mã nguồn không ghi lý do; đây không phải mean/std ImageNet theo từng kênh (0,485; 0,456; 0,406 và "
         "0,229; 0,224; 0,225); chưa thử cách khác"],
        ["Số lát mỗi mặt phẳng", str(ch["DEPTH"]), "Số lát giữ lại sau lấy mẫu",
         f"Gần trung vị số lát ({int(np.median(lat))}); chưa thử giá trị khác"],
        ["Cửa sổ mỗi mặt phẳng khi huấn luyện", str(ch["T_TRAIN"]),
         "Chia chiều sâu thành 8 đoạn, mỗi đoạn lấy ngẫu nhiên một lát làm tâm",
         "Giảm bộ nhớ so với 24 cửa sổ; khi suy luận vẫn dùng đủ 24; chưa thử giá trị khác"],
        ["Head", "LayerNorm sau khi cộng vector nhúng mặt phẳng; attention riêng từng bệnh, lớp ẩn 256; dropout 0,2 "
         "trên vector gộp gₗ", "Gom các cửa sổ thành 12 logit (công thức (2.1)–(2.4))",
         "Theo kinh nghiệm, chưa thử giá trị khác; lớp ẩn 256 (giai đoạn 1 là 128) cũng chưa được so sánh"],
        ["Hàm mất mát", "BCE trên nhãn mềm, 12 bệnh trọng số bằng nhau, không dùng pos_weight",
         "Công thức (2.5)", "Chưa thử pos_weight hay trọng số riêng cho bệnh hiếm"],
        ["Batch", f"{ch['BS']} ca, cộng dồn gradient {ch['ACCUM']} bước (hiệu dụng {ch['BS'] * ch['ACCUM']} ca)",
         "Số ca mỗi lần cập nhật trọng số", "4 ca EfficientNet-B3 dùng khoảng 11 GB trên T4 16 GB (giới hạn GPU)"],
        ["Bộ tối ưu", f"AdamW {{r:adamw}}; learning rate {f(ch['LR_ENC'] * 1e4, 0)}·10⁻⁴ (backbone), "
         f"{f(ch['LR_HEAD'] * 1e3, 0)}·10⁻³ (head); weight decay {f(ch['WD'] * 1e2, 0)}·10⁻²",
         "Biến thể của Adam {r:adam} tách weight decay khỏi gradient",
         "Backbone đã tiền huấn luyện nên học chậm hơn head khởi tạo ngẫu nhiên; giá trị theo kinh nghiệm, chưa thử giá trị khác"],
        ["Cắt gradient", "Chuẩn L2 của gradient tối đa 2,0 (tính sau khi bỏ hệ số của GradScaler)",
         "Chặn một bước cập nhật quá lớn", "Theo kinh nghiệm, chưa thử giá trị khác"],
        ["Lịch learning rate", f"Khởi động tuyến tính {f(ch['WARMUP'], 1)} epoch, sau đó giảm theo cosine {{r:sgdr}}",
         "Tăng dần rồi giảm mượt về 0", "Theo kinh nghiệm; chưa thử lịch khác"],
        ["Số epoch", f"{ch['EPOCHS']}, cố định từ trước", "Số lượt qua toàn bộ tập huấn luyện",
         f"Vừa giới hạn 12 giờ của GPU đám mây ({f(min(gio['efficientnet_b3']), 1)}–{f(max(gio['efficientnet_b3']), 1)} "
         "giờ cho B3); đường AUC theo dõi phẳng dần ở các epoch cuối (mục {m:quatrinh})"],
        ["Trọng số dùng để chấm", f"EMA hệ số {f(ch['EMA_DECAY'], 3)}, cập nhật sau mỗi bước tối ưu; lấy trọng số "
         "EMA ở epoch cuối", "Trung bình trượt của trọng số qua các bước {r:polyak}",
         f"Chọn trước theo kinh nghiệm. Với hệ số {f(ch['EMA_DECAY'], 3)}, trọng số EMA gần như trung bình của "
         f"1/(1 − {f(ch['EMA_DECAY'], 3)}) = {so(n_ema)} bước gần nhất, tức khoảng {f(n_ema / buoc_ep, 1)} epoch trong "
         f"tổng {so(tong_buoc)} bước ({buoc_ep} bước mỗi epoch). Số ghi lại sau: EMA hơn trọng số thô "
         f"{f(min(ema), 3)}–{f(max(ema), 3)} AUC ở epoch 12"],
        ["Độ chính xác số", "fp16 tự động (autocast) + GradScaler", "Tính phần lớn phép nhân ở 16 bit {r:mixed}",
         "Giảm bộ nhớ và tăng tốc trên T4"],
        ["Tăng cường dữ liệu", "Xoay ±10°, co giãn 0,9–1,1, dịch ±6%, gamma, tương phản, độ sáng; không lật",
         "Tạo biến thể ảnh huấn luyện", "Không lật vì đổi bên trong / ngoài; biên độ theo kinh nghiệm (mục {m:tangcuong})"],
        ["Tập theo dõi", f"{pt(ch['VAL_FRAC'], 0)} ca nhãn LLM ({r0['n_val']} ca)",
         "Theo dõi AUC mỗi epoch, không dùng ca bác sĩ", "Giữ phần lớn ca cho huấn luyện; chưa thử tỷ lệ khác"],
        ["Seed", ", ".join(sorted({str(r["seed_mh"]) for r in NK}, key=int)), "Khởi tạo đầu ra và thứ tự dữ liệu",
         "Khác seed để các mô hình gộp không giống hệt nhau"],
    ], [3.0, 4.4, 3.8, 4.8]))
    p("Ở hai lần chạy đầu, quá trình huấn luyện rất chậm (khoảng 10 giây mỗi bước) và bị hệ thống buộc dừng (Killed). "
      f"Nhóm viết một notebook chẩn đoán riêng và đo được rằng nn.DataParallel trên 2 GPU T4 mất {nk['dp_giay']} giây "
      f"mỗi bước, so với {nk['mot_gpu_giay']} giây khi chạy một GPU; chính tài liệu PyTorch cũng khuyên không dùng "
      "lớp này cho huấn luyện nhiều GPU {r:dataparallel}. Bản cuối cho mỗi GPU huấn luyện một mô hình độc lập trong "
      "tiến trình riêng.")
    kg = KG["rsna-knee-train-25d"]
    cache = [v["cache_phut"] for v in KG.values()]
    p(f"Theo nhật ký của notebook, lần chạy đầu (mô hình #{kg['so'][0]} và #{kg['so'][1]}) mất {f(kg['tong_gio'], 2)} "
      f"giờ từ đầu tới cuối. Trong đó, {f(kg['cache_phut'], 1)} phút đầu dùng để đọc, chuẩn hoá ảnh của mọi ca và ghi "
      "bộ nhớ đệm; thời gian còn lại là hai mô hình huấn luyện song song, mô hình lâu hơn mất "
      f"{f(max(r['gio'] for r in NK if r['so'] in kg['so']), 2)} giờ. Số giờ ở {{b:sauModel}} chỉ tính phần huấn "
      f"luyện; bước tạo bộ nhớ đệm ở ba lần chạy mất {f(min(cache), 1)}–{f(max(cache), 1)} phút.")
    p("Danh sách 6 mô hình của bản cuối được chốt trước (mục {m:quatrinh}). Hai lần chạy EfficientNet-B3 gặp lỗi kỹ "
      "thuật (dự đoán ra NaN sau epoch 1, nhiều khả năng do tràn số fp16) và được chạy lại đúng cấu hình cũ; sự cố "
      "được ghi vào file chốt trước khi xem điểm của mô hình bị lỗi.")
    h3("Tự gán nhãn bằng Gemini Flash", "tugan")
    p("Để có bộ nhãn của riêng mình và kiểm tra bộ nhãn công khai, nhóm viết một prompt đặt LLM vào vai bác sĩ chẩn "
      "đoán hình ảnh cơ xương khớp, định nghĩa từng bệnh và quy định thang điểm 0–100: dấu hiệu được khẳng định cho "
      "khoảng 95, được khẳng định là không có hoặc bình thường khoảng 3, không được nhắc tới khoảng 8, viết nước đôi "
      "(\"có thể\", \"không loại trừ\") khoảng 50, \"nhiều khả năng\" khoảng 75. Một số trường hợp ranh giới có điểm "
      "riêng, ví dụ thoái hoá dạng nhầy của dây chằng mà không rách khoảng 30, tín hiệu thoái hoá trong sụn chêm mà "
      "không rách khoảng 25. Prompt cũng dặn chỉ chấm theo chữ trong báo cáo, không suy từ việc các bệnh hay đi kèm "
      "nhau.")
    chu90 = (REPO / "scripts" / "90_gan_nhan_llm.py").read_text(encoding="utf-8")
    kiem_nguon("scripts/90_gan_nhan_llm.py", ['["agy", "-p", p, "--output-format", "json", "--model", MODEL]',
                                              'txt[txt.index("{"):txt.rindex("}") + 1]', "for lan in range(3):"])
    if any(t in chu90.lower() for t in ("temperature", "top_p", "response_schema", "response_mime")):
        raise SystemExit("scripts/90 da dat temperature/top_p/che do JSON - sua doan tham so LLM")
    mo_hinh_llm = json.loads((REPO / "data" / "nhan_llm_cua_minh" / "nguon_goc.json").read_text())["model"]
    co_lo = int(re.search(r"^CO_LO = (\d+)", chu90, re.M).group(1))
    song_song = int(re.search(r"^SONG_SONG = (\d+)", chu90, re.M).group(1))
    if len(mo_hinh_llm) != 1:
        raise SystemExit(f"Nhan tu gan dung nhieu model: {mo_hinh_llm}")
    p(f"Mô hình dùng là {mo_hinh_llm[0]} (một bản Gemini Flash), gọi qua công cụ dòng lệnh Antigravity (agy). Script "
      "không đặt temperature hay top_p, nên các tham số này giữ giá trị mặc định của công cụ; nhóm không ghi lại giá "
      "trị mặc định đó. Script cũng không bật chế độ đầu ra có cấu trúc của API: prompt yêu cầu LLM trả về đúng một "
      "đối tượng JSON, mỗi báo cáo 12 số nguyên theo thứ tự cố định, rồi script cắt lấy phần nằm giữa dấu ngoặc nhọn "
      "đầu tiên và cuối cùng để đọc. Điểm chia 100 thành nhãn mềm. Báo cáo được gửi theo lô "
      f"{co_lo} báo cáo, chạy song song {song_song} lô. Lô nào trả sai định dạng (thiếu khoá, "
      "sai số cột, số ngoài 0–100) được gửi lại, tối đa 3 lần, và kết quả từng lô được lưu để chạy tiếp khi bị "
      "ngắt. LLM chỉ thấy văn bản báo cáo, không thấy mã ca hay nhãn bác sĩ; ca có nhãn bác sĩ nằm lẫn trong cùng lô "
      "với các ca khác, và prompt được chốt trước khi so với bác sĩ.")

    # ------------------------------------------------ 2.5 thuc nghiem
    h2("Thực nghiệm và đánh giá kết quả", "thucnghiem")
    p("Mục này trình bày kết quả theo thứ tự thực hiện: các thí nghiệm giai đoạn 1 và việc đo lại, quá trình huấn "
      "luyện giai đoạn 2, so sánh hai giai đoạn và ba nguồn nhãn, mô hình cuối, độ nhạy và độ đặc hiệu ở một ngưỡng "
      "minh hoạ, rồi phân tích một số ca và các lỗi đã gặp.")
    h3("Thiết lập đánh giá", "thietlap")
    p(f"Chỉ số chính của mục này là macro AUC trên {du['n_gold']} ca của tập chấm. Dòng nào có tính khoảng tin cậy "
      "thì ghi KTC 95% bootstrap trong ngoặc vuông hoặc ở cột riêng; một số dòng ở {b:ablation} và {b:dolai} không có "
      "KTC vì chỉ dùng để so các bước của giai đoạn 1 với nhau. Mục {m:nguonnhan} và {m:nguong} còn dùng mức khớp, "
      "độ nhạy và độ đặc hiệu ở ngưỡng 0,5; mục {m:cuoi} thêm PR-AUC. Ở giai đoạn 1, các ca của tập chấm được chia 5 "
      "fold theo ca và điểm là AUC ngoài fold; ở giai đoạn 2, chúng không bao giờ vào huấn luyện nên điểm là điểm "
      "ngoài mẫu trực tiếp.")
    p("Mọi hiệu số trong bài được tính trên số chưa làm tròn rồi mới làm tròn tới ba chữ số thập phân, nên có thể "
      "lệch 0,001 so với phép trừ hai số đã làm tròn in trong bảng.")
    h3("Hành trình cải tiến và các thí nghiệm giai đoạn 1", "hanhtrinh")
    p("{h:hanhtrinh} tóm tắt các bước. Mỗi bước chỉ đổi một thứ. Dùng cả ba mặt phẳng, thêm nhãn yếu cho "
      f"{so(n_khong)} ca, rồi thay từ điển luật bằng nhãn LLM đều tăng điểm rõ rệt. Bộ gộp 5 head từng đạt "
      f"{f(ce['cv_cu_bao_cao'])} theo cách đo cũ, nhưng khi kiểm tra lại cách đo, nhóm tìm ra hai lỗi: (1) lúc đo, mỗi "
      "fold chọn epoch có AUC cao nhất ngay trên các ca đang chấm; (2) lúc huấn luyện mô hình cuối, nhãn mềm khiến hàm "
      "AUC trả NaN nên chương trình âm thầm chuyển sang chọn theo loss và huấn luyện tới khoảng epoch 80, trong khi "
      "head đạt đỉnh quanh epoch 5 rồi giảm dần.")
    p(f"Cách sửa: chốt {ce['epoch_chot']} epoch, chọn bằng 10% ca nhãn LLM giữ riêng, không nhìn ca có nhãn bác sĩ, và "
      f"gộp 3 seed. Điểm đo lại đúng cách của giai đoạn 1 là {f(D['seed']['gop'])} {ci(D['seed']['ci_gop'])}. "
      f"Giai đoạn 2 tăng lên {f(cn['auc'])} với 2 CNN và {f(g6['auc'])} với bản cuối 6 CNN.")
    K.append(("hinh", "hanhtrinh", H["hanh_trinh"], 14.5,
              "Macro AUC qua từng bước (cột xám: đo theo cách cũ, chỉ để so các bước)"))
    # --- bang ablation giai doan 1: uu tien reports/*.json, doi chieu voi khoi D cua slide
    J = lambda ten: json.loads((REPO / "reports" / f"{ten}.json").read_text(encoding="utf-8"))
    j10, j5, j9, j11, j11ck, j12, j10e = (J("day10a_label_source"), J("day5_summary_dinov2_vits14_224"),
                                          J("day9_finetune"), J("day11_mat_phang"), J("day11_ck_label_source"),
                                          J("day12_b336_label_source"), J("day10_error_analysis"))
    nn2 = D["nguon_nhan"]
    for a, b, ten in ((j10["A_gold_only"], nn2["A"], "A"), (j10["B_tu_dien"], nn2["B"], "B"),
                      (j10["D_llm"], nn2["D"], "D"), (j10["E_llm_bit"], nn2["E"], "E"),
                      (j5["macro_auc"], j10["A_gold_only"], "day5"), (j10e["macro_auc"], j10["D_llm"], "day10"),
                      (j9["dong_bang"], j10["A_gold_only"], "day9"), (j11["head_chung"], j11ck["D_llm"], "day11")):
        if abs(a - b) > 5e-4:
            raise SystemExit(f"Hai nguon so giai doan 1 lech nhau ({ten}): {a} vs {b}")
    cvc = {t["ten"]: t for t in D["thanh_phan"]}
    for ten, v in (("mp_sagittal", j11["tung_mat_phang"]["sagittal"]), ("mp_axial", j11["tung_mat_phang"]["axial"]),
                   ("mp_coronal", j11["tung_mat_phang"]["coronal"]), ("chung_s224", j11ck["D_llm"]),
                   ("chung_b336", j12["D_llm"])):
        if abs(cvc[ten]["cv_cu"] - v) > 5e-4:
            raise SystemExit(f"Diem cu {ten} trong slide lech json")
    p("{b:ablation} ghi lại các thí nghiệm của giai đoạn 1 bằng số, mỗi dòng đổi đúng một yếu tố so với dòng gốc. "
      "Các số này đo theo cách cũ (chọn epoch trên chính ca chấm), nên đều lạc quan; chúng chỉ dùng để so các dòng "
      f"với nhau, không so với giai đoạn 2. Bảng cho thấy ba điều. Thứ nhất, thêm nhãn yếu cho {so(n_khong)} ca giúp "
      "nhiều hơn mọi thay đổi về mô hình. Thứ hai, nhãn mềm tốt hơn nhãn làm tròn, vì nó giữ được mức độ chắc chắn "
      "của báo cáo. Thứ ba, tinh chỉnh DINOv2 trên 58 ca không cho cải thiện rõ (khoảng tin cậy chứa 0) và backbone "
      "lớn hơn cho điểm thấp hơn, nên nhóm giữ DINOv2 ViT-S/14 đóng băng và dồn sức vào nhãn.")
    K.append(("bang", "ablation", "Thí nghiệm giai đoạn 1 trên 58 ca bác sĩ (cách đo cũ)",
              ["Thí nghiệm (đổi một yếu tố)", "Macro AUC", "So sánh, KTC 95%"], [
        ["Chỉ 58 ca bác sĩ, DINOv2 ViT-S/14 đóng băng, gom trung bình", f(j10["A_gold_only"]), ci(j5["ci95"])],
        ["Như trên nhưng tinh chỉnh (fine-tune) DINOv2", f(j9["fine_tune"]),
         f"hiệu số {ci_dau(j9['ci95'])}, chưa kết luận được"],
        [f"Thêm nhãn từ điển luật cho {so(n_khong)} ca", f(j10["B_tu_dien"]), "so với dòng 1"],
        ["Thay nhãn từ điển luật bằng nhãn LLM mềm", f(j10["D_llm"]),
         f"hơn từ điển luật {ci_dau(j10['ci95'])}; KTC điểm {ci(j10e['ci95'])}"],
        ["Nhãn LLM làm tròn thành 0/1", f(j10["E_llm_bit"]),
         f"kém nhãn mềm, hiệu số {ci_dau(j10['tach_nguyen_nhan']['D-E']['ci95'])}"],
        ["Attention riêng từng bệnh (head chung 3 mặt phẳng)", f(j11ck["D_llm"]), "gốc của các dòng dưới"],
        ["Head riêng: chỉ Sagittal / chỉ Axial / chỉ Coronal",
         " / ".join(f(j11["tung_mat_phang"][k]) for k in ("sagittal", "axial", "coronal")), "từng mặt phẳng"],
        ["Gộp 3 head riêng từng mặt phẳng", f(j11["gop_ba_head_rieng"]),
         f"so với head chung {ci_dau(j11['ci95_rieng_tru_chung'])}"],
        ["Backbone ViT-B/14 ở 336 px thay ViT-S/14 ở 224 px", f(j12["D_llm"]), "kém hơn, chậm hơn"],
        ["Gộp 5 head (bản nộp cũ)", f(ce["cv_cu_bao_cao"]), "đo theo cách cũ, lạc quan"],
    ], [7.4, 2.6, 6.0]))
    p("Sau khi tìm ra lỗi chọn epoch, nhóm đo lại từng head với epoch chốt 9; {b:dolai} so điểm trước và sau khi "
      "sửa cách đo.")
    ten5 = {"mp_sagittal": "Chỉ Sagittal", "mp_axial": "Chỉ Axial", "mp_coronal": "Chỉ Coronal",
            "chung_s224": "Ba mặt phẳng, ViT-S/14 ở 224 px", "chung_b336": "Ba mặt phẳng, ViT-B/14 ở 336 px"}
    rows = [[ten5[t["ten"]], f(t["cv_cu"]), f(t["cv_chot"]), "−" + f(t["cv_cu"] - t["cv_chot"])] for t in D["thanh_phan"]]
    rows += [["**Gộp 5 head, 1 seed (lần huấn luyện lại)**", f(ce["cu"]), f(ce["chot"]), "−" + f(ce["cu"] - ce["chot"])],
             [f"**Gộp 5 head × {D['seed']['n']} seed (bản giai đoạn 1)**", "–", f"**{f(D['seed']['gop'])}**",
              ci(D["seed"]["ci_gop"])]]
    K.append(("bang", "dolai", "Điểm từng head giai đoạn 1: cách đo cũ và đo lại (epoch chốt 9)",
              ["Head", "Cách đo cũ", "Đo lại", "Chênh lệch / KTC"], rows, [7.0, 2.6, 2.4, 4.0]))
    p("Mọi head đều giảm điểm khi đo lại, từ "
      f"{f(min(t['cv_cu'] - t['cv_chot'] for t in D['thanh_phan']))} đến "
      f"{f(max(t['cv_cu'] - t['cv_chot'] for t in D['thanh_phan']))}. Mức giảm này chủ yếu là phần lạc quan do chọn "
      "epoch trên tập chấm, đúng như cảnh báo ở mục {m:danhgia}.")
    p(f"Ở dòng gộp 5 head, cột cách đo cũ ghi {f(ce['cu'])}, không phải {f(ce['cv_cu_bao_cao'])} của bản nộp cũ ở "
      "{b:ablation}. Hai số dùng cùng cách đo nhưng đến từ hai lần huấn luyện khác nhau. Số "
      f"{f(ce['cv_cu_bao_cao'])} gộp dự đoán ngoài fold mà các head ở cột cách đo cũ đã ghi lúc làm thí nghiệm. Số "
      f"{f(ce['cu'])} đến từ lần huấn luyện lại 5 head với seed 42, lần này ghi dự đoán ở mọi epoch, rồi áp lại đúng "
      "cách chọn epoch cũ cho từng fold; cột đo lại của bảng cũng lấy từ lần huấn luyện này. Mỗi fold chỉ có 11–12 "
      "ca, nên epoch được chọn thay đổi giữa hai lần chạy và điểm thay đổi theo; GPU cũng không cho kết quả tất định. "
      "Vì vậy chênh lệch ở từng head gồm cả phần lạc quan do chọn epoch lẫn dao động giữa hai lần chạy.")

    h3("Quá trình huấn luyện giai đoạn 2", "quatrinh")
    vl = [max(e["val_llm_ema"] for e in r["epoch"]) - r["epoch"][-1]["val_llm_ema"] for r in NK]
    gl = [max(e["gold_ema"] for e in r["epoch"]) - r["epoch"][-1]["gold_ema"] for r in NK]
    ls0 = [r["epoch"][0]["loss"] for r in NK]
    ls1 = [r["epoch"][-1]["loss"] for r in NK]
    p(f"{{h:huanluyen}} vẽ quá trình huấn luyện của 6 mô hình theo nhật ký ghi mỗi epoch. Loss huấn luyện giảm từ "
      f"{f(min(ls0), 2)}–{f(max(ls0), 2)} ở epoch 1 xuống {f(min(ls1), 2)}–{f(max(ls1), 2)} ở epoch 12. Loss không "
      "về gần 0 vì nhãn là nhãn mềm: với nhãn 0,5, giá trị nhỏ nhất của binary cross-entropy vẫn là log 2. Hai mô "
      "hình nhãn tự gán có loss thấp hơn vì bộ nhãn này nghiêng về 0 hoặc 1 nhiều hơn, nên loss của hai bộ nhãn "
      "không so trực tiếp được.")
    p(f"AUC trên {r0['n_val']} ca nhãn LLM giữ lại tăng nhanh trong 4–5 epoch đầu rồi phẳng; epoch 12 thấp hơn đỉnh "
      f"của chính lần chạy đó nhiều nhất {f(max(vl))}. AUC trên ca bác sĩ (chỉ ghi lại, không dùng để chọn) đi cùng "
      f"chiều, và epoch 12 thấp hơn đỉnh nhiều nhất {f(max(gl))}. Như vậy chốt epoch cuối từ trước gần như không mất "
      "điểm, và không cần nhìn ca bác sĩ để chọn epoch. Ở epoch 1, AUC của trọng số EMA thấp hơn trọng số thô vì EMA "
      "còn mang nhiều trọng số khởi tạo; tới epoch 12 thì EMA nhỉnh hơn ở cả 6 lần chạy. Kết quả cuối của từng "
      "lần chạy nằm ở {b:sauModel}.")
    K.append(("hinh", "huanluyen", H["huan_luyen"], 16.0,
              "Quá trình huấn luyện 6 mô hình CNN 2.5D theo epoch (nét đứt: nhãn tự gán)"))
    rows = [[f"#{r['so']}", TEN_MH[r["backbone"]], str(r["seed_mh"]),
             "Công khai" if r["nhan"] == "cong_khai" else "Tự gán", f(r["auc"]), ci(r["ci"]),
             f(r["gio"], 2), f(float(np.median([e["phut_epoch"] for e in r["epoch"]])), 1)] for r in NK]
    K.append(("bang", "sauModel", "Sáu mô hình CNN 2.5D của bản cuối (trọng số EMA ở epoch 12)",
              ["#", "Backbone", "Seed", "Nhãn LLM", "AUC", "KTC 95%", "Giờ huấn luyện", "Phút/ epoch"], rows,
              [0.9, 4.2, 1.3, 2.0, 1.4, 3.2, 1.5, 1.5]))
    p(f"{{b:sauModel}} cho thấy AUC từng mô hình nằm trong khoảng {f(min(r['auc'] for r in NK))}–"
      f"{f(max(r['auc'] for r in NK))} và các khoảng tin cậy chồng lên nhau nhiều, nên chưa phân định được mô hình "
      f"đơn nào tốt hơn. EfficientNetV2-B2 nhanh gần gấp đôi EfficientNet-B3 ({f(min(gio['tf_efficientnetv2_b2']), 2)}–"
      f"{f(max(gio['tf_efficientnetv2_b2']), 2)} giờ so với {f(min(gio['efficientnet_b3']), 2)}–"
      f"{f(max(gio['efficientnet_b3']), 2)} giờ cho 12 epoch, mỗi GPU T4 một mô hình) mà không kém hơn rõ rệt. Thời "
      "gian mỗi epoch gồm cả bước chấm tập theo dõi.")
    h3("Giai đoạn 2 so với giai đoạn 1", "gd2so")
    mh = cn["mo_hinh"]
    p("{b:gd2} đặt mô hình giai đoạn 2 cạnh mô hình giai đoạn 1 trên cùng 58 ca có nhãn bác sĩ.")
    K.append(("bang", "gd2", "So sánh giai đoạn 2 và giai đoạn 1", ["Mô hình", "Macro AUC", "KTC 95%"], [
        ["EfficientNet-B3, seed 42", f(mh[0]["auc"]), ci(mh[0]["ci"])],
        ["EfficientNetV2-B2, seed 7", f(mh[1]["auc"]), ci(mh[1]["ci"])],
        ["**CNN 2.5D, gộp 2 mô hình**", f"**{f(cn['auc'])}**", ci(cn["ci"])],
        ["DINOv2 đóng băng, 5 head × 3 seed", f(D["seed"]["gop"]), ci(D["seed"]["ci_gop"])],
        ["Gộp 50/50 CNN + DINOv2 (chốt trước)", f(cn["gop_50_50"]["auc"]), ci(cn["gop_50_50"]["ci"])],
    ], [8.0, 3.5, 4.5]))
    p(f"CNN hơn DINOv2 {f(cn['chenh']['chenh'])}, khoảng tin cậy bắt cặp {ci_dau(cn['chenh']['ci'])} không chứa 0, nên "
      f"đây là chênh lệch thật dù chỉ có {du['n_gold']} ca ({{b:gd2}}). Phép gộp 50/50 với DINOv2 cũng được chốt "
      "trước, nhưng lại kéo điểm xuống vì DINOv2 yếu hơn quá xa; kết quả này vẫn được báo cáo đúng như số đo.")
    h3("So sánh ba nguồn nhãn", "nguonnhan")
    rows = []
    for k in ("cong_khai", "tu_gan", "tu_dien"):
        n = llm[k]
        rows.append([n["ten"].replace("gắn", "gán").replace("Từ điển tự viết", "Từ điển luật"), f(n["macro_auc"]), ci(n["ci"]), pt(n["nguong_05"]["khop"]),
                     pt(n["nguong_05"]["do_nhay"]), pt(n["nguong_05"]["do_dac_hieu"])])
    p("{b:nhan} so ba nguồn nhãn yếu trực tiếp với nhãn bác sĩ: AUC khi coi nhãn yếu là điểm dự đoán, và mức khớp, "
      "độ nhạy, độ đặc hiệu khi cắt nhãn ở 0,5.")
    K.append(("bang", "nhan", f"Nhãn yếu so với nhãn bác sĩ trên {du['n_gold']} ca",
              ["Nguồn nhãn", "AUC", "KTC 95%", "Khớp ở ngưỡng 0,5", "Độ nhạy", "Độ đặc hiệu"], rows,
              [4.4, 1.7, 3.2, 2.4, 2.0, 2.3]))
    tg = llm["tu_gan"]["tung_benh"]; ck = llm["cong_khai"]["tung_benh"]
    p(f"Không nguồn nhãn nào đúng 100%: cả hai bộ LLM khớp bác sĩ khoảng 81% số ô ({{b:nhan}}). Nhãn tự gán kém bộ "
      f"công khai {f(-D['llm']['tu_gan_tru_cong_khai']['chenh'])}, khoảng tin cậy bắt cặp "
      f"{ci_dau(D['llm']['tu_gan_tru_cong_khai']['ci'])}, chủ yếu ở viêm màng hoạt dịch ({f(tg['Synovitis'])} so với "
      f"{f(ck['Synovitis'])}) và dập xương ({f(tg['Contusion'])} so với {f(ck['Contusion'])}); nhưng hơn từ điển luật "
      f"{f(D['llm']['tu_gan_tru_tu_dien']['chenh'])}. Trên {so(hk['n_ca'])} ca không có nhãn bác sĩ, hai bộ LLM khớp "
      f"nhau ở {pt(hk['khop_nguong_05'])} số ô. Dù vậy, bản gộp 2 CNN huấn luyện bằng nhãn tự gán lại "
      f"đạt {f(g2t['auc'])}, ngang bản gộp 2 CNN cùng cấu hình dùng nhãn công khai ({f(g2c['auc'])}; hiệu số "
      f"{ci_dau(ss['gop_2_cnn_tu_gan']['ci'])} chứa 0). Ít nhất trong thí nghiệm này, chất lượng nhãn đo trực tiếp "
      "chưa phản ánh hết chất lượng mô hình huấn luyện từ nó.")
    p(f"Nhóm so tiếp từng bệnh giữa hai bộ LLM trên {so(hk['n_ca'])} ca không có nhãn bác sĩ. Với 10 bệnh, thứ tự ca "
      "của hai bộ gần như trùng nhau (tương quan hạng Spearman từ 0,80 trở lên) và tỷ lệ dương tính chênh dưới 4 "
      f"điểm phần trăm, trừ tràn dịch khớp ({pt(hk['ty_le_duong_05']['tu_gan']['Effusion'])} so với "
      f"{pt(hk['ty_le_duong_05']['cong_khai']['Effusion'])}). Hai bệnh lệch rõ là gãy xương và nhất là viêm màng hoạt "
      f"dịch (tương quan {f(hk['tuong_quan_hang']['Synovitis'])}): bộ tự gán cho "
      f"{pt(hk['ty_le_duong_05']['tu_gan']['Synovitis'])} số ca là dương tính, bộ công khai chỉ "
      f"{pt(hk['ty_le_duong_05']['cong_khai']['Synovitis'])}. Ranh giới của bệnh này không rõ: prompt của nhóm tính cả "
      "dày màng hoạt dịch và viêm mỡ Hoffa, còn bộ công khai không công bố định nghĩa, nên hai LLM có thể hiểu khác "
      "nhau. Đây cũng là bệnh mô hình làm kém nhất (mục {m:cuoi}, {m:phantich}).")
    h3("Mô hình cuối", "cuoi")
    p("{b:cuoi} ghi kết quả của mô hình cuối và của các nhóm mô hình con được chốt trước để báo cáo kèm.")
    K.append(("bang", "cuoi", "Kết quả mô hình cuối và các nhóm báo cáo kèm (đều chốt trước)",
              ["Nhóm mô hình", "Macro AUC", "KTC 95%"], [
                  ["**Gộp 6 CNN (mô hình chính)**", f"**{f(g6['auc'])}**", ci(g6["ci"])],
                  ["Gộp 4 CNN nhãn công khai (#1–#4)", f(g4["auc"]), ci(g4["ci"])],
                  ["Gộp 2 CNN nhãn tự gán (#5–#6)", f(g2t["auc"]), ci(g2t["ci"])],
                  ["Gộp 2 CNN nhãn công khai (#1–#2, mốc cũ)", f(g2c["auc"]), ci(g2c["ci"])],
              ], [8.0, 3.5, 4.5]))
    p(f"Mô hình cuối gộp theo hạng 6 CNN đạt macro AUC {f(g6['auc'])} {ci(g6['ci'])} ({{b:cuoi}}), hơn mốc 2 CNN "
      f"{f(ss['gop_6_cnn']['chenh'])} với khoảng tin cậy bắt cặp {ci_dau(ss['gop_6_cnn']['ci'])}. Mức tăng nhỏ: "
      "khoảng tin cậy chỉ vừa không chứa 0. Không mô hình nào bị loại vì điểm thấp.")
    p("{b:tungbenh} và {h:tungbenh} so từng bệnh. Mức tăng lớn nhất so với giai đoạn 1 nằm ở các tổn thương nhỏ, khu "
      f"trú trên vài lát: dây chằng chéo trước ({f(dino['ACL'])} → {f(tb['ACL'])}), dập xương và "
      "dây chằng bên trong. Giả thuyết của nhóm là đặc trưng học từ ảnh thường không nhìn ra các tổn thương này, còn CNN "
      "huấn luyện trên MRI thì học được; giả thuyết này chưa được kiểm chứng riêng. Viêm màng hoạt dịch vẫn là bệnh "
      f"yếu nhất ({f(tb['Synovitis'])}).")
    K.append(("hinh", "tungbenh", H["tung_benh"], 15.0, "AUC từng bệnh: DINOv2 đóng băng so với mô hình cuối"))
    kb, tt_ = T["ktc_benh"], T["pt"]["tap_trung"]
    rows = [[TEN_VI[k], str(duong[k]), f(dino[k]), f(cnn2[k]), f(tb[k]), ci(kb[k]), pt(tt_[k])]
            for k in TEN_VI]
    K.append(("bang", "tungbenh", ("AUC từng bệnh qua các giai đoạn, KTC 95% của mô hình cuối và mức tập trung chú ý "
              "(mục {m:phantich})"), ["Bệnh", "Số ca dương", "DINOv2 (GĐ 1)", "2 CNN", "6 CNN (cuối)", "KTC 95%",
                                       "Chú ý top 5"], rows, [3.2, 1.7, 2.2, 1.8, 1.8, 3.5, 1.8]))
    p(f"Khoảng tin cậy từng bệnh rộng hơn nhiều so với macro AUC, nhất là ở bệnh ít ca dương: dây chằng bên trong "
      f"chỉ có {duong['MCL']} ca dương nên khoảng là {ci(kb['MCL'])}. Dù vậy, cận dưới của dây chằng chéo trước "
      f"({f(kb['ACL'][0])}) và dây chằng bên trong ({f(kb['MCL'][0])}) vẫn cao hơn điểm giai đoạn 1 của hai bệnh này "
      f"({f(dino['ACL'])} và {f(dino['MCL'])}). Ngược lại, khoảng của viêm màng hoạt dịch {ci(kb['Synovitis'])} và "
      f"thoái hoá khoang ngoài {ci(kb['Lateral OA'])} rộng tới mức chưa nói được hai bệnh này đứng ở đâu.")
    p("{h:roc} vẽ đường cong ROC của mô hình cuối cho từng bệnh {r:fawcett}. Mỗi điểm trên đường cong ứng với một "
      "ngưỡng: trục ngang là tỷ lệ ca âm tính bị báo nhầm, trục dọc là tỷ lệ ca dương tính được phát hiện. Với thoái "
      "hoá khoang trong và nang Baker, mô hình phát hiện phần lớn ca dương tính trước khi báo nhầm ca nào. Đường cong "
      "của viêm màng hoạt dịch nằm gần đường chéo hơn hẳn, khớp với AUC thấp nhất. Các đường cong có dạng bậc thang "
      f"vì mỗi bệnh chỉ có {min(duong.values())}–{max(duong.values())} ca dương tính.")
    K.append(("hinh", "roc", H["roc"], 15.5, "Đường cong ROC từng bệnh của mô hình cuối trên 58 ca có nhãn bác sĩ"))
    ap = NG["ap"]
    if any(abs(ap[k]["nen"] - duong[k] / du["n_gold"]) > 1e-9 for k in ap):
        raise SystemExit("Muc nen PR-AUC lech so ca duong")
    tile = {k: v["ap"] / v["nen"] for k, v in ap.items()}
    k_ap, k_ti = min(ap, key=lambda k: ap[k]["ap"]), min(tile, key=tile.get)
    ten_ = lambda k: TEN_VI[k].split(" (")[0].lower()
    p("Với bệnh ít ca dương, AUC có thể cao trong khi trong nhóm ca mô hình xếp lên đầu vẫn lẫn nhiều ca lành. PR-AUC "
      "bổ sung góc nhìn này: nó là diện tích dưới đường cong giữa giá trị dự đoán dương (precision, TP / (TP + FP)) "
      "và độ nhạy, tính bằng average precision của scikit-learn {r:sklearn}. Mức của một mô hình đoán mò không phải "
      "0,5 như AUC mà bằng tỷ lệ ca dương tính của chính bệnh đó, nên PR-AUC hữu ích khi dữ liệu mất cân bằng và phải "
      "được đọc so với mức nền này. {b:prauc} ghi PR-AUC từng bệnh của mô hình cuối.")
    rows = [[TEN_VI[k].split(" (")[0], str(duong[k]), f(ap[k]["nen"]), f(ap[k]["ap"]), f(tile[k], 1)] for k in TEN_VI]
    rows.append(["**Trung bình 12 bệnh**", "", f(NG["nen_macro"]), f"**{f(NG['ap_macro'])}**", ""])
    K.append(("bang", "prauc", "PR-AUC (average precision) từng bệnh của mô hình cuối so với mức nền",
              ["Bệnh", "Số ca dương", "Mức nền (tỷ lệ dương)", "PR-AUC", "Gấp mức nền (lần)"], rows,
              [5.0, 2.2, 3.2, 2.4, 3.2]))
    if min(tile.values()) <= 1:
        raise SystemExit("Co benh PR-AUC khong vuot muc nen - sua cau nhan xet")
    p(f"PR-AUC trung bình là {f(NG['ap_macro'])}, so với mức nền trung bình {f(NG['nen_macro'])}, và cả 12 bệnh đều "
      f"vượt mức nền ({{b:prauc}}). {TEN_VI[k_ap].split(' (')[0]} có PR-AUC thấp nhất ({f(ap[k_ap]['ap'])}); bệnh "
      f"này chỉ có {duong[k_ap]} ca dương, mức nền {f(ap[k_ap]['nen'])}, nên tính theo tỷ lệ vẫn gấp "
      f"{f(tile[k_ap], 1)} lần mức nền. {TEN_VI[k_ti].split(' (')[0]} chỉ gấp {f(tile[k_ti], 1)} lần mức nền "
      f"({f(ap[k_ti]['ap'])} so với {f(ap[k_ti]['nen'])}), thấp nhất theo tỷ lệ này, khớp với việc {ten_(k_ti)} cũng "
      "là bệnh có AUC thấp nhất. Bảng chưa kèm khoảng tin cậy.")
    if k_ti != min(tb, key=tb.get):
        raise SystemExit("Benh gap muc nen it nhat khong con la benh AUC thap nhat - sua cau")

    h3("Độ nhạy và độ đặc hiệu ở ngưỡng minh hoạ", "nguong")
    if not (duong["Effusion"] == max(duong.values()) and duong["MCL"] == min(duong.values())
            and tb["Synovitis"] == min(tb.values())):
        raise SystemExit("Cac benh chon cho ma tran nham lan khong con dung ly do da ghi")
    tb5, tb6 = NG["tb5"], NG["tb6"]
    p("AUC không cần ngưỡng, nhưng một công cụ hỗ trợ đọc ảnh cuối cùng phải nói \"có\" hoặc \"không\". Để minh hoạ, "
      "nhóm đặt ngưỡng 0,5 cho mọi bệnh. Gộp theo hạng không cho xác suất, nên mục này dùng trung bình xác suất của "
      f"6 CNN; cách tính này đạt macro AUC {f(tb6['auc'])} {ci(tb6['ci'])}, gần với {f(g6['auc'])} của gộp theo hạng. "
      f"Web demo lấy trung bình xác suất của 5 CNN (mục {{m:gioithieuht}}) và đạt {f(tb5['auc'])} {ci(tb5['ci'])}; "
      f"hiệu số so với gộp hạng 6 CNN có khoảng tin cậy bắt cặp {ci_dau(tb5['chenh_ci'])}"
      f"{' chứa 0, tức hai bản ngang nhau' if tb5['chenh_ci'][0] < 0 < tb5['chenh_ci'][1] else ''}. {{b:nguong}} "
      "ghi kết quả cho từng bệnh.")
    rows = [[TEN_VI[k].split(" (")[0], str(duong[k]), str(b["tp"] + b["fp"]), pt(b["nhay"]), pt(b["dac_hieu"])]
            for k, b in NG["benh"].items()]
    rows.append(["**Trung bình 12 bệnh**", "", "", f"**{pt(NG['tb_nhay'])}**", f"**{pt(NG['tb_dac_hieu'])}**"])
    K.append(("bang", "nguong", "Độ nhạy và độ đặc hiệu ở ngưỡng minh hoạ 0,5 (trung bình xác suất 6 CNN, chưa hiệu chỉnh)",
              ["Bệnh", "Ca dương (bác sĩ)", "Ca mô hình báo dương", "Độ nhạy", "Độ đặc hiệu"], rows,
              [5.0, 2.6, 2.8, 2.6, 3.0]))
    nhay = {k: b["nhay"] for k, b in NG["benh"].items()}
    dac = {k: b["dac_hieu"] for k, b in NG["benh"].items()}
    kmin, kmax = min(nhay, key=nhay.get), max(nhay, key=nhay.get)
    p(f"Ở ngưỡng 0,5, độ nhạy trung bình là {pt(NG['tb_nhay'])} và độ đặc hiệu trung bình là "
      f"{pt(NG['tb_dac_hieu'])} ({{b:nguong}}). Độ nhạy chênh nhau rất xa giữa các bệnh, từ "
      f"{pt(nhay[kmin])} ({TEN_VI[kmin].split(' (')[0].lower()}) đến {pt(nhay[kmax])} "
      f"({TEN_VI[kmax].split(' (')[0].lower()}), dù AUC của {TEN_VI[kmin].split(' (')[0].lower()} vẫn là "
      f"{f(tb[kmin])}. Nhóm cho rằng vấn đề chủ yếu nằm ở ngưỡng chứ không ở khả năng xếp hạng: mô hình học từ nhãn "
      "LLM, trong đó tỷ lệ dương tính của nhiều bệnh thấp hơn hẳn so với tập bác sĩ (mục {m:ptnhan}), nên xác suất "
      "của các bệnh này bị kéo thấp và ít ca vượt 0,5. Xác suất chưa được hiệu chỉnh {r:guo}, nên ngưỡng 0,5 "
      "chỉ là ngưỡng minh hoạ; muốn dùng thật phải chọn ngưỡng riêng cho từng bệnh trên một tập có nhãn bác sĩ khác "
      "với tập chấm. {h:nhamlan} vẽ ma trận nhầm lẫn của bốn bệnh tiêu biểu.")
    K.append(("hinh", "nhamlan", H["nham_lan"], 15.5,
              "Ma trận nhầm lẫn ở ngưỡng minh hoạ 0,5 cho bốn bệnh (hàng: bác sĩ, cột: mô hình)"))
    bm = NG["benh"]
    p(f"Bốn bệnh trong {{h:nhamlan}} là dây chằng chéo trước (tổn thương khu trú, AUC "
      f"{f(tb['ACL'])}), tràn dịch khớp (phổ biến nhất), dây chằng bên trong (hiếm nhất) và viêm màng hoạt dịch (AUC "
      f"thấp nhất). Với dây chằng chéo trước, mô hình bắt được {bm['ACL']['tp']}/{bm['ACL']['tp'] + bm['ACL']['fn']} "
      f"ca bệnh và chỉ báo nhầm {bm['ACL']['fp']} ca lành. Với viêm màng hoạt dịch, mô hình chỉ bắt được "
      f"{bm['Synovitis']['tp']}/{bm['Synovitis']['tp'] + bm['Synovitis']['fn']} ca bệnh ở ngưỡng này.")

    h3("Phân tích một số ca", "phantich")
    pt_ = T["pt"]
    cb = pt_["ca"][CA_KEM[0]]["benh"]
    xep = sorted(cb, key=lambda b: -b["p"])
    co_benh = [b for b in xep if b["bac_si"]]
    tren = [b for b in xep if not b["bac_si"] and b["p"] > min(x["p"] for x in co_benh)]
    ten = lambda b: TEN_VI[b["ma"]].split(" (")[0].lower()
    p("Macro AUC cho biết mô hình xếp hạng tốt đến đâu, nhưng không cho biết mô hình nhìn vào đâu. Mục này dùng trọng "
      "số chú ý aₖ,ₗ (công thức (2.3)) trên 8 ca có nhãn bác sĩ đã đóng gói cho web demo, chạy đúng đường của ca tải "
      "lên. Tám ca này không vào huấn luyện; số ca quá ít để kết luận chung, nên các nhận xét dưới đây là quan sát, "
      "chưa phải kiểm định. {h:phantich} đặt cạnh nhau hai ca: ca A mô hình làm tốt, ca B mô hình làm kém.")
    K.append(("hinh", "phantich", H["phan_tich_ca"], 13.0,
              "Lát được chú ý nhất và trọng số chú ý trên 72 cửa sổ: ca A (nang Baker) và ca B (viêm màng hoạt dịch)"))
    a_tot = next(b for b in pt_["ca"][CA_TOT[0]]["benh"] if b["ma"] == CA_TOT[1])
    b_kem = next(b for b in cb if b["ma"] == CA_KEM[1])
    p(f"Ca A là ca mẫu 1 trên web: bác sĩ ghi 9 bệnh và mô hình xếp cả 9 vào 9 vị "
      f"trí đầu. Với nang Baker, chú ý dồn vào hai cụm vài lát liền nhau, một ở Sagittal và một ở Coronal (trọng số "
      f"lớn nhất {f(a_tot['lat_chinh']['trong_so'])}, gấp khoảng {round(a_tot['lat_chinh']['trong_so'] * pt_['n_cua_so'])} "
      f"lần mức chia đều), các lát còn lại gần như bằng 0. Ca B là một trong hai ca không được đưa lên web (mục {{m:gioithieuht}}): bác sĩ ghi {len(co_benh)} bệnh "
      f"({', '.join(ten(b) for b in co_benh)}). Mô hình xếp {ten(xep[0])} đầu tiên ({f(xep[0]['p'], 2)}), nhưng đặt "
      f"{len(tren)} bệnh bác sĩ không ghi ({', '.join(ten(b) for b in tren)}) lên trên hai bệnh còn lại. Với viêm màng "
      f"hoạt dịch ({f(b_kem['p'], 2)}), chú ý gần như trải đều trên cả ba mặt phẳng, trọng số lớn nhất chỉ "
      f"{f(b_kem['lat_chinh']['trong_so'])}.")
    p(f"Để xem đây có phải hiện tượng chung không, cột cuối {{b:tungbenh}} đo mức tập trung của chú ý: tỷ trọng của 5 "
      f"cửa sổ được chú ý nhất trong tổng {pt_['n_cua_so']} cửa sổ, trung bình trên 8 ca (nếu chia đều thì là "
      f"{pt(5 / pt_['n_cua_so'])}). Các tổn thương khu trú như rách sụn chêm, dây chằng chéo trước, dập xương và nang "
      "Baker có chú ý tập trung nhất; các bệnh lan rộng như thoái hoá và viêm màng hoạt dịch có chú ý rải hơn. Rải "
      f"không có nghĩa là kém: thoái hoá khoang trong thuộc nhóm rải nhưng có AUC {f(tb['Medial OA'])}, "
      "có lẽ vì dấu hiệu thoái hoá thấy được trên nhiều lát. Viêm màng hoạt dịch vừa có chú ý rải nhất "
      f"({pt(tt_['Synovitis'])}) vừa có AUC thấp nhất, lại là bệnh mà hai bộ nhãn LLM bất đồng nhiều nhất (mục "
      "{m:nguonnhan}). Nhóm cho rằng điểm yếu ở bệnh này đến từ cả nhãn huấn luyện lẫn bản chất lan toả của tổn thương; "
      "tách riêng hai nguyên nhân cần nhãn bác sĩ cho nhiều ca hơn.")
    h3("Các lỗi âm thầm đã phát hiện", "loi")
    p("Nhiều lỗi trong quá trình phát triển không báo ngoại lệ mà chỉ làm sai con số. {b:loi} liệt kê các lỗi "
      "chính và cách nhóm chặn từng lỗi.")
    K.append(("bang", "loi", "Lỗi âm thầm và cách chặn", ["Lỗi", "Dấu hiệu đo được", "Cách chặn"], [
        ["Chia tập theo series", "100% ca kiểm tra có series bên tập huấn luyện", "Chia theo ca; có kiểm thử"],
        ["Báo cáo trùng lặp", "1 ca ngoài tập chấm trùng từng ký tự với 1 ca có nhãn bác sĩ", "Loại khỏi tập huấn luyện"],
        ["Bộ nhãn công khai chép nhãn bác sĩ", "AUC 1,000; nhãn trên tập chấm toàn 0/1",
         "Không dùng; tự dừng khi gặp dấu hiệu này"],
        ["Chọn epoch trên tập chấm", f"Điểm {f(ce['cv_cu_bao_cao'])} đo lại còn {f(D['seed']['gop'])}",
         "Chốt epoch trước, chọn bằng tập nhãn LLM riêng"],
        ["nn.DataParallel chậm", f"{nk['dp_giay']} so với {nk['mot_gpu_giay']} giây/bước", "Mỗi GPU một mô hình"],
    ], [4.6, 6.2, 5.2]))

    # ================================================= CHUONG 3
    h1("PHÂN TÍCH VÀ THIẾT KẾ HỆ THỐNG", "thiet_ke")
    h2("Khảo sát hệ thống", "khaosat")
    p("Hệ thống cần xây dựng là một web demo để minh hoạ mô hình trên ca MRI thật, phục vụ buổi bảo vệ đồ án và "
      "người muốn xem mô hình hoạt động thế nào. Người dùng là sinh viên và giảng viên, không phải bác sĩ dùng trong "
      "lâm sàng; nhóm không khảo sát người dùng bên ngoài. Yêu cầu được rút ra từ mục tiêu của đồ án và từ ràng buộc "
      "của dữ liệu: ảnh y khoa không được gửi ra ngoài máy, và ảnh vào mô hình lúc demo phải giống hệt lúc huấn "
      "luyện. {b:yeucau} liệt kê các yêu cầu.")
    K.append(("bang", "yeucau", "Yêu cầu của web demo", ["Mã", "Yêu cầu", "Cách đáp ứng"], [
        ["CN1", "Chọn một ca mẫu có nhãn bác sĩ và chạy dự đoán", "GET /api/ca-mau, POST /api/du-doan?mau="],
        ["CN2", "Tải lên một ca DICOM (zip hoặc nhiều file) và chạy dự đoán", "POST /api/du-doan (form), tối đa 400 MB"],
        ["CN3", "Xem 12 xác suất xếp giảm dần, so với nhãn bác sĩ nếu có", "Bảng kết quả trên trang"],
        ["CN4", "Xem lát cắt mô hình chú ý nhất cho từng bệnh", "Trọng số chú ý aₖ,ₗ, khung xem lát"],
        ["CN5", "Được báo khi ca thiếu mặt phẳng", "Cảnh báo trên trang, mô hình chạy với mặt phẳng còn lại"],
        ["PCN1", "Ảnh không rời khỏi máy", "Chỉ nghe tại 127.0.0.1; file tạm xoá ngay sau mỗi lượt (trừ zip hỏng, mục {m:kiemthu})"],
        ["PCN2", "Tiền xử lý giống hệt lúc huấn luyện", "Gọi lại đúng hàm đọc ảnh của notebook huấn luyện"],
        ["PCN3", "Phản hồi trong vài giây trên laptop", f"5 CNN nạp sẵn lên GPU; đo ở mục {{m:gioithieuht}}"],
    ], [1.6, 7.4, 7.0]))
    h2("Sơ đồ Use-Case", "usecase")
    p("{h:usecase} là sơ đồ Use-Case của web demo. Hệ thống có một tác nhân là người dùng. Người dùng có thể xem danh "
      "sách ca mẫu, chạy dự đoán trên một ca mẫu, hoặc tải lên ca DICOM của mình. Cả hai cách dự đoán đều bao gồm "
      "(«include») bước đọc, chuẩn hoá ảnh và chạy 5 CNN; ca tải lên còn phải suy ra mặt phẳng và series nhạy dịch "
      "từ header. Cảnh báo thiếu mặt phẳng là phần mở rộng («extend») của việc tải lên, chỉ xuất hiện khi ca thiếu "
      "mặt phẳng. Xem lát cắt được chú ý mở rộng việc xem kết quả. {b:usecasemt} đặc tả ba Use-Case quan trọng nhất "
      "gồm tiền điều kiện, luồng chính, luồng lỗi và hậu điều kiện. Luồng lỗi ghi đúng mã và thông báo máy chủ trả "
      "về khi nhóm gọi thử (mục {m:kiemthu}).")
    K.append(("hinh", "usecase", H["use_case"], 15.0, "Sơ đồ Use-Case của web demo"))
    kiem_nguon("scripts/95_web_demo.py", ["GIOI_HAN_MB = 400", 'status_code=400'])
    kiem_nguon("src/rsna_knee/demo.py", ['len(s["tep"]) < 3'])
    if not (KW["zip_hong"]["http"] == 500 and KW["zip_hong"]["thu_muc_tam_them"] >= 1 and KW["zip_hong"]["rong"]):
        raise SystemExit(f"Ket qua zip hong da doi ({KW['zip_hong']}) - sua lai cac cau ve zip hong")
    uc = [
        ("Dự đoán ca mẫu", [
            ("Tiền điều kiện", "Máy chủ đã khởi động và nạp 5 CNN lên GPU; file zip của ca mẫu có trên máy"),
            ("Luồng chính", "Người dùng chọn ca mẫu → POST /api/du-doan?mau=<mã> → máy chủ đọc zip của ca → tiền xử "
             "lý → chạy 5 CNN → trả JSON"),
            ("Luồng lỗi", f"Mã ca không có: mã {KW['sai_ma']['http']}, \"{KW['sai_ma']['loi']}\""),
            ("Hậu điều kiện", "Trang hiện 12 xác suất xếp giảm dần, nhãn bác sĩ và 3 × 24 lát")]),
        ("Tải lên ca DICOM", [
            ("Tiền điều kiện", "Máy chủ đã khởi động; người dùng có file DICOM MRI hoặc zip DICOM, tổng không quá "
             "400 MB"),
            ("Luồng chính", "Người dùng kéo thả hoặc chọn file → POST /api/du-doan (form) → máy chủ gom file theo "
             "series, suy mặt phẳng, chọn series nhạy dịch → tiền xử lý → chạy 5 CNN → xoá thư mục tạm → trả JSON"),
            ("Luồng lỗi", f"Không có file: mã {KW['khong_file']['http']}, \"{KW['khong_file']['loi']}\" Tổng quá 400 MB: "
             f"mã {KW['qua_400mb']['http']}, \"{KW['qua_400mb']['loi']}\" Không đọc được mặt phẳng nào (không phải "
             f"DICOM, thiếu ImageOrientationPatient hoặc series dưới 3 lát): mã {KW['khong_dicom']['http']}, "
             f"\"{KW['khong_dicom']['loi']}\" Thiếu một hoặc hai mặt phẳng: vẫn chạy, kèm cảnh báo thiếu mặt phẳng. "
             f"Zip hỏng: mã {KW['zip_hong']['http']}, chưa có thông báo riêng."),
            ("Hậu điều kiện", "Trang hiện 12 xác suất và các lát của mặt phẳng có mặt, kèm cảnh báo nếu có; thư mục "
             "tạm đã bị xoá, trừ trường hợp zip hỏng")]),
        ("Xem lát cắt được chú ý", [
            ("Tiền điều kiện", "Trang đang hiện kết quả của một lượt dự đoán"),
            ("Luồng chính", "Người dùng chọn một bệnh trong bảng → trang chuyển tới mặt phẳng và lát có trọng số chú "
             "ý lớn nhất của bệnh đó, không gọi lại máy chủ"),
            ("Luồng lỗi", "Mặt phẳng bị thiếu: nút của mặt phẳng đó bị làm mờ và không bấm được"),
            ("Hậu điều kiện", "Khung xem lát và biểu đồ chú ý hiển thị theo bệnh đang chọn")]),
    ]
    K.append(("bang", "usecasemt", "Đặc tả các Use-Case chính", ["Use-Case", "Mục", "Đặc tả"],
              [[ten if i == 0 else "", m, n] for ten, dong in uc for i, (m, n) in enumerate(dong)],
              [3.0, 2.8, 10.2]))
    h2("Kiến trúc hệ thống", "kientrucweb")
    p("Web demo gồm ba lớp ({h:webkt}). Lớp giao diện là một trang HTML tĩnh chạy trên trình duyệt. Lớp máy chủ là "
      "ứng dụng FastAPI {r:fastapi} chỉ nghe tại địa chỉ 127.0.0.1:8790, nên máy khác trong mạng không gọi được. Lớp "
      "suy luận nạp sẵn 5 mô hình CNN lên GPU khi khởi động và làm ba việc: gom file theo series và xác định mặt "
      "phẳng, đọc và chuẩn hoá ca, chạy mô hình rồi đóng gói kết quả. Bước đọc và chuẩn hoá gọi lại đúng hàm tiền xử "
      "lý của notebook huấn luyện (nạp trực tiếp từ file mã, không chép lại), để ảnh vào mô hình lúc demo giống hệt "
      "lúc huấn luyện.")
    K.append(("hinh", "webkt", H["web_kien_truc"], 14.0, "Kiến trúc ba lớp của web demo"))
    p("Ca tải lên không có bảng train_series.csv như lúc huấn luyện, nên lớp suy luận tự suy ra hai thông tin từ "
      "header DICOM. Mặt phẳng được tính từ trường ImageOrientationPatient: tích có hướng của hai vector hướng hàng và "
      "cột cho pháp tuyến của lát, trục có thành phần lớn nhất là mặt phẳng. Series nhạy dịch được đoán từ mô tả "
      "series (chứa T2, PD, STIR, FS, SPAIR… thì cộng điểm, chứa T1 thì trừ điểm) và xếp lên trước. Thiếu mặt phẳng "
      "nào thì trang hiện cảnh báo, mô hình vẫn chạy với các mặt phẳng còn lại. File tải lên nằm trong thư mục tạm "
      "và bị xoá ngay khi xử lý xong, kể cả khi bước đọc ảnh hoặc chạy mô hình báo lỗi. Kiểm thử ở mục {m:kiemthu} "
      f"tìm ra một ngoại lệ: file zip hỏng làm máy chủ trả mã {KW['zip_hong']['http']} và để lại một thư mục tạm "
      "rỗng; lỗi này chưa được sửa.")
    h2("Luồng một lượt dự đoán và API", "luong")
    p("{h:webtt} vẽ một lượt dự đoán. Máy chủ chạy lần lượt 5 mô hình trên cùng một khối ảnh, lấy sigmoid của logit "
      "rồi lấy trung bình xác suất của 5 mô hình; trọng số chú ý cũng được lấy trung bình. Gộp theo hạng như khi chấm "
      "(mục {m:gop}) không dùng được ở đây vì chỉ có một ca. Kết quả gửi về gồm cả các lát sau chuẩn hoá (ảnh JPEG mã "
      "hoá base64), nên người xem thấy đúng ảnh mô hình đã nhận. {b:api} liệt kê ba địa chỉ của máy chủ.")
    K.append(("hinh", "webtt", H["web_tuan_tu"], 15.0, "Trình tự xử lý một lượt dự đoán"))
    K.append(("bang", "api", "Các API của máy chủ web demo", ["Phương thức, đường dẫn", "Đầu vào", "Đầu ra"], [
        ["GET /", "Không", "Trang giao diện HTML"],
        ["GET /api/ca-mau", "Không", "Danh sách 6 ca mẫu: mã, tên, số bệnh và tên bệnh bác sĩ ghi nhận"],
        ["POST /api/du-doan", "Mã ca mẫu (?mau=), hoặc form nhiều file DICOM hay zip, tối đa 400 MB",
         ("JSON: 12 bệnh (xác suất trung bình, xác suất từng mô hình, nhãn bác sĩ nếu có, trọng số chú ý 3 × 24, lát "
          "chính), 3 × 24 lát JPEG, cảnh báo, thời gian suy luận. Lỗi đầu vào trả mã 400 kèm lời giải thích")],
    ], [3.8, 5.2, 7.0]))

    # ================================================= CHUONG 4
    h1("HỆ THỐNG PHÁT HIỆN BẤT THƯỜNG ĐẦU GỐI TRÊN ẢNH MRI", "he_thong")
    h2("Môi trường xây dựng hệ thống", "moitruong")
    p("Hệ thống được phát triển trên hai môi trường. Laptop của nhóm có GPU RTX 4060 8 GB, chạy Ubuntu trong WSL; "
      "phần giai đoạn 1, đánh giá, dựng báo cáo và web demo chạy ở đây. Phần đọc ảnh, trích đặc trưng và huấn luyện "
      "CNN chạy trên notebook GPU đám mây miễn phí với 2 GPU T4 16 GB, mỗi lần chạy tối đa 12 giờ, vì toàn bộ ảnh "
      f"({nk['dung_luong_gb']} GB) không tải về máy được (mục {{m:thuthap}}). Mã nguồn chia thành các script đánh số "
      "theo thứ tự chạy, mọi số liệu trong báo cáo được tính lại từ file kết quả.")
    h2("Giới thiệu công cụ", "congcu")
    p("Hệ thống chỉ dùng công cụ và thư viện mã nguồn mở. {b:congcu} liệt kê các công cụ chính và vai trò của từng "
      "thứ trong hệ thống.")
    K.append(("bang", "congcu", "Công cụ và thư viện chính", ["Công cụ", "Dùng để"], [
        ["Python 3.12, uv {r:uv}", "Ngôn ngữ chính; quản lý môi trường và thư viện, khoá phiên bản"],
        ["PyTorch {r:pytorch}", "Xây dựng và huấn luyện mô hình, chạy trên GPU"],
        ["timm {r:timm}", "Backbone EfficientNet, EfficientNetV2 kèm trọng số ImageNet"],
        ["pydicom {r:pydicom}", "Đọc file DICOM và header"],
        ["scikit-learn {r:sklearn}", "Tính AUC, đường cong ROC"],
        ["FastAPI {r:fastapi}", "Máy chủ web demo và các API"],
        ["pytest", "Kiểm thử tự động"],
    ], [5.0, 11.0]))
    h2("Giới thiệu hệ thống", "gioithieuht")
    ca_ = MW["ca"]
    if CA_KEM[0] not in MW["bo"] or CA_TOT[0] != MW["hien"][0]:
        raise SystemExit("Ca A / ca B cua muc phan tich khong con khop danh sach ca mau tren web")
    p("Nhóm đóng gói 8 ca có nhãn bác sĩ (mục {m:thuthap}), nhưng trang chỉ hiện 6 ca. Sáu ca này được chọn để minh "
      "hoạ: với mỗi ca, trung bình 5 CNN xếp phần lớn số bệnh bác sĩ ghi nhận vào nhóm N bệnh có xác suất cao nhất "
      "(N là số bệnh bác sĩ ghi nhận), cụ thể "
      f"{', '.join(str(ca_[k]['trung']) + '/' + str(ca_[k]['n']) for k in MW['hien'])} bệnh theo thứ tự hiện trên trang. "
      "Hai ca còn lại không được đưa lên web vì mô hình chỉ xếp được "
      f"{' và '.join(str(ca_[k]['trung']) + '/' + str(ca_[k]['n']) for k in MW['bo'])} bệnh vào nhóm đầu; ca B ở "
      "mục {m:phantich} là một trong hai ca này. Vì được chọn như vậy, các ca mẫu không đại diện cho kết quả chung ở "
      "mục {m:thucnghiem}. Không ca mẫu nào nằm trong tập huấn luyện.")
    p("Người dùng chọn một ca mẫu hoặc tải lên file DICOM nén zip ({h:web}). Trang hiển "
      "thị 12 xác suất xếp giảm dần, so với nhãn bác sĩ nếu có (dấu ✓ đánh dấu bệnh bác sĩ ghi nhận mà mô hình xếp "
      "vào nhóm đầu), kèm khung xem lát cắt mà mô hình chú ý nhất cho bệnh đang chọn. Web chạy 5 thay vì 6 mô hình vì "
      "trọng số của mô hình #6 bị ghi đè trên máy chủ đám mây khi chạy lại #5; dự đoán của #6 đã được tải về trước "
      f"nên vẫn được chấm. Trung bình xác suất của 5 CNN đạt macro AUC {f(tb5['auc'])} trên 58 ca bác sĩ (mục "
      "{m:nguong}).")
    K.append(("hinh", "web", H["web"], 16.0, "Giao diện web demo với một ca mẫu"))
    p(f"Thời gian phản hồi được đo trên {W['gpu']}: mỗi ca mẫu chạy {W['n_luot'] // W['n_ca']} lần, tổng "
      f"{W['n_luot']} lượt. Phần chạy {W['n_model']} mô hình trên GPU mất trung vị "
      f"{f(W['ms_mo_hinh_trung_vi'] / 1000, 2)} giây mỗi ca (từ {f(W['ms_mo_hinh_min'] / 1000, 2)} đến "
      f"{f(W['ms_mo_hinh_max'] / 1000, 2)} giây). Cả lượt, tính từ lúc gửi yêu cầu tới lúc nhận JSON (gồm đọc zip "
      f"DICOM, chuẩn hoá, chạy mô hình và mã hoá 72 lát JPEG), mất trung vị {f(W['giay_ca_luot_trung_vi'], 2)} giây, "
      f"lâu nhất {f(W['giay_ca_luot_max'], 2)} giây.")
    ui = KW["ui"]
    if not (KW["thieu"]["co"] == [True, True, False] and ui["thieu"]["nut_tat"] == [False, False, True]
            and KW["thieu"]["chu_y_axial"] == 0 and ui["tai_len"]["giam_dan"] and KW["tai_len"]["co_nhan"] == 0):
        raise SystemExit(f"Ket qua kich ban tai len / thieu mat phang khac mo ta: {KW['thieu']}, {ui}")
    p(f"{{h:tailen}} là kịch bản tải lên. Nhóm chọn file zip của một ca mẫu nhưng gửi qua đường tải lên, nên máy chủ "
      "xử lý như một ca lạ: gom file theo series, suy mặt phẳng từ header và không gắn nhãn bác sĩ (cột bác sĩ để "
      f"trống). Lượt gọi này mất {f(KW['tai_len']['giay'], 2)} giây; trang xếp 12 xác suất giảm dần và tự chuyển khung "
      "xem tới lát được chú ý nhất của bệnh đứng đầu.")
    K.append(("hinh", "tailen", H["web_tai_len"], 15.5, "Kịch bản tải lên một ca DICOM nén zip (vùng kết quả)"))
    p(f"{{h:thieump}} là kịch bản ca thiếu mặt phẳng. Nhóm tạo một file zip từ một ca mẫu khác, bỏ toàn bộ "
      f"{KW['thieu']['lat_bo']} lát của series Axial, rồi tải lên. Máy chủ vẫn trả 12 xác suất, kèm cảnh báo "
      f"\"{KW['thieu']['canh_bao'][0]}\". Nút Axial bị làm mờ, và trọng số chú ý trên các cửa sổ Axial bằng 0 ở mọi "
      "bệnh, đúng với mặt nạ −∞ ở công thức (2.3).")
    K.append(("hinh", "thieump", H["web_thieu"], 15.5, "Kịch bản ca thiếu mặt phẳng Axial: cảnh báo và nút Axial bị làm mờ"))
    h2("Kiểm thử", "kiemthu")
    p(f"Dự án có {nk['n_test']} kiểm thử tự động (pytest), chạy trong khoảng 20 giây và không cần ảnh thật. Kiểm "
      "thử tập trung vào loại lỗi \"âm thầm\": chương trình vẫn chạy và cho ra một con số hợp lý, chỉ có con số đó sai. "
      "Vì vậy phần lớn kiểm thử dựng sẵn một dữ liệu nhỏ mà đáp án biết trước (mảng numpy, file DICOM giả, câu báo cáo "
      "lấy từ dữ liệu thật) rồi kiểm đúng hành vi dễ hỏng. {b:kiemthu} chia các kiểm thử theo phần của hệ thống.")
    K.append(("bang", "kiemthu", "Kiểm thử tự động theo phần của hệ thống", ["Phần", "Số kiểm thử", "Lỗi âm thầm được chặn (ví dụ)"], [
        ["Chia tập, thứ tự ca", "10", "Ca lọt giữa tập huấn luyện và tập chấm; lệch thứ tự ca khiến dự đoán bị chấm bằng nhãn ca khác"],
        ["Đọc ảnh, tiền xử lý", "27", "Chọn nhầm series T1; cửa sổ 3 lát không liền kề; cắt phân vị sai; bộ nhớ đệm ghi tiếp lệch vị trí"],
        ["Rút nhãn từ báo cáo", "26", "Câu phủ định hoặc câu \"bình thường\" bị đọc thành dương tính; câu không nhắc tới bị coi là âm tính thay vì chưa rõ"],
        ["Mô hình", "34", "Pooling quên mặt nạ lát đệm; softmax ra NaN khi ca thiếu cả ba mặt phẳng; logit bệnh này dùng vector của bệnh khác"],
        ["Đánh giá, gộp", "17", "Bệnh chỉ có một lớp bị bỏ âm thầm khỏi trung bình; nhãn chưa gán bị tính là âm tính; gộp theo hạng lúc suy luận khác lúc chấm"],
        ["Web demo", "2", "Suy sai mặt phẳng hoặc series nhạy dịch từ header DICOM"],
        ["**Tổng**", f"**{nk['n_test']}**", ""],
    ], [3.6, 2.2, 10.2]))
    co_khong = lambda v: "đúng" if v else "SAI"
    u1, u2, pc = KW["ui"]["tai_len"], KW["ui"]["thieu"], KW["pcn2"]
    if KW["pytest"]["ma_thoat"] != 0:
        raise SystemExit("Kiem thu pytest cua web demo do: " + KW["pytest"]["dong"])
    p("Ngoài kiểm thử tự động, nhóm kiểm thử chức năng của web demo theo từng yêu cầu ở {b:yeucau}: gọi API thật "
      "bằng curl khi máy chủ đang chạy, điều khiển giao diện bằng trình duyệt Chromium chạy ẩn qua Playwright, và "
      "chạy các kiểm thử pytest liên quan. {b:kiemthucn} ghi cách kiểm và kết quả đo được ở lần chạy gần nhất; dòng "
      "nào có lỗi thì ghi đúng lỗi đó.")
    K.append(("bang", "kiemthucn", "Kiểm thử chức năng web demo theo yêu cầu", ["Mã", "Cách kiểm", "Kết quả đo được"], [
        ["CN1", "GET /api/ca-mau; POST /api/du-doan?mau=<ca đầu>; POST với mã ca không tồn tại",
         f"Mã {KW['ds']['http']}, {KW['ds']['n_ca']} ca; mã {KW['mau']['http']}, {KW['mau']['n_benh']} bệnh, "
         f"{KW['mau']['co_nhan']}/12 bệnh có nhãn bác sĩ, {f(KW['mau']['giay'], 2)} giây; mã {KW['sai_ma']['http']}"],
        ["CN2", "Tải lên zip một ca; form không có file; file 401 MB; file chữ không phải DICOM; zip hỏng",
         f"Mã {KW['tai_len']['http']}, {KW['tai_len']['n_benh']} bệnh, không cảnh báo; mã {KW['khong_file']['http']}; "
         f"mã {KW['qua_400mb']['http']}; mã {KW['khong_dicom']['http']}; zip hỏng: mã {KW['zip_hong']['http']}, "
         "chưa bắt lỗi riêng"],
        ["CN3", "Giao diện: tải lên rồi đọc cột xác suất trên trang (2 kịch bản)",
         f"12 dòng; giảm dần: {co_khong(u1['giam_dan'] and u2['giam_dan'])}; khớp xác suất trong JSON: "
         f"{co_khong(u1['khop_json'] and u2['khop_json'])}"],
        ["CN4", "JSON: trọng số chú ý và lát chính của 12 bệnh; giao diện: bấm bệnh thứ 3 trong bảng",
         f"Trọng số {KW['mau']['chu_y'][0]} × {KW['mau']['chu_y'][1]} mỗi bệnh; lát chính là vị trí lớn nhất: "
         f"{co_khong(KW['mau']['lat_chinh_argmax'])}; trang chuyển tới đúng mặt phẳng và lát: "
         f"{co_khong(u1['bam_dung_lat'] and u2['bam_dung_lat'])}"],
        ["CN5", "Tải lên zip đã bỏ series Axial; 3 kiểm thử pytest về mặt phẳng thiếu: có cảnh báo, mặt phẳng bị che "
         "không ảnh hưởng dự đoán, ca không có mặt phẳng nào không ra NaN",
         f"Mã {KW['thieu']['http']}, {KW['thieu']['n_benh']} bệnh, có cảnh báo thiếu Axial, nút Axial bị làm mờ, "
         f"chú ý trên Axial bằng 0; pytest (3 kiểm thử này và 1 ở PCN2): {KW['pytest']['dong']}"],
        ["PCN1", "ss -ltn khi máy chủ chạy; đếm thư mục tạm /tmp/rsna_demo_* sau các lượt",
         f"Chỉ nghe tại {', '.join(KW['nghe'])}; các lượt hợp lệ và lỗi 400 không để lại thư mục tạm "
         f"({KW['zip_hong']['truoc']}); zip hỏng để lại {KW['zip_hong']['thu_muc_tam_them']} thư mục tạm rỗng (chưa sửa)"],
        ["PCN2", f"So xác suất từng mô hình trên web với dự đoán lúc chấm trên GPU đám mây, {pc['n_ca']} ca mẫu × 12 "
         "bệnh × 5 mô hình; kiểm thử pytest đoán mặt phẳng từ hướng ảnh và ưu tiên series nhạy dịch",
         f"{pc['n']} cặp; lệch lớn nhất {f(pc['max'], 4)}, trung bình {f(pc['tb'], 4)}"],
        ["PCN3", "Mỗi ca mẫu chạy 3 lần, đo thời gian (mục {m:gioithieuht})",
         f"Chạy {W['n_model']} CNN: trung vị {f(W['ms_mo_hinh_trung_vi'] / 1000, 2)} giây; cả lượt: trung vị "
         f"{f(W['giay_ca_luot_trung_vi'], 2)} giây, lâu nhất {f(W['giay_ca_luot_max'], 2)} giây"],
    ], [1.6, 7.0, 7.4]))
    if KW["zip_hong"]["truoc"] != 0 or KW["tam_con"] != 0:
        raise SystemExit("Con thu muc tam ngoai truong hop zip hong - sua dong PCN1")

    # ================================================= KET LUAN
    h1("KẾT LUẬN", so_=False)
    h2("Kết quả đạt được")
    ul(f"Quy trình trọn vẹn từ DICOM thô tới 12 xác suất bệnh; mô hình cuối đạt macro AUC {f(g6['auc'])} "
       f"{ci(g6['ci'])} trên {du['n_gold']} ca có nhãn bác sĩ, so với {f(D['seed']['gop'])} của giai đoạn 1.",
       f"Dùng được {so(n_khong)} ca không có nhãn bác sĩ ({f(100 * n_khong / du['n_study'], 1)}% dữ liệu) nhờ nhãn LLM "
       "rút từ báo cáo 9 ngôn ngữ; nhãn tự gán bằng Gemini Flash cho mô hình ngang nhãn công khai.",
       "Cách đánh giá trung thực (chia theo ca, chặn rò rỉ, bootstrap, chốt trước khi chấm) giúp nhóm tự phát hiện và "
       "sửa một con số lạc quan của chính mình.",
       f"Web demo chạy cục bộ, phần chạy mô hình mất trung vị {f(W['ms_mo_hinh_trung_vi'] / 1000, 2)} giây mỗi ca; "
       f"{nk['n_test']} kiểm thử tự động.")
    h2("Hạn chế")
    ul(f"Đây là đánh giá nội bộ: {du['n_gold']} ca có nhãn bác sĩ đã dùng để kiểm định chéo ở giai đoạn 1 và lệch so "
       "với toàn bộ dữ liệu (mục {m:ptnhan}); khoảng tin cậy rộng khoảng ±0,03 nên chênh lệch cỡ 0,01 giữa các CNN "
       "chưa phân định được.",
       "Nhãn huấn luyện là nhãn LLM, chỉ khớp bác sĩ khoảng 81% số ô, và LLM có thể đã thấy các báo cáo này khi tiền "
       f"huấn luyện; xác suất chưa được hiệu chỉnh, nên ở ngưỡng 0,5 độ nhạy trung bình chỉ {pt(NG['tb_nhay'])} (mục "
       "{m:nguong}); chưa có đánh giá lâm sàng.",
       "Nhiều tham số (kích thước ảnh, số lát, learning rate, biên độ tăng cường) chọn theo kinh nghiệm hoặc giới "
       "hạn GPU, chưa thử giá trị khác.",
       f"Chưa làm thí nghiệm bỏ từng thành phần (ablation) cho kiến trúc giai đoạn 2, như attention riêng từng bệnh so "
       f"với gom thường, 2.5D so với 2D một lát, có hay không vector nhúng mặt phẳng, vì mỗi lần huấn luyện một mô hình "
       f"tốn {f(min(r['gio'] for r in NK), 1)}–{f(max(r['gio'] for r in NK), 1)} giờ GPU.",
       "Chưa đo ảnh hưởng của lối tắt theo hãng máy (mục {m:ptanh}) và của việc chỉ giữ 24 lát mỗi series: series tới "
       "320 lát có thể mất đúng lát chứa tổn thương nhỏ.",
       f"Viêm màng hoạt dịch ({f(tb['Synovitis'])}) và thoái hoá khoang ngoài ({f(tb['Lateral OA'])}) vẫn còn yếu.")
    h2("Hướng phát triển")
    ul("Đánh giá trên một tập có nhãn bác sĩ lớn hơn và độc lập, ví dụ dữ liệu từ bệnh viện khác.",
       "Tăng độ phân giải và số lát cho tổn thương nhỏ; thử backbone 3D hoặc huấn luyện riêng cho từng mặt phẳng.",
       "Hiệu chỉnh xác suất, chọn ngưỡng theo từng bệnh; gộp nhiều LLM hoặc để bác sĩ duyệt những ô hai bộ nhãn bất đồng.")

    kiem_bo_cuc(K)
    kiem_viet_tat(K)
    so_ = danh_so(K)
    lech = {k: v for k, v in MUC_TREN_HINH.items() if so_[("muc", k)] != v}
    if lech:
        raise SystemExit(f"So muc tren hinh quy trinh lech so muc that: {lech}")
    return K


# ============================================================ ghi docx
def dat_run(r, dam=False, nghieng=False, co=None):
    r.bold = dam or None
    r.italic = nghieng or None
    if co:
        r.font.size = Pt(co)


def viet_chu(par, chu: str, dam_ca=False, nghieng=False, co=None):
    """Viet chu vao doan, **...** la dam."""
    for i, phan in enumerate(re.split(r"\*\*", chu)):
        if phan:
            dat_run(par.add_run(phan), dam=dam_ca or i % 2 == 1, nghieng=nghieng, co=co)


def doan_than(par, before=0, after=120, thut=True):
    pf = par.paragraph_format
    pf.space_before, pf.space_after = Pt(before / 20), Pt(after / 20)
    if thut:
        pf.first_line_indent = Cm(1.27)


def ke_bang(tbl):
    tblPr = tbl._tbl.tblPr
    vien = OxmlElement("w:tblBorders")
    for c in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{c}")
        e.set(qn("w:val"), "single"), e.set(qn("w:sz"), "8"), e.set(qn("w:space"), "0"), e.set(qn("w:color"), "000000")
        vien.append(e)
    tblPr.append(vien)
    mar = OxmlElement("w:tblCellMar")
    for c, w in (("left", 100), ("right", 100), ("top", 30), ("bottom", 30)):
        e = OxmlElement(f"w:{c}")
        e.set(qn("w:w"), str(w)), e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)


def co_dinh_cot(t, rong):
    """Bang co dinh be rong cot (tblLayout fixed + gridCol): Word khong tu co gian theo chu, cot ket qua khong bi ep hep."""
    if sum(rong) > 16.05:
        raise SystemExit(f"Tong be rong cot {sum(rong)} cm vuot 16 cm cua vung chu")
    t.autofit = False
    for j, w in enumerate(rong):
        t.columns[j].width = Cm(w)


def danh_so(K):
    """Gan so cho Hinh/Bang theo chuong ({khoa: 'Hình 2.1'}) va so muc ({('muc', khoa): '2.3.1'}).
    Chuong khong danh so (MỞ ĐẦU, KẾT LUẬN) va muc con cua no khong co so; hinh, bang khong dat o do."""
    so, chuong, dem, h2, h3, co_so = {}, 0, {"hinh": 0, "bang": 0}, 0, 0, False
    for k in K:
        if k[0] == "h1":
            co_so = k[3]
            if co_so:
                chuong += 1
            dem, h2 = {"hinh": 0, "bang": 0}, 0
            if k[2]:
                so[("muc", k[2])] = str(chuong)
        elif k[0] == "h2":
            h2, h3 = h2 + 1, 0
            if k[2] and co_so:
                so[("muc", k[2])] = f"{chuong}.{h2}"
        elif k[0] == "h3":
            h3 += 1
            if k[2] and co_so:
                so[("muc", k[2])] = f"{chuong}.{h2}.{h3}"
        elif k[0] in ("hinh", "bang"):
            if not co_so:
                raise SystemExit(f"Hinh/bang {k[1]} nam trong chuong khong danh so")
            dem[k[0]] += 1
            so[(k[0], k[1])] = f"{'Hình' if k[0] == 'hinh' else 'Bảng'} {chuong}.{dem[k[0]]}"
    return so


def so_tieu_de(K) -> list[str]:
    """Chu tieu de da gan so: 'CHƯƠNG 2. ĐỀ XUẤT ...', '2.3.1. Xử lý ...'; muc khong so giu nguyen."""
    ra, chuong, h2, h3, co_so = [], 0, 0, 0, False
    for k in K:
        if k[0] == "h1":
            co_so = k[3]
            if co_so:
                chuong += 1
            h2 = 0
            ra.append(f"CHƯƠNG {chuong}. {k[1]}" if co_so else k[1])
        elif k[0] == "h2":
            h2, h3 = h2 + 1, 0
            ra.append(f"{chuong}.{h2}. {k[1]}" if co_so else k[1])
        elif k[0] == "h3":
            h3 += 1
            ra.append(f"{chuong}.{h2}.{h3}. {k[1]}" if co_so else k[1])
        else:
            ra.append(None)
    return ra


class TrichDan:
    def __init__(self):
        self.thu_tu: list[str] = []
        self.web: list[str] = []

    def thay(self, chu: str, so: dict) -> str:
        def r(m):
            k = m.group(1)
            if k in WEBSITE:
                if k not in self.web:
                    self.web.append(k)
                return f"[W{self.web.index(k) + 1}]"
            if k not in TAI_LIEU:
                raise SystemExit(f"Tai lieu chua khai bao: {k}")
            if k not in self.thu_tu:
                self.thu_tu.append(k)
            return f"[{self.thu_tu.index(k) + 1}]"
        chu = re.sub(r"\{r:(\w+)\}", r, chu)
        chu = re.sub(r"\{h:(\w+)\}", lambda m: so[("hinh", m.group(1))], chu)
        chu = re.sub(r"\{b:(\w+)\}", lambda m: so[("bang", m.group(1))], chu)
        chu = re.sub(r"\{m:(\w+)\}", lambda m: so[("muc", m.group(1))], chu)
        if re.search(r"\{[rhbm]:", chu):
            raise SystemExit(f"Con the chua thay: {chu[:80]}")
        return chu


def tieu_de_chuong(d, chu: str):
    par = d.add_paragraph(style="Heading 1")
    par.alignment = WD_ALIGN_PARAGRAPH.CENTER
    par.paragraph_format.page_break_before = True
    par.paragraph_format.space_before, par.paragraph_format.space_after = Pt(0), Pt(12)
    dat_run(par.add_run(chu), co=17)


def truong_danh_muc(d, kieu: str):
    """Danh muc bang/hinh = truong TOC cua Word lay cac doan co style chu thich (Word cap nhat khi --pdf)."""
    par = d.add_paragraph()
    for loai, chu in (("begin", None), (None, f' TOC \\h \\z \\t "{kieu},5" '), ("separate", None),
                      (None, "(Mở bằng Word và cập nhật trường để hiện danh mục)"), ("end", None)):
        r = OxmlElement("w:r")
        if loai:
            e = OxmlElement("w:fldChar")
            e.set(qn("w:fldCharType"), loai)
        elif chu.startswith(" TOC"):
            e = OxmlElement("w:instrText")
            e.set(qn("xml:space"), "preserve")
            e.text = chu
        else:
            e = OxmlElement("w:t")
            e.text = chu
        r.append(e)
        par._p.append(r)


def tao_style_chu_thich(d):
    from docx.enum.style import WD_STYLE_TYPE
    from docx.enum.text import WD_TAB_LEADER
    for ten, nghieng in (("ChuThichHinh", True), ("ChuThichBang", False)):
        st = d.styles.add_style(ten, WD_STYLE_TYPE.PARAGRAPH)
        st.base_style = d.styles["Normal"]
        st.font.italic, st.font.bold = nghieng, not nghieng
    st = d.styles["toc 5"]   # dong cua danh muc bang/hinh: giong muc luc (co 13, gian 1,5), khong thut
    st.font.size, st.font.italic, st.font.bold = Pt(13), False, False
    pf = st.paragraph_format
    pf.left_indent, pf.first_line_indent = Cm(0), Cm(0)
    pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.5
    pf.tab_stops.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)


def ghi_than_bai(d, K, H):
    so, td, tieu_de = danh_so(K), TrichDan(), so_tieu_de(K)
    tao_style_chu_thich(d)
    for i_k, (k, td_k) in enumerate(zip(K, tieu_de)):
        loai = k[0]
        if loai == "h1":
            tieu_de_chuong(d, td_k)
        elif loai == "dm":
            tieu_de_chuong(d, k[2])
            truong_danh_muc(d, k[1])
        elif loai == "vt":   # danh muc tu viet tat: bang khong danh so, khong chu thich
            tieu_de_chuong(d, k[1])
            dau = ["Viết tắt", "Tiếng Anh đầy đủ", "Nghĩa tiếng Việt"]
            t = d.add_table(rows=1 + len(k[2]), cols=3)
            ke_bang(t)
            co_dinh_cot(t, (3.2, 6.6, 6.2))
            for i, hang in enumerate([dau] + [list(v) for v in k[2]]):
                trPr = t.rows[i]._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                if i == 0:
                    trPr.append(OxmlElement("w:tblHeader"))
                for j, o in enumerate(hang):
                    c = t.cell(i, j)
                    c.width = Cm((3.2, 6.6, 6.2)[j])
                    par = c.paragraphs[0]
                    pf = par.paragraph_format
                    pf.space_before, pf.space_after, pf.line_spacing = Pt(1), Pt(1), 1.15
                    par.alignment = WD_ALIGN_PARAGRAPH.LEFT   # khong can deu hai ben: o hep gian chu xau
                    viet_chu(par, o, dam_ca=i == 0 or j == 0, co=13)
        elif loai in ("h2", "h3"):
            par = d.add_paragraph(td_k, style="Heading 2" if loai == "h2" else "Heading 3")
            par.paragraph_format.space_before = Pt(6)
            par.paragraph_format.space_after = Pt(3)
        elif loai == "p":
            par = d.add_paragraph()
            doan_than(par)
            viet_chu(par, td.thay(k[1], so))
        elif loai == "ul":
            for muc in k[1]:
                par = d.add_paragraph(style="List Paragraph")
                numPr = OxmlElement("w:numPr")
                ilvl, numId = OxmlElement("w:ilvl"), OxmlElement("w:numId")
                ilvl.set(qn("w:val"), "0"), numId.set(qn("w:val"), "14")
                numPr.append(ilvl), numPr.append(numId)
                par._p.get_or_add_pPr().append(numPr)
                doan_than(par, after=40, thut=False)
                viet_chu(par, td.thay(muc, so))
        elif loai == "ct":
            par = d.add_paragraph()
            doan_than(par, before=20, after=60, thut=False)
            ts = par.paragraph_format.tab_stops
            ts.add_tab_stop(Cm(8.0), WD_TAB_ALIGNMENT.CENTER), ts.add_tab_stop(Cm(16.0), WD_TAB_ALIGNMENT.RIGHT)
            dat_run(par.add_run("\t" + k[1]), nghieng=True)
            dat_run(par.add_run(f"\t({k[2]})"))
        elif loai == "hinh":
            _, khoa, anh, rong, chu = k
            par = d.add_paragraph()
            par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            par.paragraph_format.keep_with_next = True
            doan_than(par, before=60, after=0, thut=False)
            par.add_run().add_picture(str(anh), width=Cm(rong))
            cap = d.add_paragraph(style="ChuThichHinh")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            doan_than(cap, after=160, thut=False)
            viet_chu(cap, f"{so[('hinh', khoa)]}. {td.thay(chu, so)}")
        elif loai == "bang":
            _, khoa, chu, dau, dong, rong = k
            cap = d.add_paragraph(style="ChuThichBang")
            cap.paragraph_format.keep_with_next = True
            doan_than(cap, before=60, after=60, thut=False)
            viet_chu(cap, f"{so[('bang', khoa)]}. {td.thay(chu, so)}")
            t = d.add_table(rows=1 + len(dong), cols=len(dau))
            ke_bang(t)
            co_dinh_cot(t, rong)
            # cot chu (co o dai) can trai, cot so can giua
            trai = [j == 0 or any(len(h[j]) > 14 for h in dong) for j in range(len(dau))]
            # bang dai (> 10 dong, luat 27/11) va bang tu 6 dong (14/12: tranh trang trong nua trang) duoc ngat trang,
            # lap dong tieu de; bang duoi 6 dong giu nguyen mot khoi
            dai = len(dong) >= 6
            for i, hang in enumerate([dau] + dong):
                trPr = t.rows[i]._tr.get_or_add_trPr()
                trPr.append(OxmlElement("w:cantSplit"))
                if i == 0 and dai:
                    trPr.append(OxmlElement("w:tblHeader"))
                for j, o in enumerate(hang):
                    c = t.cell(i, j)
                    c.width = Cm(rong[j])
                    par = c.paragraphs[0]
                    par.alignment = WD_ALIGN_PARAGRAPH.LEFT if trai[j] else WD_ALIGN_PARAGRAPH.CENTER
                    pf = par.paragraph_format
                    pf.space_before, pf.space_after, pf.line_spacing = Pt(1), Pt(1), 1.15
                    pf.keep_with_next = i < len(dong) and (not dai or i <= 1 or i >= len(dong) - 2)   # bang dai: khong de 1-2 dong mo coi
                    viet_chu(par, td.thay(o, so), dam_ca=i == 0, co=13)
            if i_k + 1 < len(K) and K[i_k + 1][0] == "h1":
                continue   # bang cuoi chuong: chuong sau da sang trang, doan dem co the tran thanh trang trang
            sau = d.add_paragraph()
            doan_than(sau, after=0, thut=False)
            sau.paragraph_format.line_spacing = 0.6
    # tai lieu tham khao: tai lieu chinh thong [1]..., website muc rieng [W1]... (khuon khoa)
    tieu_de_chuong(d, "TÀI LIỆU THAM KHẢO")

    def muc_tl(nhan, chu, rong=1.0):
        par = d.add_paragraph()
        pf = par.paragraph_format
        pf.left_indent, pf.first_line_indent = Cm(rong), Cm(-rong)
        pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(3), 1.15
        par.alignment = WD_ALIGN_PARAGRAPH.LEFT
        dat_run(par.add_run(f"{nhan}\t{chu}"), co=12)
    for i, k in enumerate(td.thu_tu, 1):
        muc_tl(f"[{i}]", TAI_LIEU[k])
    par = d.add_paragraph()
    doan_than(par, before=160, after=80, thut=False)
    dat_run(par.add_run("Website"), dam=True)
    for i, k in enumerate(td.web, 1):
        muc_tl(f"[W{i}]", WEBSITE[k], 1.2)
    thua = (set(TAI_LIEU) - set(td.thu_tu)) | (set(WEBSITE) - set(td.web))
    if thua:
        raise SystemExit(f"Tai lieu khai bao ma khong trich trong bai: {sorted(thua)}")
    return td.thu_tu, td.web


def dat_chu_doan(par, chu: str):
    """Thay chu cua doan, giu dinh dang run dau."""
    runs = par.runs
    runs[0].text = chu
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def sua_phan_dau(d, tt: dict, D):
    body = d.element.body
    els = list(body.iterchildren())
    P = lambda e: docx.text.paragraph.Paragraph(e, d)
    # bia
    dat_chu_doan(P(els[4]), tt["hoc_phan"])
    dat_chu_doan(P(els[7]), "PHÁT HIỆN BẤT THƯỜNG ĐẦU GỐI TRÊN ẢNH MRI")
    dat_chu_doan(P(els[8]), "VỚI NHÃN YẾU TỪ BÁO CÁO CHẨN ĐOÁN")
    gv = P(els[11]).runs
    gv[1].text = " " + tt["gvhd"]
    for r in gv[2:]:
        r._r.getparent().remove(r._r)
    sv = d.tables[1]
    for i, s in enumerate(tt["sinh_vien"], 1):
        for j, v in enumerate((s["ten"], s["mssv"], s["lop"])):
            dat_chu_doan(sv.cell(i, j).paragraphs[0], v)
    for hang in list(sv.rows)[1 + len(tt["sinh_vien"]):]:
        hang._tr.getparent().remove(hang._tr)
    dat_chu_doan(P(els[19]), tt["noi_thang"])
    P(els[19]).paragraph_format.space_before = Pt(54)   # thap xuong sat vien duoi nhu ban chu nhan chinh tay (27/11)

    # tom tat: 3 doan 21-23
    g6 = D["cuoi"]["nhom"]["gop_6_cnn"]
    du = D["du_lieu"]
    so = lambda n: f"{n:,}".replace(",", ".")
    tom_tat = [
        "Đồ án giải quyết bài toán phát hiện bất thường trên ảnh cộng hưởng từ (MRI) đầu gối, dùng bộ dữ liệu do "
        "Hội Điện quang Bắc Mỹ (RSNA) công bố: từ một ca chụp, dự đoán xác suất có mặt của 12 bất thường như rách dây chằng chéo trước, rách sụn "
        f"chêm, thoái hoá khớp và tràn dịch khớp. Khó khăn chính là chỉ {du['n_gold']} trên {so(du['n_study'])} ca "
        f"({f(100 * du['n_gold'] / du['n_study'], 2)}%) có nhãn do bác sĩ gán; các ca còn lại chỉ kèm một báo cáo "
        "chẩn đoán viết tự do bằng 9 ngôn ngữ.",
        "Nhóm xây dựng toàn bộ quy trình từ file DICOM thô: phân tích dữ liệu ảnh và báo cáo, rút nhãn yếu từ báo cáo bằng mô hình ngôn ngữ lớn (LLM) "
        "để dùng được phần dữ liệu chưa có nhãn, chuẩn hoá ảnh theo từng series, rồi huấn luyện qua hai giai đoạn. "
        "Giai đoạn 1 dùng DINOv2 đóng băng làm bộ trích đặc trưng và chỉ huấn luyện phần đầu phân loại. Giai đoạn 2 "
        "huấn luyện toàn bộ mạng CNN 2.5D (EfficientNet) trên chính ảnh MRI, gom các lát cắt bằng cơ chế chú ý riêng "
        "cho từng bệnh. Ở giai đoạn 2, các ca có nhãn bác sĩ không bao giờ được đưa vào huấn luyện mà chỉ dùng để "
        "chấm, và mọi lựa chọn của mô hình cuối được chốt trước khi xem điểm.",
        f"Mô hình cuối gộp theo hạng 6 CNN, đạt macro AUC {f(g6['auc'])} (khoảng tin cậy 95%: "
        f"{f(g6['ci'][0])}–{f(g6['ci'][1])}) trên {du['n_gold']} ca có nhãn bác sĩ, so với {f(D['seed']['gop'])} của "
        "giai đoạn 1. Nhóm cũng tự gán lại nhãn cho toàn bộ báo cáo bằng Gemini Flash để kiểm chứng bộ nhãn công khai, "
        "và xây dựng một web demo chạy cục bộ (5 mô hình CNN) trả về 12 xác suất kèm lát cắt mà mô hình chú ý. Kết quả là đánh giá "
        "nội bộ trên tập nhỏ, ở mức chứng minh ý tưởng, chưa dùng được cho lâm sàng.",
    ]
    for i, chu in enumerate(tom_tat):
        dat_chu_doan(P(els[21 + i]), chu)

    # bang phan cong
    pc = d.tables[2]
    mau_tieu_de = copy.deepcopy(pc.cell(1, 1).paragraphs[0]._p)
    mau_muc = copy.deepcopy(pc.cell(1, 1).paragraphs[1]._p)
    # chia ~60/40 theo dung mach trinh bay tren slide (chu nhan 27/11): moi nguoi lam phan minh noi
    viec = {
        "chinh": ("Nhãn LLM, giai đoạn 2 và web demo:", [
            "Tiền xử lý DICOM: chọn series, chuẩn hoá 24 lát; chia tập theo ca, chặn rò rỉ",
            "Rút nhãn LLM; tự gán nhãn bằng Gemini Flash",
            "Giai đoạn 2: xây dựng và huấn luyện CNN 2.5D trên GPU đám mây",
            "Đánh giá AUC, bootstrap; chốt và gộp mô hình cuối",
            "Xây dựng máy chủ suy luận cho web demo",
            "Soạn báo cáo và slide phần giai đoạn 2, web demo, kết luận",
        ]),
        "phu": ("Khảo sát, dữ liệu và giai đoạn 1:", [
            "Khảo sát bài toán và tài liệu liên quan; phân tích dữ liệu ảnh và báo cáo",
            "Rút nhãn yếu bằng từ điển luật; so sánh các nguồn nhãn với nhãn bác sĩ",
            "Giai đoạn 1: trích đặc trưng DINOv2, huấn luyện các head attention; phân tích lỗi và đo lại",
            "Thiết kế giao diện và kiểm thử web demo",
            "Soạn báo cáo và slide phần mở đầu, dữ liệu, giai đoạn 1",
        ]),
    }
    for i, s in enumerate(tt["sinh_vien"], 1):
        dat_chu_doan(pc.cell(i, 0).paragraphs[0], "- " + s["ten"])
        o = pc.cell(i, 1)
        for par in o.paragraphs:
            par._p.getparent().remove(par._p)
        tieu_de, muc = viec[s["vai"]]
        e = copy.deepcopy(mau_tieu_de)
        o._tc.append(e)
        dat_chu_doan(o.paragraphs[-1], tieu_de)
        for m in muc:
            e = copy.deepcopy(mau_muc)
            o._tc.append(e)
            dat_chu_doan(o.paragraphs[-1], "- " + m)
        dat_chu_doan(pc.cell(i, 2).paragraphs[0], "Đã hoàn thành")
    for hang in list(pc.rows)[1 + len(tt["sinh_vien"]):]:
        hang._tr.getparent().remove(hang._tr)
    for hang in pc.rows:   # mau gian dong 1,5 + cach doan lam bang tran trang
        for o in hang.cells:
            for par in o.paragraphs:
                pf = par.paragraph_format
                pf.space_before, pf.space_after, pf.line_spacing = Pt(2), Pt(2), 1.2
    # muc luc co 13, gian dong 1,5 nhu than bai (chu nhan 27/11); dai hon mot trang thi sang trang 2
    for ten in ("toc 1", "toc 2", "toc 3"):
        st = d.styles[ten]
        st.font.size = Pt(13)
        pf = st.paragraph_format
        pf.space_before, pf.space_after, pf.line_spacing = Pt(0), Pt(0), 1.5
    # muc luc chi lay cap chuong va muc (Heading 1, 2); bo \u vi \u lay ca outline level 3
    for e in body.iter(qn("w:instrText")):
        if e.text and e.text.strip().startswith("TOC "):
            e.text = ' TOC \\h \\z \\t "Heading 1,1,Heading 2,2" '
    # doan ket thuc truong muc luc: thu nho de khong tran sang trang trang
    cuoi_ml = body.xpath("./w:sdt//w:p")[-1]
    sp = cuoi_ml.find(qn("w:pPr")).find(qn("w:spacing"))   # mau co san <w:spacing>, sua tai cho de giu thu tu
    for k, v in (("before", "0"), ("after", "0"), ("line", "20"), ("lineRule", "exact")):
        sp.set(qn(f"w:{k}"), v)

    # bo doan trong sau bang phan cong, muc luc sang trang moi
    els = list(body.iterchildren())
    i_ml = next(i for i, e in enumerate(els) if e.tag == qn("w:p") and P(e).text.strip() == "MỤC LỤC")
    i_pc = next(i for i, e in enumerate(els) if e is pc._tbl)
    for e in els[i_pc + 1:i_ml]:
        if e.tag == qn("w:p") and not P(e).text.strip() and not e.xpath(".//w:sectPr"):
            body.remove(e)
    for ten in ("TÓM TẮT ĐỒ ÁN", "BẢNG PHÂN CÔNG NHIỆM VỤ", "MỤC LỤC"):
        e = next(e for e in body.iterchildren() if e.tag == qn("w:p") and P(e).text.strip() == ten)
        P(e).paragraph_format.page_break_before = True

    # xoa than bai cu: tu "CHƯƠNG 1" toi truoc sectPr cuoi
    els = list(body.iterchildren())
    i_c1 = next(i for i, e in enumerate(els) if e.tag == qn("w:p") and P(e).text.strip().startswith("CHƯƠNG 1"))
    for e in els[i_c1:]:
        if e.tag != qn("w:sectPr"):
            body.remove(e)
    for e in list(body.iterchildren()):   # bookmark mo coi o cap than bai
        if e.tag in (qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            body.remove(e)
    # doan trong cuoi truoc chuong 1 (sau muc luc) bo luon
    cuoi = [e for e in body.iterchildren() if e.tag == qn("w:p")][-1]
    if not P(cuoi).text.strip() and not cuoi.xpath(".//w:sectPr"):
        body.remove(cuoi)


def xoa_anh_thua(d):
    """Anh cua than bai PBL5 da bo: xoa quan he khoi part de file khong mang anh cu."""
    dung = {e.get(qn("r:embed")) for e in d.element.body.iter(qn("a:blip"))}
    part = d.part
    for rid, rel in list(part.rels.items()):
        if rel.reltype.endswith("/image") and rid not in dung:
            del part.rels[rid]


def xuat_pdf() -> None:
    win_tam = subprocess.run(["/mnt/c/Windows/System32/cmd.exe", "/c", "echo %TEMP%"], capture_output=True, text=True,
                             cwd="/mnt/c").stdout.strip()
    tam = Path(subprocess.run(["wslpath", "-u", win_tam], capture_output=True, text=True).stdout.strip()) / "pbl6_bao_cao"
    tam.mkdir(exist_ok=True)
    shutil.copy(DOCX, tam / DOCX.name)
    w_docx, w_pdf = win_tam + "\\pbl6_bao_cao\\" + DOCX.name, win_tam + "\\pbl6_bao_cao\\" + DOCX.with_suffix(".pdf").name
    ps = f"""
$ErrorActionPreference = 'Stop'
$w = New-Object -ComObject Word.Application
$w.Visible = $false
$w.DisplayAlerts = 0
$d = $w.Documents.Open('{w_docx}', $false, $false, $false)
foreach ($t in $d.TablesOfContents) {{ $t.Update() }}
$d.Repaginate()
foreach ($t in $d.TablesOfContents) {{ $t.Update() }}
$d.Save()
$d.ExportAsFixedFormat('{w_pdf}', 17)
Write-Output ("TRANG=" + $d.ComputeStatistics(2))
$d.Close($false)
if ($w.Documents.Count -eq 0) {{ $w.Quit() }}
"""
    kq = subprocess.run(["/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe", "-NoProfile", "-Command", ps], capture_output=True, text=True,
                        timeout=300, cwd="/mnt/c")
    if kq.returncode != 0:
        raise SystemExit("Word loi:\n" + kq.stdout + kq.stderr)
    shutil.copy(tam / DOCX.name, DOCX)
    shutil.copy(tam / DOCX.with_suffix(".pdf").name, DOCX.with_suffix(".pdf"))
    shutil.rmtree(tam, ignore_errors=True)
    print(" ", kq.stdout.strip().splitlines()[-1], "->", DOCX.with_suffix(".pdf").relative_to(REPO))


def main() -> None:
    if not THONG_TIN.exists():
        raise SystemExit(f"Thieu {THONG_TIN.relative_to(REPO)} (mau_docx, hoc_phan, gvhd, noi_thang, sinh_vien, "
                         "vi_du_bao_cao)")
    tt = json.loads(THONG_TIN.read_text(encoding="utf-8"))
    D = nap_so_lieu()
    print("ve hinh ...")
    H, T = ve_hinh(D)
    d = docx.Document(tt["mau_docx"])
    sua_phan_dau(d, tt, D)
    tl, web = ghi_than_bai(d, noi_dung(D, H, T), H)
    xoa_anh_thua(d)
    d.save(DOCX)
    print(f"  {DOCX.relative_to(REPO)}  ({len(tl)} tai lieu tham khao + {len(web)} website)")
    if "--pdf" in sys.argv:
        xuat_pdf()


if __name__ == "__main__":
    main()
