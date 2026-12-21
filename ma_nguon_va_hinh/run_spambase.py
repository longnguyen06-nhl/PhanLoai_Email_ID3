import math
import os
import re
import numpy as np
import pandas as pd
from id3 import build_id3, predict

WORDS = [
    "make", "address", "all", "3d", "our", "over", "remove", "internet",
    "order", "mail", "receive", "will", "people", "report", "addresses", "free",
    "business", "email", "you", "credit", "your", "font", "000", "money",
    "hp", "hpl", "george", "650", "lab", "labs", "telnet", "857",
    "data", "415", "85", "technology", "1999", "parts", "pm", "direct",
    "cs", "meeting", "original", "project", "re", "edu", "table", "conference",
]
CHARS = [";", "(", "[", "!", "$", "#"]
COLS = (
    [f"word_freq_{w}" for w in WORDS]
    + [f"char_freq_{c}" for c in CHARS]
    + [
        "capital_run_length_average",
        "capital_run_length_longest",
        "capital_run_length_total",
        "is_spam",
    ]
)

WORD_VI_NAMES = {
    "make": "Tạo / Làm",
    "address": "Địa chỉ",
    "all": "Tất cả",
    "3d": "Đồ họa 3D",
    "our": "Của chúng tôi",
    "over": "Vượt quá",
    "remove": "Hủy đăng ký",
    "internet": "Mạng trực tuyến",
    "order": "Đặt hàng",
    "mail": "Thư từ",
    "receive": "Nhận thưởng / Nhận thư",
    "will": "Cam kết sẽ",
    "people": "Mọi người",
    "report": "Báo cáo",
    "addresses": "Danh sách địa chỉ",
    "free": "Miễn phí",
    "business": "Kinh doanh",
    "email": "Thư điện tử",
    "you": "Người nhận (Bạn)",
    "credit": "Tín dụng",
    "your": "Của bạn",
    "font": "Phông chữ",
    "000": "Số tiền nghìn (000)",
    "money": "Tiền bạc",
    "hp": "Công ty nội bộ",
    "hpl": "Phòng nghiên cứu",
    "george": "Tên nhân viên nội bộ",
    "650": "Mã vùng 650",
    "lab": "Phòng thí nghiệm",
    "labs": "Các phòng thí nghiệm",
    "telnet": "Kết nối từ xa",
    "857": "Mã nội bộ 857",
    "data": "Dữ liệu",
    "415": "Mã vùng 415",
    "85": "Mã số 85",
    "technology": "Công nghệ",
    "1999": "Năm 1999",
    "parts": "Linh kiện",
    "pm": "Giờ buổi chiều",
    "direct": "Trực tiếp",
    "cs": "Khoa học máy tính",
    "meeting": "Cuộc họp",
    "original": "Bản gốc",
    "project": "Dự án",
    "re": "Thư phản hồi",
    "edu": "Giáo dục / Đại học",
    "table": "Bảng biểu",
    "conference": "Hội thảo",
}

WORD_VI_SHORT = {
    "make": "Tạo/Làm",
    "address": "Địa chỉ",
    "all": "Tất cả",
    "3d": "Đồ họa 3D",
    "our": "Của chúng tôi",
    "over": "Vượt quá",
    "remove": "Hủy đăng ký",
    "internet": "Mạng trực tuyến",
    "order": "Đặt hàng",
    "mail": "Thư từ",
    "receive": "Nhận thưởng",
    "will": "Cam kết sẽ",
    "people": "Mọi người",
    "report": "Báo cáo",
    "addresses": "DS địa chỉ",
    "free": "Miễn phí",
    "business": "Kinh doanh",
    "email": "Thư điện tử",
    "you": "Từ 'Bạn'",
    "credit": "Tín dụng",
    "your": "Của bạn",
    "font": "Phông chữ",
    "000": "Số tiền (000)",
    "money": "Tiền bạc",
    "hp": "Công ty nội bộ",
    "hpl": "Phòng nghiên cứu",
    "george": "Tên nhân viên",
    "650": "Mã vùng 650",
    "lab": "Phòng TN",
    "labs": "Các phòng TN",
    "telnet": "Kết nối từ xa",
    "857": "Mã 857",
    "data": "Dữ liệu",
    "415": "Mã vùng 415",
    "85": "Mã số 85",
    "technology": "Công nghệ",
    "1999": "Năm 1999",
    "parts": "Linh kiện",
    "pm": "Buổi chiều",
    "direct": "Trực tiếp",
    "cs": "KH máy tính",
    "meeting": "Cuộc họp",
    "original": "Bản gốc",
    "project": "Dự án",
    "re": "Thư phản hồi",
    "edu": "Giáo dục",
    "table": "Bảng biểu",
    "conference": "Hội thảo",
}

VI_KEYWORDS_MAP = {
    "make": ["tạo", "làm giàu", "kiếm tiền", "kiếm", "sinh lời"],
    "address": ["địa chỉ"],
    "all": ["tất cả", "toàn bộ", "mọi"],
    "3d": ["3d", "đồ họa 3d"],
    "our": ["chúng tôi", "của chúng tôi"],
    "over": ["vượt quá", "trên", "hơn"],
    "remove": ["hủy đăng ký", "gỡ bỏ", "ngừng nhận", "từ chối nhận"],
    "internet": ["trực tuyến", "mạng", "internet", "online"],
    "order": ["đặt hàng", "đặt mua", "mua ngay"],
    "mail": ["thư", "hộp thư", "gửi thư"],
    "receive": ["nhận thưởng", "nhận ngay", "nhận được", "trúng thưởng", "nhận"],
    "will": ["sẽ", "cam kết", "chắc chắn"],
    "people": ["mọi người", "khách hàng", "người dùng"],
    "report": ["báo cáo", "tổng kết"],
    "addresses": ["danh sách địa chỉ", "các địa chỉ"],
    "free": ["miễn phí", "quà tặng", "không mất phí", "tặng ngay", "ưu đãi", "khuyến mãi"],
    "business": ["kinh doanh", "doanh nghiệp", "thương mại", "đầu tư"],
    "email": ["thư điện tử", "email"],
    "you": ["bạn", "quý khách"],
    "credit": ["tín dụng", "vay vốn", "cho vay", "thẻ tín dụng", "khoản vay"],
    "your": ["của bạn", "của quý khách"],
    "font": ["phông chữ"],
    "000": ["000", "triệu đồng", "nghìn đô"],
    "money": ["tiền mặt", "tiền thưởng", "tiền bạc", "tiền", "lãi suất", "thu nhập"],
    "hp": ["công ty nội bộ", "công ty", "cơ quan", "tập đoàn"],
    "hpl": ["phòng nghiên cứu", "bộ phận nghiên cứu"],
    "george": ["nhân viên", "đồng nghiệp", "giảng viên", "thầy", "cô"],
    "650": ["650"],
    "lab": ["phòng thí nghiệm", "phòng thực hành"],
    "labs": ["các phòng thí nghiệm"],
    "telnet": ["kết nối từ xa"],
    "857": ["857"],
    "data": ["dữ liệu", "số liệu", "tài liệu"],
    "415": ["415"],
    "85": ["85"],
    "technology": ["công nghệ", "kỹ thuật"],
    "1999": ["1999"],
    "parts": ["linh kiện", "thành phần", "phần"],
    "pm": ["buổi chiều", "chiều nay", "chiều mai", "giờ chiều"],
    "direct": ["trực tiếp", "ngay lập tức"],
    "cs": ["khoa học máy tính", "công nghệ thông tin", "trí tuệ nhân tạo"],
    "meeting": ["cuộc họp", "lịch họp", "họp nhóm", "họp"],
    "original": ["bản gốc", "nguyên bản", "tài liệu gốc"],
    "project": ["dự án", "đồ án", "bài tập lớn", "kế hoạch"],
    "re": ["phản hồi", "trả lời"],
    "edu": ["giáo dục", "đại học", "nhà trường", "sinh viên", "học phần"],
    "table": ["bảng biểu", "bảng số liệu", "bảng"],
    "conference": ["hội thảo", "hội nghị", "chuyên đề"],
}

CHAR_VI_NAMES = {
    ";": 'Dấu chấm phẩy ";"',
    "(": 'Dấu ngoặc đơn "("',
    "[": 'Dấu ngoặc vuông "["',
    "!": 'Dấu chấm than "!"',
    "$": 'Ký hiệu tiền "$"',
    "#": 'Dấu thăng "#"',
}

CHAR_VI_SHORT = {
    ";": 'Dấu ";"',
    "(": 'Dấu "("',
    "[": 'Dấu "["',
    "!": 'Dấu "!"',
    "$": 'Ký hiệu "$"',
    "#": 'Dấu "#"',
}


VI_KW_GROUPS = {
    "vi_kw_mien_phi":      ["miễn phí"],
    "vi_kw_uu_dai":        ["ưu đãi"],
    "vi_kw_khuyen_mai":    ["khuyến mãi"],
    "vi_kw_giam_gia":      ["giảm giá", "chiết khấu"],
    "vi_kw_voucher":       ["voucher", "phiếu mua hàng"],
    "vi_kw_sale":          ["sale", "xả kho"],
    "vi_kw_trung_thuong":  ["trúng thưởng", "bốc thăm", "vòng quay"],
    "vi_kw_qua_tang":      ["quà tặng", "phần quà"],
    "vi_kw_nhan_thuong":   ["nhận thưởng", "nhận quà", "giải đặc biệt"],
    "vi_kw_vay_von":       ["vay vốn", "cho vay", "vay tiền"],
    "vi_kw_lai_suat":      ["lãi suất"],
    "vi_kw_giai_ngan":     ["giải ngân"],
    "vi_kw_tin_dung":      ["tín dụng", "hạn mức", "thế chấp"],
    "vi_kw_tien_mat":      ["tiền mặt", "tiền thưởng"],
    "vi_kw_trieu_dong":    ["triệu đồng"],
    "vi_kw_dau_tu":        ["đầu tư", "sinh lời"],
    "vi_kw_kiem_tien":     ["kiếm tiền", "thu nhập"],
    "vi_kw_hoa_hong":      ["hoa hồng", "lợi nhuận"],
    "vi_kw_khan_cap":      ["khẩn cấp", "gấp", "ngay lập tức"],
    "vi_kw_bi_khoa":       ["bị khóa"],
    "vi_kw_xac_minh":      ["xác minh", "xác thực"],
    "vi_kw_canh_bao":      ["cảnh báo", "bất thường"],
    "vi_kw_sap_het_han":   ["sắp hết hạn", "duy nhất hôm nay", "kẻo hết"],
    "vi_kw_bam_ngay":      ["bấm ngay", "nhấn vào", "click"],
    "vi_kw_dang_ky_ngay":  ["đăng ký ngay", "truy cập ngay"],
    "vi_kw_dat_mua":       ["đặt mua", "giá sốc", "tặng ngay"],
    "vi_kw_huy_dang_ky":   ["hủy đăng ký"],
    "vi_kw_cong_tac_vien": ["cộng tác viên", "làm tại nhà", "việc nhẹ", "không cần kinh nghiệm"],
    "vi_kw_cuoc_hop":      ["cuộc họp", "lịch họp"],
    "vi_kw_bao_cao":       ["báo cáo"],
    "vi_kw_du_an":         ["dự án"],
    "vi_kw_ke_hoach":      ["kế hoạch", "triển khai"],
    "vi_kw_bien_ban":      ["biên bản"],
    "vi_kw_dong_nghiep":   ["đồng nghiệp", "nhóm"],
    "vi_kw_phong_van":     ["phỏng vấn", "hồ sơ"],
    "vi_kw_bang_luong":    ["bảng lương", "chấm công", "lịch nghỉ"],
    "vi_kw_nhan_su":       ["nhân sự", "kế toán"],
    "vi_kw_sinh_vien":     ["sinh viên", "giảng viên"],
    "vi_kw_hoc_phan":      ["học phần", "lịch thi", "lịch học"],
    "vi_kw_bai_tap_lon":   ["bài tập lớn", "đồ án", "ôn thi", "thuyết trình"],
    "vi_kw_dao_tao":       ["đào tạo", "khoa", "đại học"],
    "vi_kw_hoc_bong":      ["học bổng", "điểm số", "điểm a"],
    "vi_kw_hoa_don":       ["hóa đơn", "biên lai", "thanh toán"],
    "vi_kw_sao_ke":        ["sao kê", "chứng từ"],
    "vi_kw_don_hang":      ["mã đơn hàng", "giao hàng"],
    "vi_kw_dinh_kem":      ["đính kèm", "tệp"],
    "vi_kw_tran_trong":    ["trân trọng", "kính gửi"],
    "vi_kw_cam_on":        ["cảm ơn", "thân mến"],
}

VI_TEXT_FEATURE_SPECS = [
    ("vi_kw_mien_phi",      'Từ khóa: "Miễn phí" (%)',            "Miễn phí (%)",       "Từ khóa Spam",      '100 × (số lần "miễn phí" / tổng số từ)',                "binary"),
    ("vi_kw_uu_dai",        'Từ khóa: "Ưu đãi" (%)',              "Ưu đãi (%)",         "Từ khóa Spam",      '100 × (số lần "ưu đãi" / tổng số từ)',                  "binary"),
    ("vi_kw_khuyen_mai",    'Từ khóa: "Khuyến mãi" (%)',          "Khuyến mãi (%)",     "Từ khóa Spam",      '100 × (số lần "khuyến mãi" / tổng số từ)',              "binary"),
    ("vi_kw_giam_gia",      'Từ khóa: "Giảm giá / Chiết khấu" (%)',"Giảm giá (%)",       "Từ khóa Spam",      '100 × (số lần "giảm giá, chiết khấu" / tổng số từ)',    "binary"),
    ("vi_kw_voucher",       'Từ khóa: "Voucher / Phiếu mua" (%)', "Voucher (%)",        "Từ khóa Spam",      '100 × (số lần "voucher, phiếu mua hàng" / tổng số từ)', "binary"),
    ("vi_kw_sale",          'Từ khóa: "Sale / Xả kho" (%)',       "Sale/Xả kho (%)",    "Từ khóa Spam",      '100 × (số lần "sale, xả kho" / tổng số từ)',            "binary"),
    ("vi_kw_trung_thuong",  'Từ khóa: "Trúng thưởng" (%)',        "Trúng thưởng (%)",   "Từ khóa Spam",      '100 × (số lần "trúng thưởng, bốc thăm" / tổng số từ)',  "binary"),
    ("vi_kw_qua_tang",      'Từ khóa: "Quà tặng / Phần quà" (%)', "Quà tặng (%)",       "Từ khóa Spam",      '100 × (số lần "quà tặng, phần quà" / tổng số từ)',      "binary"),
    ("vi_kw_nhan_thuong",   'Từ khóa: "Nhận thưởng / Giải ĐB" (%)',"Nhận thưởng (%)",    "Từ khóa Spam",      '100 × (số lần "nhận thưởng, nhận quà" / tổng số từ)',   "binary"),
    ("vi_kw_vay_von",       'Từ khóa: "Vay vốn / Cho vay" (%)',   "Vay vốn (%)",        "Từ khóa Spam",      '100 × (số lần "vay vốn, cho vay" / tổng số từ)',        "binary"),
    ("vi_kw_lai_suat",      'Từ khóa: "Lãi suất" (%)',            "Lãi suất (%)",       "Từ khóa Spam",      '100 × (số lần "lãi suất" / tổng số từ)',                "binary"),
    ("vi_kw_giai_ngan",     'Từ khóa: "Giải ngân" (%)',           "Giải ngân (%)",      "Từ khóa Spam",      '100 × (số lần "giải ngân" / tổng số từ)',               "binary"),
    ("vi_kw_tin_dung",      'Từ khóa: "Tín dụng / Hạn mức" (%)',  "Tín dụng (%)",       "Từ khóa Spam",      '100 × (số lần "tín dụng, hạn mức" / tổng số từ)',       "binary"),
    ("vi_kw_tien_mat",      'Từ khóa: "Tiền mặt / Tiền thưởng" (%)',"Tiền mặt (%)",      "Từ khóa Spam",      '100 × (số lần "tiền mặt, tiền thưởng" / tổng số từ)',   "binary"),
    ("vi_kw_trieu_dong",    'Từ khóa: "Triệu đồng" (%)',          "Triệu đồng (%)",     "Từ khóa Spam",      '100 × (số lần "triệu đồng" / tổng số từ)',              "binary"),
    ("vi_kw_dau_tu",        'Từ khóa: "Đầu tư / Sinh lời" (%)',   "Đầu tư (%)",         "Từ khóa Spam",      '100 × (số lần "đầu tư, sinh lời" / tổng số từ)',        "binary"),
    ("vi_kw_kiem_tien",     'Từ khóa: "Kiếm tiền / Thu nhập" (%)',"Kiếm tiền (%)",      "Từ khóa Spam",      '100 × (số lần "kiếm tiền, thu nhập" / tổng số từ)',     "binary"),
    ("vi_kw_hoa_hong",      'Từ khóa: "Hoa hồng / Lợi nhuận" (%)',"Hoa hồng (%)",       "Từ khóa Spam",      '100 × (số lần "hoa hồng, lợi nhuận" / tổng số từ)',     "binary"),
    ("vi_kw_khan_cap",      'Từ khóa: "Khẩn cấp / Gấp" (%)',      "Khẩn cấp (%)",       "Từ khóa Spam",      '100 × (số lần "khẩn cấp, gấp" / tổng số từ)',           "binary"),
    ("vi_kw_bi_khoa",       'Từ khóa: "Bị khóa" (%)',             "Bị khóa (%)",        "Từ khóa Spam",      '100 × (số lần "bị khóa" / tổng số từ)',                 "binary"),
    ("vi_kw_xac_minh",      'Từ khóa: "Xác minh / Xác thực" (%)', "Xác minh (%)",       "Từ khóa Spam",      '100 × (số lần "xác minh, xác thực" / tổng số từ)',      "binary"),
    ("vi_kw_canh_bao",      'Từ khóa: "Cảnh báo / Bất thường" (%)',"Cảnh báo (%)",       "Từ khóa Spam",      '100 × (số lần "cảnh báo, bất thường" / tổng số từ)',    "binary"),
    ("vi_kw_sap_het_han",   'Từ khóa: "Sắp hết hạn / Hôm nay" (%)',"Sắp hết hạn (%)",    "Từ khóa Spam",      '100 × (số lần "sắp hết hạn, duy nhất hôm nay" / tổng từ)',"binary"),
    ("vi_kw_bam_ngay",      'Từ khóa: "Bấm ngay / Nhấn vào" (%)', "Bấm ngay (%)",       "Từ khóa Spam",      '100 × (số lần "bấm ngay, nhấn vào, click" / tổng số từ)',"binary"),
    ("vi_kw_dang_ky_ngay",  'Từ khóa: "Đăng ký / Truy cập ngay" (%)',"Đăng ký ngay (%)", "Từ khóa Spam",      '100 × (số lần "đăng ký ngay, truy cập ngay" / tổng từ)',"binary"),
    ("vi_kw_dat_mua",       'Từ khóa: "Đặt mua / Giá sốc" (%)',   "Đặt mua (%)",        "Từ khóa Spam",      '100 × (số lần "đặt mua, giá sốc, tặng ngay" / tổng từ)',"binary"),
    ("vi_kw_huy_dang_ky",   'Từ khóa: "Hủy đăng ký" (%)',         "Hủy đăng ký (%)",    "Từ khóa Spam",      '100 × (số lần "hủy đăng ký" / tổng số từ)',             "binary"),
    ("vi_kw_cong_tac_vien", 'Từ khóa: "Cộng tác viên / Tại nhà" (%)',"Cộng tác viên (%)", "Từ khóa Spam",     '100 × (số lần "cộng tác viên, việc nhẹ" / tổng số từ)', "binary"),
    ("vi_kw_cuoc_hop",      'Từ khóa: "Cuộc họp / Lịch họp" (%)', "Cuộc họp (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "cuộc họp, lịch họp" / tổng số từ)',      "binary"),
    ("vi_kw_bao_cao",       'Từ khóa: "Báo cáo" (%)',             "Báo cáo (%)",        "Từ khóa Hợp lệ",    '100 × (số lần "báo cáo" / tổng số từ)',                 "binary"),
    ("vi_kw_du_an",         'Từ khóa: "Dự án" (%)',               "Dự án (%)",          "Từ khóa Hợp lệ",    '100 × (số lần "dự án" / tổng số từ)',                   "binary"),
    ("vi_kw_ke_hoach",      'Từ khóa: "Kế hoạch / Triển khai" (%)',"Kế hoạch (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "kế hoạch, triển khai" / tổng số từ)',    "binary"),
    ("vi_kw_bien_ban",      'Từ khóa: "Biên bản" (%)',            "Biên bản (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "biên bản" / tổng số từ)',                "binary"),
    ("vi_kw_dong_nghiep",   'Từ khóa: "Đồng nghiệp / Nhóm" (%)',  "Đồng nghiệp (%)",    "Từ khóa Hợp lệ",    '100 × (số lần "đồng nghiệp, nhóm" / tổng số từ)',       "binary"),
    ("vi_kw_phong_van",     'Từ khóa: "Phỏng vấn / Hồ sơ" (%)',   "Phỏng vấn (%)",      "Từ khóa Hợp lệ",    '100 × (số lần "phỏng vấn, hồ sơ" / tổng số từ)',        "binary"),
    ("vi_kw_bang_luong",    'Từ khóa: "Bảng lương / Chấm công" (%)',"Bảng lương (%)",    "Từ khóa Hợp lệ",    '100 × (số lần "bảng lương, chấm công" / tổng số từ)',   "binary"),
    ("vi_kw_nhan_su",       'Từ khóa: "Nhân sự / Kế toán" (%)',   "Nhân sự (%)",        "Từ khóa Hợp lệ",    '100 × (số lần "nhân sự, kế toán" / tổng số từ)',        "binary"),
    ("vi_kw_sinh_vien",     'Từ khóa: "Sinh viên / Giảng viên" (%)',"Sinh viên (%)",     "Từ khóa Hợp lệ",    '100 × (số lần "sinh viên, giảng viên" / tổng số từ)',   "binary"),
    ("vi_kw_hoc_phan",      'Từ khóa: "Học phần / Lịch thi" (%)', "Học phần (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "học phần, lịch thi" / tổng số từ)',      "binary"),
    ("vi_kw_bai_tap_lon",   'Từ khóa: "Bài tập lớn / Đồ án" (%)', "Bài tập lớn (%)",    "Từ khóa Hợp lệ",    '100 × (số lần "bài tập lớn, đồ án" / tổng số từ)',      "binary"),
    ("vi_kw_dao_tao",       'Từ khóa: "Đào tạo / Đại học" (%)',   "Đào tạo (%)",        "Từ khóa Hợp lệ",    '100 × (số lần "đào tạo, khoa, đại học" / tổng số từ)',  "binary"),
    ("vi_kw_hoc_bong",      'Từ khóa: "Học bổng / Điểm số" (%)',  "Học bổng (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "học bổng, điểm số" / tổng số từ)',       "binary"),
    ("vi_kw_hoa_don",       'Từ khóa: "Hóa đơn / Biên lai" (%)',  "Hóa đơn (%)",        "Từ khóa Hợp lệ",    '100 × (số lần "hóa đơn, biên lai" / tổng số từ)',       "binary"),
    ("vi_kw_sao_ke",        'Từ khóa: "Sao kê / Chứng từ" (%)',   "Sao kê (%)",         "Từ khóa Hợp lệ",    '100 × (số lần "sao kê, chứng từ" / tổng số từ)',        "binary"),
    ("vi_kw_don_hang",      'Từ khóa: "Mã đơn hàng / Giao hàng" (%)',"Đơn hàng (%)",     "Từ khóa Hợp lệ",    '100 × (số lần "mã đơn hàng, giao hàng" / tổng số từ)',  "binary"),
    ("vi_kw_dinh_kem",      'Từ khóa: "Đính kèm / Tệp" (%)',      "Đính kèm (%)",       "Từ khóa Hợp lệ",    '100 × (số lần "đính kèm, tệp" / tổng số từ)',           "binary"),
    ("vi_kw_tran_trong",    'Từ khóa: "Trân trọng / Kính gửi" (%)',"Trân trọng (%)",     "Từ khóa Hợp lệ",    '100 × (số lần "trân trọng, kính gửi" / tổng số từ)',    "binary"),
    ("vi_kw_cam_on",        'Từ khóa: "Cảm ơn / Thân mến" (%)',   "Cảm ơn (%)",         "Từ khóa Hợp lệ",    '100 × (số lần "cảm ơn, thân mến" / tổng số từ)',        "binary"),
    ("vi_url_la",           "Số đường dẫn tên miền lạ",           "Link tên miền lạ",   "Đường dẫn & Ký tự", "Đếm số URL đuôi .xyz/.top/.click/.info/bit.ly",         "binary"),
    ("vi_url_tin_cay",      "Số đường dẫn tin cậy (.edu/Google)", "Link tin cậy",       "Đường dẫn & Ký tự", "Đếm số URL Google Drive/Meet/Docs, .edu.vn, github",    "binary"),
    ("vi_char_cham_than",   'Tần suất dấu chấm than "!" (%)',     'Dấu "!" (%)',        "Đường dẫn & Ký tự", '100 × (số dấu "!" / tổng số ký tự)',                    "binary"),
    ("vi_char_tien_te",     "Tần suất ký hiệu tiền tệ (VNĐ/$/₫)", "Ký hiệu tiền (%)",   "Đường dẫn & Ký tự", "100 × (số ký hiệu VNĐ, $, ₫ / tổng số ký tự)",          "binary"),
    ("vi_char_phan_tram",   'Tần suất ký hiệu phần trăm "%" (%)', 'Dấu "%" (%)',        "Đường dẫn & Ký tự", '100 × (số ký hiệu "%" / tổng số ký tự)',                "binary"),
    ("vi_sender_la",        "Tên miền người gửi đáng ngờ (0/1)",  "Người gửi lạ",       "Đường dẫn & Ký tự", "1 nếu người gửi dùng đuôi .xyz/.top/.click/.info",      "binary"),
    ("vi_cap_average",      "Độ dài TB chuỗi chữ in hoa",         "TB chuỗi chữ hoa",   "Chuỗi chữ in hoa",  "Độ dài trung bình các đoạn chữ in hoa liên tiếp",       "bins"),
    ("vi_cap_longest",      "Chuỗi chữ in hoa dài nhất",          "Chuỗi hoa dài nhất", "Chuỗi chữ in hoa",  "Độ dài lớn nhất của 1 đoạn chữ in hoa liên tiếp",       "bins"),
    ("vi_cap_total",        "Tổng số chữ in hoa trong email",     "Tổng chữ in hoa",    "Chuỗi chữ in hoa",  "Đếm tổng tất cả chữ cái in hoa (gồm dấu tiếng Việt)",   "bins"),
]

VI_TEXT_COLS = [spec[0] for spec in VI_TEXT_FEATURE_SPECS]
VI_TEXT_NAME_MAP = {spec[0]: spec[1] for spec in VI_TEXT_FEATURE_SPECS}
VI_TEXT_SHORT_MAP = {spec[0]: spec[2] for spec in VI_TEXT_FEATURE_SPECS}
VI_TEXT_BINS_COLS = {spec[0] for spec in VI_TEXT_FEATURE_SPECS if spec[5] == "bins"}


def vi_col_name(col):
    if col == "is_spam":
        return "Nhãn phân loại"
    if col in VI_TEXT_NAME_MAP:
        return VI_TEXT_NAME_MAP[col]
    if col == "capital_run_length_average":
        return "Độ dài TB chuỗi chữ in hoa"
    if col == "capital_run_length_longest":
        return "Chuỗi chữ in hoa dài nhất"
    if col == "capital_run_length_total":
        return "Tổng số chữ in hoa"
    if col.startswith("word_freq_"):
        w = col[len("word_freq_"):]
        return f"Từ khóa: {WORD_VI_NAMES.get(w, w)}"
    if col.startswith("char_freq_"):
        ch = col[len("char_freq_"):]
        return CHAR_VI_NAMES.get(ch, f'Ký tự "{ch}"')
    return col


def vi_col_short(col):
    if col == "is_spam":
        return "Nhãn"
    if col in VI_TEXT_SHORT_MAP:
        return VI_TEXT_SHORT_MAP[col]
    if col == "capital_run_length_average":
        return "TB chuỗi chữ hoa"
    if col == "capital_run_length_longest":
        return "Chuỗi chữ hoa dài nhất"
    if col == "capital_run_length_total":
        return "Tổng chữ in hoa"
    if col.startswith("word_freq_"):
        w = col[len("word_freq_"):]
        return WORD_VI_SHORT.get(w, w)
    if col.startswith("char_freq_"):
        ch = col[len("char_freq_"):]
        return CHAR_VI_SHORT.get(ch, f'Ký tự "{ch}"')
    return col


def vi_val_name(val):
    s = str(val)
    mapping = {
        "co": "Có",
        "khong": "Không",
        "0": "Thấp",
        "1": "Trung bình",
        "2": "Cao",
    }
    return mapping.get(s, s)

DEFAULT_CSV_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), "..", "data", "spambase.csv"),
    os.path.join(os.path.dirname(__file__), "spambase.csv"),
    os.path.join(os.path.dirname(__file__), "spambase.data"),
]

DEFAULT_VI_EMAIL_CANDIDATES = [
    os.path.join(os.path.dirname(__file__), "..", "data", "emails_tieng_viet.csv"),
    os.path.join(os.path.dirname(__file__), "emails_tieng_viet.csv"),
]

_VI_KW_PADDED = {
    col: [f" {p} " for p in phrases]
    for col, phrases in VI_KW_GROUPS.items()
}
_RE_TOKEN_UNI = re.compile(r"[^\W_]+", flags=re.UNICODE)
_RE_URL_SUSP = re.compile(
    r"https?://[^\s]*(?:\.xyz|\.top|\.click|\.info|\.biz|bit\.ly|tinyurl|nhanqua|trungthuong|taichinh|uudai|giamgia|xacminh|dautu)[^\s]*",
    flags=re.IGNORECASE,
)
_RE_URL_TRUST = re.compile(
    r"https?://[^\s]*(?:drive\.google|docs\.google|meet\.google|\.edu\.vn|\.gov\.vn|github\.com)[^\s]*",
    flags=re.IGNORECASE,
)
_RE_MONEY_SYM = re.compile(r"(?:\$|₫|\bvnđ\b|\bvnd\b)", flags=re.IGNORECASE | re.UNICODE)
_RE_SENDER_SUSP = re.compile(
    r"(?:\.xyz|\.top|\.click|\.info|\.biz|khuyenmai|trungthuong|tuvanvay|sale99|nhanqua|quatang|viec-nhe)",
    flags=re.IGNORECASE,
)


def default_data_path():
    for p in DEFAULT_CSV_CANDIDATES:
        if os.path.exists(p):
            return os.path.abspath(p)
    return os.path.abspath(DEFAULT_CSV_CANDIDATES[0])


def default_vi_email_path():
    for p in DEFAULT_VI_EMAIL_CANDIDATES:
        if os.path.exists(p):
            return os.path.abspath(p)
    return os.path.abspath(DEFAULT_VI_EMAIL_CANDIDATES[0])


def vi_feature_specs_dict():
    return [
        {
            "key": k,
            "name_vi": full_n,
            "short_vi": short_n,
            "group": grp,
            "formula": formula,
            "discretize": "3 mức (Thấp / Trung bình / Cao)" if disc == "bins" else "Nhị phân (Có / Không)",
        }
        for (k, full_n, short_n, grp, formula, disc) in VI_TEXT_FEATURE_SPECS
    ]


def is_text_email_csv(path):
    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        header_line = f.readline().strip().lower()
    cols = [c.strip().strip('"').strip("'") for c in header_line.split(",")]
    text_markers = {"tieu_de", "noi_dung", "subject", "body", "content", "text", "email_text"}
    return any(c in text_markers for c in cols)


def extract_vi_email_features(title, body, sender=""):
    title = "" if title is None or (isinstance(title, float) and math.isnan(title)) else str(title)
    body = "" if body is None or (isinstance(body, float) and math.isnan(body)) else str(body)
    sender = "" if sender is None or (isinstance(sender, float) and math.isnan(sender)) else str(sender)

    full_text = (title + " " + body).strip()
    text_lower = full_text.lower()
    tokens = _RE_TOKEN_UNI.findall(text_lower)
    total_words = len(tokens)
    total_chars = len(full_text)
    padded_text = " " + " ".join(tokens) + " "

    feats = {}
    for col, phrases in _VI_KW_PADDED.items():
        cnt = 0
        for ph in phrases:
            if ph in padded_text:
                cnt += padded_text.count(ph)
        feats[col] = round(100.0 * cnt / total_words, 4) if total_words > 0 else 0.0

    feats["vi_url_la"] = len(_RE_URL_SUSP.findall(full_text))
    feats["vi_url_tin_cay"] = len(_RE_URL_TRUST.findall(full_text))
    feats["vi_char_cham_than"] = round(100.0 * full_text.count("!") / total_chars, 4) if total_chars > 0 else 0.0
    feats["vi_char_tien_te"] = round(100.0 * len(_RE_MONEY_SYM.findall(full_text)) / total_chars, 4) if total_chars > 0 else 0.0
    feats["vi_char_phan_tram"] = round(100.0 * full_text.count("%") / total_chars, 4) if total_chars > 0 else 0.0
    feats["vi_sender_la"] = 1 if _RE_SENDER_SUSP.search(sender) else 0

    cap_runs = []
    cur_run = 0
    for ch in full_text:
        if ch.isalpha():
            if ch.isupper():
                cur_run += 1
            else:
                if cur_run > 0:
                    cap_runs.append(cur_run)
                    cur_run = 0
    if cur_run > 0:
        cap_runs.append(cur_run)

    if cap_runs:
        feats["vi_cap_average"] = round(sum(cap_runs) / len(cap_runs), 4)
        feats["vi_cap_longest"] = int(max(cap_runs))
        feats["vi_cap_total"] = int(sum(cap_runs))
    else:
        feats["vi_cap_average"] = 1.0
        feats["vi_cap_longest"] = 1
        feats["vi_cap_total"] = 1
    return feats


def load_text_emails_and_convert(path=None):
    if path is None:
        path = default_vi_email_path()
    raw_df = pd.read_csv(path, encoding="utf-8-sig")

    col_map = {}
    for c in raw_df.columns:
        cl = c.strip().lower()
        if cl in ("ma_email", "id", "email_id"):
            col_map[c] = "ma_email"
        elif cl in ("nguoi_gui", "sender", "from"):
            col_map[c] = "nguoi_gui"
        elif cl in ("tieu_de", "subject", "title"):
            col_map[c] = "tieu_de"
        elif cl in ("noi_dung", "body", "content", "text", "email_text"):
            col_map[c] = "noi_dung"
        elif cl in ("is_spam", "nhan", "label", "spam", "class"):
            col_map[c] = "is_spam"
    raw_df = raw_df.rename(columns=col_map)

    if "ma_email" not in raw_df.columns:
        raw_df["ma_email"] = [f"EM{i:04d}" for i in range(1, len(raw_df) + 1)]
    if "nguoi_gui" not in raw_df.columns:
        raw_df["nguoi_gui"] = ""
    if "tieu_de" not in raw_df.columns:
        raw_df["tieu_de"] = ""
    if "noi_dung" not in raw_df.columns:
        raw_df["noi_dung"] = ""

    raw_df["nguoi_gui"] = raw_df["nguoi_gui"].fillna("").astype(str)
    raw_df["tieu_de"] = raw_df["tieu_de"].fillna("").astype(str)
    raw_df["noi_dung"] = raw_df["noi_dung"].fillna("").astype(str)

    has_label = "is_spam" in raw_df.columns
    if has_label:
        def _parse_lbl(v):
            s = str(v).strip().lower()
            if s in ("1", "spam", "rac", "email rác", "email rac", "true"):
                return 1
            return 0
        raw_df["is_spam"] = raw_df["is_spam"].map(_parse_lbl).astype(int)

    num_records = []
    for sender, title, body in zip(raw_df["nguoi_gui"], raw_df["tieu_de"], raw_df["noi_dung"]):
        num_records.append(extract_vi_email_features(title, body, sender))

    num_df = pd.DataFrame(num_records, index=raw_df.index)
    if has_label:
        num_df["is_spam"] = raw_df["is_spam"].values

    return raw_df, num_df


def load(path=None):
    if path is None:
        path = default_data_path()

    with open(path, "r", encoding="utf-8-sig", errors="ignore") as f:
        first_line = f.readline().strip()

    first_token = first_line.split(",")[0].strip() if first_line else ""
    try:
        float(first_token)
        has_header = False
    except ValueError:
        has_header = True

    if has_header:
        df = pd.read_csv(path)
        if df.shape[1] == 58 and df.columns[-1] != "is_spam":
            df = df.rename(columns={df.columns[-1]: "is_spam"})
    else:
        df = pd.read_csv(path, header=None, names=COLS)

    for col in df.columns[:-1]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
    if "is_spam" in df.columns:
        df["is_spam"] = pd.to_numeric(df["is_spam"], errors="coerce").fillna(0).astype(int)
    return df


def stratified_split(df, test_size=0.2, seed=42):
    rng = np.random.RandomState(seed)
    test_idx = []
    for _, g in df.groupby("is_spam"):
        idx = rng.permutation(g.index.values)
        test_idx += list(idx[: int(len(idx) * test_size)])
    test = df.loc[test_idx]
    return df.drop(test.index), test


def fit_discretizer(train, n_bins=3):
    rules = {}
    feature_cols = [c for c in train.columns if c != "is_spam"]
    for c in feature_cols:
        if c.startswith("capital_run") or c in VI_TEXT_BINS_COLS:
            qs = np.quantile(train[c], np.linspace(0, 1, n_bins + 1)[1:-1])
            rules[c] = ("bins", np.unique(qs))
        else:
            rules[c] = ("binary", 0.0)
    return rules


def transform(df, rules):
    out = pd.DataFrame(index=df.index)
    for c, (kind, p) in rules.items():
        if kind == "binary":
            out[c] = np.where(df[c] > p, "co", "khong")
        else:
            out[c] = np.digitize(df[c], p, right=True).astype(str)
    return out


def extract_email_features(text):
    text = text or ""
    text_lower = text.lower()
    tokens = re.findall(r"[^\W_]+", text_lower, flags=re.UNICODE)
    total_words = len(tokens)
    total_chars = len(text)

    word_counts = {}
    for tok in tokens:
        word_counts[tok] = word_counts.get(tok, 0) + 1

    features = {}
    for w in WORDS:
        col = f"word_freq_{w}"
        cnt = word_counts.get(w, 0)
        for vi_phrase in VI_KEYWORDS_MAP.get(w, []):
            if vi_phrase == w:
                continue
            matches = re.findall(r"(?<!\w)" + re.escape(vi_phrase) + r"(?!\w)", text_lower, flags=re.UNICODE)
            cnt += len(matches)
        features[col] = round(100.0 * cnt / total_words, 4) if total_words > 0 else 0.0

    for ch in CHARS:
        col = f"char_freq_{ch}"
        extra = 0
        if ch == "$":
            extra = len(re.findall(r"(?:\bvnđ\b|\bvnd\b|₫)", text_lower, flags=re.UNICODE))
        features[col] = round(100.0 * (text.count(ch) + extra) / total_chars, 4) if total_chars > 0 else 0.0

    letters_only = "".join(ch for ch in text if ch.isalpha())
    cap_runs = []
    cur_len = 0
    for ch in letters_only:
        if ch.isupper():
            cur_len += 1
        else:
            if cur_len > 0:
                cap_runs.append(cur_len)
                cur_len = 0
    if cur_len > 0:
        cap_runs.append(cur_len)

    if cap_runs:
        features["capital_run_length_average"] = round(sum(cap_runs) / len(cap_runs), 4)
        features["capital_run_length_longest"] = int(max(cap_runs))
        features["capital_run_length_total"] = int(sum(cap_runs))
    else:
        features["capital_run_length_average"] = 1.0
        features["capital_run_length_longest"] = 1
        features["capital_run_length_total"] = 1

    return features


class GaussianNaiveBayes:

    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = []
        self.log_priors_ = {}
        self.means_ = {}
        self.vars_ = {}

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = sorted(set(int(v) for v in y))
        eps = self.var_smoothing * float(np.var(X, axis=0).max())
        n = len(y)
        for c in self.classes_:
            Xc = X[y == c]
            self.log_priors_[c] = math.log(len(Xc) / n)
            self.means_[c] = np.mean(Xc, axis=0)
            self.vars_[c] = np.var(Xc, axis=0) + eps
        return self

    def predict_one(self, x):
        best_c = None
        best_score = -1e300
        for c in self.classes_:
            var = self.vars_[c]
            mean = self.means_[c]
            ll = self.log_priors_[c] - 0.5 * float(
                np.sum(np.log(2.0 * math.pi * var) + ((x - mean) ** 2) / var)
            )
            if ll > best_score:
                best_score = ll
                best_c = c
        return best_c

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return [self.predict_one(row) for row in X]


def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = (tp + tn) / len(y_true) if len(y_true) else 0.0
    pre = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * pre * rec / (pre + rec) if pre + rec else 0.0
    return dict(
        TP=tp, TN=tn, FP=fp, FN=fn,
        Accuracy=acc, Precision=pre, Recall=rec, F1=f1,
    )


def classification_report_dict(y_true, y_pred):
    m = metrics(y_true, y_pred)
    tp, tn, fp, fn = m["TP"], m["TN"], m["FP"], m["FN"]
    sup_0 = tn + fp
    sup_1 = tp + fn
    total = sup_0 + sup_1

    p0 = tn / (tn + fn) if (tn + fn) else 0.0
    r0 = tn / (tn + fp) if (tn + fp) else 0.0
    f0 = 2 * p0 * r0 / (p0 + r0) if (p0 + r0) else 0.0

    p1, r1, f1 = m["Precision"], m["Recall"], m["F1"]

    macro_p = (p0 + p1) / 2.0
    macro_r = (r0 + r1) / 2.0
    macro_f = (f0 + f1) / 2.0

    w_p = (p0 * sup_0 + p1 * sup_1) / total if total else 0.0
    w_r = (r0 * sup_0 + r1 * sup_1) / total if total else 0.0
    w_f = (f0 * sup_0 + f1 * sup_1) / total if total else 0.0

    return [
        {"name": "Lớp 0 — Email hợp lệ", "precision": round(p0, 4), "recall": round(r0, 4), "f1": round(f0, 4), "support": sup_0},
        {"name": "Lớp 1 — Email rác", "precision": round(p1, 4), "recall": round(r1, 4), "f1": round(f1, 4), "support": sup_1},
        {"name": "Trung bình đều (Macro avg)", "precision": round(macro_p, 4), "recall": round(macro_r, 4), "f1": round(macro_f, 4), "support": total},
        {"name": "Trung bình có trọng số (Weighted avg)", "precision": round(w_p, 4), "recall": round(w_r, 4), "f1": round(w_f, 4), "support": total},
    ]


def run(path=None, max_depth=None):
    df = load(path)
    train, test = stratified_split(df)
    rules = fit_discretizer(train)
    Xtr = transform(train, rules).to_dict("records")
    Xte = transform(test, rules).to_dict("records")
    ytr, yte = train["is_spam"].tolist(), test["is_spam"].tolist()
    tree = build_id3(Xtr, ytr, list(rules.keys()), max_depth=max_depth)
    return metrics(yte, [predict(tree, r) for r in Xte])


if __name__ == "__main__":
    print(run())
