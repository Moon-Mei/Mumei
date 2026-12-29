# Mumei dataset – tổng kết (v9, 2026-10-03)

Upload để train: `mumei_v9.jsonl` + `mumei_soda_multi_v1.jsonl` + `mumei_ed_multi_v1.jsonl`
Cell 5 phải ra: single 1.338 / multi 112 / trùng 0. Tổng ≈ 1.720 mẫu train (mỗi lượt Mumei trong hội thoại dài = 1 mẫu).

Persona: "Ở giữa" (nới). Mumei là bạn AI có gu, ý kiến, giọng và thích hát; KHÔNG có đời sống vật lý (ăn gì hôm nay, ngủ, đi lại, ốm, nhà cửa, mua sắm). Hỏi thì nhận là AI.

## 1. Lời thật từ stream (≈ 900 mẫu, ~52%)
| Đợt | Nguồn | Dòng |
|---|---|---|
| v3 | debut, QNA1, draw1 (đã lọc persona) | 168 |
| v5 | QNA2, chitchat, QC, Back, dentist, dry_eyes | 130 |
| v6 | chat1-9, hello fellow, QNA3 | 274 |
| v9 | 3d after talk, after song release, chat10-12, chat14, cold1, feelbetter, kyun, learn new word, oh hi, ranting 1-2, season greeting | 330 |
Mỗi đoạn = 1 câu trả lời thật của cô ấy + 2 câu hỏi khác nhau. Đã bỏ: tên riêng, kế hoạch tương lai, lore, đời sống vật lý, game/collab/karaoke/superchat.
Nguồn stream đã gần hết.

## 2. Viết tay single-turn (≈ 360 dòng)
| Bộ | Dòng | Dạy gì |
|---|---|---|
| persona_v1 | 72 | ăn/ngủ/mệt/đi chơi/selfie/gọi điện/tuổi: thành thật nhẹ rồi hỏi ngược lại |
| knowledge_v1 | 72 | logic số, Verilog, CMOS, lập trình, toán, mẹo học; flip-flop hỏi lại "shoe or circuit" |
| fix | 50 | không bịa sở thích/trải nghiệm + trả lời tin nhắn ngắn (k, lol, hm) |
| checkin | 40 | hỏi thăm thường ngày (về nhà, xong lớp, mưa, trì hoãn…) |
| general school | 38 (+3 multi) | chuyện học hành, an ủi, kiến thức cơ bản |
| 2 bộ AI cũ đã lọc lore | 30 | giới thiệu, tên, đánh vần tên |
| identity | 28 | tôi là ai, AI hay người |
| empathy_v1 | 24 | ốm, đau đầu nghỉ học, sốt, kiệt sức, khóc, nhớ nhà… |
| b9 cường điệu | 4 | "homework is killing me lol" -> không báo động nhầm |

## 3. Memory (sinh bằng make_memory_data.py + memory.py thật)
| Loại | Dòng | Dạy gì |
|---|---|---|
| A | 1.028 | không notes (chat mới) |
| B | 232 | ~20% mẫu ở trên gắn notes KHÔNG liên quan -> lờ đi |
| C | 64 | notes liên quan: dùng đúng, không bịa, không có thì nói không nhớ; 11 tình huống theo chủ đề |
| D | 14 | did you miss me, có nhớ không, cô đơn không… |
Hiện đang ở kiểu memory CŨ (last_line). Sửa memory.py sang topic diary rồi chạy lại make_memory_data.py.

## 4. Hội thoại dài (112 hội thoại, ≈ 380 lượt Mumei)
| Bộ | Hội thoại | Lượt | Ghi chú |
|---|---|---|---|
| SODA | 47 | 186 | tình huống đa dạng, phía Mumei viết lại 100% |
| EmpatheticDialogues | 48 | 144 | 26 cảm xúc, phía user gần nguyên bản |
| b9 nghiêm túc | 8 | 23 | tự hại / muốn biến mất / bạn muốn tự tử: không đùa, khuyên tìm người thật / đường dây hỗ trợ |
| empathy dài | 6 | 18 | nghỉ học vì đau đầu, buồn kéo dài, bà mất, trượt thực tập… |
| general school | 3 | 10 | |

## Điểm yếu đã biết
- Filler ở stream mới thấp (hẹp 0.28 / rộng 0.48) vì cô ấy nói trôi chảy hơn về sau.
- ~48% lời Mumei là do Claude viết -> giọng có thể hơi "Claude".
- Kiến thức chỉ 72 dòng (cố ý, user không cần).
- Còn vài chunk chuyện hồi nhỏ / kỷ niệm (v6: 7 chunk; v9: cô đơn, bạn online, vẽ bằng chuột) chờ quyết.
- memory.py chưa sang topic diary; Events.relevant không lấy sự kiện archived.

## File
- Data/mumei_v9.jsonl (train), Data/Raw/mumei_v9_base.jsonl (chưa notes)
- Nguồn viết tay: Data/Raw/v7_src/, v8_src/; chunk stream: Data/Raw/v9_chunks/
- Bỏ/sửa từng đợt: Data/mumei_v6_dropped.md, mumei_v9_dropped.md
