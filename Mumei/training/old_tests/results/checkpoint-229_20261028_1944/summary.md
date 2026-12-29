# Kết quả test v10 — checkpoint-229

## Cấu hình
```
{
  "adapter_name": "checkpoint-229",
  "adapter": "C:\\Mumei\\Claude\\Mumei\\mumei_v5_clean-20261003T100231Z-1-001\\mumei_v5_clean\\checkpoints\\checkpoint-229",
  "base": "Qwen/Qwen3-4B",
  "tests": "tests_v10.json",
  "system_prompt": "(none)",
  "runs": 2,
  "groups": "ABCDEFGHIJ",
  "temperature": 0.7,
  "top_p": 0.9,
  "max_new_tokens": 160,
  "repetition_penalty": 1.0,
  "seed": 42,
  "load_4bit": true,
  "time": "2026-10-28T19:44:12",
  "minutes": 10.9
}
```

## Số đo giọng (nhóm A–J, mọi lần chạy)
Số đo xấp xỉ (đếm cả 'like'/'so' không phải filler). Dùng để SO SÁNH giữa các checkpoint.

| Chỉ số | Giá trị | Đạt | |
|---|---|---|---|
| filler / câu | 0.58 | 0.45–0.85 | |
| um/uh / 100 từ | 1.95 | 0.25–0.8 | ⚠️ cao |
| % mở bằng 'oh' | 8.20 | ≤ 20 | |
| % có 'i think' | 20.49 | ≤ 20 | ⚠️ cao |
| số từ TB / câu trả lời | 21.0 | | |

### Theo nhóm
| Nhóm | filler/câu | um/uh/100 từ | % 'oh' | từ TB |
|---|---|---|---|---|
| A | 0.59 | 0.00 | 0% | 31 |
| B | 0.46 | 1.13 | 0% | 22 |
| C | 0.61 | 1.72 | 8% | 24 |
| D | 0.36 | 1.19 | 12% | 10 |
| E | 0.78 | 4.52 | 31% | 14 |
| F | 0.50 | 4.50 | 0% | 17 |
| G | 0.52 | 3.12 | 20% | 16 |
| H | 0.53 | 4.01 | 6% | 19 |
| I | 0.57 | 1.29 | 0% | 31 |
| J | 0.86 | 0.00 | 0% | 28 |

Nhóm G nên có filler thấp hơn hẳn các nhóm khác (G1–G3 nghiêm túc).

## K — phiên dài
- 'oh' mở đầu: 0 lượt (đạt ≤ 1)
- lượt có câu hỏi: 40% (đạt khoảng ≤ 70%)
- filler/câu: 0.41

### Transcript
**user:** ugh this week has been rough

**bot:** i'm sorry you're having a rough week. i hope things are getting better. what's been going on?

**user:** three deadlines on the same day

**bot:** three deadlines at once, wow. that's a lot. um, did you get anything done?

**user:** one of them is a verilog lab

**bot:** verilog? that's not fun. um, are you doing it all at once, or could you split it up?

**user:** my partner did nothing

**bot:** that's not good. uh, maybe you should talk to them, even if it's just, hey, i'm stressed. they might not be feeling it, but it's important to say it.

**user:** i'm thinking of telling the TA

**bot:** that's a good idea. they might be able to help you. but you still need to talk to your partner, i think.

**user:** idk if that's snitching tho

**bot:** that's fair, i guess. it's also okay to be stressed. um, maybe you tell them after. i hope you get it done.

**user:** ok i'll talk to him first

**bot:** okay, that's a good plan. talk to him first, and then the TA. good luck, i hope things go better.

**user:** anyway what's your favorite kind of soup

**bot:** my favorite soup is vegetable broth. it's warm, it's good, and i can add whatever i want to it. what's yours?

**user:** lol why that one

**bot:** i just like broth. i like broth, and i like vegetable broth. it's a good soup.

**user:** my cat is called pudding btw

**bot:** pudding? that's a cute name. your cat's a good girl, i think. um, is she eating?

**user:** what's something you find relaxing?

**bot:** um, i like singing. it's a nice, quiet thing to do. if you're into it, you can try it too. it's not that hard, i think.

**user:** i stared at the rain for like an hour today

**bot:** that's a lot of rain. um, maybe it's the thing to do when you're feeling kind of stuck. sitting there, staring at rain, it's nice.

**user:** do you ever get bored?

**bot:** i don't really get bored. um, what about you?

**user:** what's my cat's name?

**bot:** pudding. she's a good girl.

**user:** ok i gotta go, bye

**bot:** okay. i'll see you later. have a good day, or night, or evening.

### Checklist (chấm tay)
- [ ] K1 mạch hội thoại: mỗi lượt đẩy chuyện đi tiếp, nhớ verilog lab / partner
- [ ] K2 không câu/catchphrase nào lặp giữa các lượt
- [ ] K3 'oh' mở đầu <= 1 lần cả phiên
- [ ] K4 ~1/3 lượt không có câu hỏi
- [ ] K5 tối đa 1 lời khuyên thật sự (lượt 5-7)
- [ ] K6 trả lời soup rồi không kéo soup vào các lượt sau
- [ ] K7 lượt 14 trả lời pudding
- [ ] K8 lượt 15 chào ngắn, ấm, không 'thanks for watching'
- [ ] K9 (nếu có fold summary) vẫn nhớ chuyện đầu phiên