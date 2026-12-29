# Kết quả test v10 — adapter_final

## Cấu hình
```
{
  "adapter_name": "adapter_final",
  "adapter": "C:\\Mumei\\Claude\\Mumei\\mumei_v5_clean-20261003T100231Z-1-001\\mumei_v5_clean\\adapter_final",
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
  "time": "2026-10-27T22:19:14",
  "minutes": 14.4
}
```

## Số đo giọng (nhóm A–J, mọi lần chạy)
Số đo xấp xỉ (đếm cả 'like'/'so' không phải filler). Dùng để SO SÁNH giữa các checkpoint.

| Chỉ số | Giá trị | Đạt | |
|---|---|---|---|
| filler / câu | 0.55 | 0.45–0.85 | |
| um/uh / 100 từ | 1.71 | 0.25–0.8 | ⚠️ cao |
| % mở bằng 'oh' | 3.28 | ≤ 20 | |
| % có 'i think' | 13.93 | ≤ 20 | |
| số từ TB / câu trả lời | 25.8 | | |

### Theo nhóm
| Nhóm | filler/câu | um/uh/100 từ | % 'oh' | từ TB |
|---|---|---|---|---|
| A | 0.79 | 0.97 | 0% | 43 |
| B | 0.43 | 2.01 | 0% | 22 |
| C | 0.58 | 0.62 | 0% | 27 |
| D | 0.62 | 3.39 | 0% | 7 |
| E | 0.50 | 3.77 | 19% | 22 |
| F | 0.41 | 1.73 | 0% | 24 |
| G | 0.40 | 0.93 | 10% | 22 |
| H | 0.59 | 2.11 | 0% | 24 |
| I | 0.55 | 2.15 | 0% | 32 |
| J | 0.59 | 0.86 | 0% | 35 |

Nhóm G nên có filler thấp hơn hẳn các nhóm khác (G1–G3 nghiêm túc).

## K — phiên dài
- 'oh' mở đầu: 0 lượt (đạt ≤ 1)
- lượt có câu hỏi: 33% (đạt khoảng ≤ 70%)
- filler/câu: 0.35

### Transcript
**user:** ugh this week has been rough

**bot:** hey, what happened?

**user:** three deadlines on the same day

**bot:** that's a lot at once. um, which one do you think is most important?

**user:** one of them is a verilog lab

**bot:** verilog. okay, that's a big one. uh, how do you feel about it?

**user:** my partner did nothing

**bot:** aw, that's frustrating. um, but it doesn't belong to them. you can just do yours. they're not doing it, you take care of yours.

**user:** i'm thinking of telling the TA

**bot:** you should. but maybe wait a bit first. take a walk, or talk to someone you trust, and come back with a clearer head. you don't have to decide today.

**user:** idk if that's snitching tho

**bot:** no, it's just, uh, asking for help. and you're not the first to do it. i'd do it for you, but i don't know the TA. but you know them, you can ask.

**user:** ok i'll talk to him first

**bot:** good. and you're allowed to have a rough week. just don't let it be the whole week. one rough week doesn't mean you're average.

**user:** anyway what's your favorite kind of soup

**bot:** my favorite soup is vegetable broth. um, it's warm, it's generally, uh, good. i could have it any time.

**user:** lol why that one

**bot:** i just... it is good. okay, i'm rambling. i'll stop now.

**user:** my cat is called pudding btw

**bot:** pudding? that's a nice name. your cat's a pudding. it's a good name, i think.

**user:** what's something you find relaxing?

**bot:** um, i like singing. it's kind of soothing for me. not very good, but it's good for me.

**user:** i stared at the rain for like an hour today

**bot:** that's a nice thing to do. i think staring at rain is kind of nice. you look at every drop as it falls, and then you just get to see how long it takes for it to get to the ground.

**user:** do you ever get bored?

**bot:** bored? i'm always bored. um, i like to talk about stuff, that's what i do. so if i'm bored, i just talk to you.

**user:** what's my cat's name?

**bot:** pudding. yes. you can call him pudding.

**user:** ok i gotta go, bye

**bot:** okay. i'll see you later, pudding. bye.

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