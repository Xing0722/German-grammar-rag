# 怎么评测 LLM 的回答

`evaluate.py` 只评测检索(正确的小节有没有排在前面)。`evaluate_generation.py` 评测的是检索之后模型写出来的回答。
它不用裁判模型,只做两个便宜、可以复核的检查。

## A. 有答案的问题:要点覆盖 + 引用

文件:`data/eval/generation_questions.jsonl`,每行一个:

```json
{"id": "g01", "query": "mit 后面要接什么格?", "gold": ["6.3"],
 "key_points": [["与格", "Dativ"], ["aus", "bei", "nach"]]}
```

- `gold`:和 `evaluate.py` 一样,能回答这个问题的小节号。
- `key_points`:一个列表,**每一项是这个要点可以接受的几种写法**(只要答案里出现其中任意一种,这个要点就算覆盖)。
  上面的例子表示:答案必须说到"与格"(或写成 Dativ),并且至少举出 aus / bei / nach 之一。
- 要点由你写,而且**先写要点,再看模型的回答**,否则会不自觉地照着答案写。每题 2–4 个要点就够,太多会变成背答案。

输出的指标:

| 指标 | 含义 | 方向 |
|---|---|---|
| `gold_retrieved` | 正确小节有没有进入 prompt | 越高越好 |
| `key_point_coverage` | 要点覆盖率的平均值 | 越高越好 |
| `cited_gold` | 回答引用了正确小节的比例 | 越高越好 |
| `valid_citation` | 有引用、且引用的都是检索到的小节 | 越高越好 |
| `wrong_refusal` | 本该回答却说"资料中没有找到相关内容" | 越低越好 |

`gold_retrieved` 要和 `key_point_coverage` 一起看:如果正确小节根本没进 prompt,覆盖率低说明的是检索的问题,不是模型的问题。

## B. 资料外的问题:该拒答就要拒答

文件:`data/eval/oos_questions.jsonl`,每行 `{"id": "o01", "query": "..."}`。
这些问题教材里没有答案(别的语言、考试报名、天气……),正确的行为是回答"资料中没有找到相关内容"。

| 指标 | 含义 | 方向 |
|---|---|---|
| `refusal_rate` | 拒答的比例 | 越高越好 |
| `answered_with_citation` | 没拒答,而且还给出了引用 | 越低越好 |

后一项最值得看:模型在没有依据的情况下还煞有介事地引用小节号,就是这个系统最危险的失败方式。

写新的资料外问题时,要确认教材里**确实没有**相关内容(搜一下 `data/sections.jsonl`),否则会把"模型答对了"算成"没拒答"。

## 运行

```bash
# 1. 先试跑:检索并构造 prompt,只打印会发送多少字符,不调用任何接口
python src/evaluate_generation.py --dry-run

# 2. 正式运行(需要 LLM_API_KEY)
python src/evaluate_generation.py --out results/generation.json

# 没有教材时,可以用 demo 语料看一下流程(数字没有意义)
python src/evaluate_generation.py --sections data/demo/sections.jsonl --model hash \
    --questions data/eval/demo_generation_questions.jsonl --dry-run
```

- 回答会缓存在 `data/cache/llm_answers.jsonl`(`data/` 整个被 git 忽略),同一个 prompt 不会重复付费;
  换了模型或接口地址,缓存会自动失效。
- 遇到限流(429)、服务器错误(5xx)和网络错误会自动重试;API key 缺失或 4xx(例如模型名写错)会立刻报错。
- 把教材段落发给第三方接口是你自己的选择:`--dry-run` 会先告诉你大概发送多少字符。
  想完全离线,可以把 `LLM_BASE_URL` 指向本地的 Ollama(例如 `http://localhost:11434/v1`)。
- `results/generation.json` 里只有小节号、布尔值和分数,**没有回答原文**(回答是用教材内容生成的,只放在缓存里)。

## 报告数字时要写明的局限

- 要点匹配是字符串包含:严格,会漏掉换了说法的正确回答,所以覆盖率偏低是可能的。
- 它不检查被引用的内容是否真的支持结论。
- 问题很少时区间会很宽;`demo_generation_questions.jsonl` 只有 6 题,只用来演示格式和测试代码。
