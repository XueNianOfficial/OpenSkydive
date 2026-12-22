# Supporting OpenSkydive

[简体中文](./SPONSORS.md) | English · [Project Home](./README.en.md) · [Reproduce Locally](./docs/REPRODUCE.en.md)

If you want to see a local desktop assistant that reads the screen and handles mid-flight corrections on consumer hardware, consider [sponsoring OpenSkydive on Afdian](https://afdian.com/a/xuenian?utm_source=copylink&utm_medium=link). Direct sponsorship requires no GitHub Issue.

The central open question is: **on a GPU with much less VRAM, can the model still catch `"算了"` (*"never mind"*) in time without clicking the wrong target?** Most published runs so far come from a single RTX 5090. Answering this requires wider hardware coverage, more varied phrasings, and more failure traces.

| What You Can Contribute | Experiments It Enables | Publicly Verifiable Outputs |
|---|---|---|
| GPU hours or funding | Distilling smaller vision models, low-precision inference, multi-seed runs | Peak VRAM, latency, accuracy, and full reproduction commands |
| Test time on varied GPUs | Comparing VRAM tiers, screen resolutions, and capture pipelines | Latency distributions and failure breakdowns on a shared task suite |
| Hard Chinese instructions & UI edge cases | Testing reversals, negations, explicit counts, occlusion, and layout shifts | Redacted test cases, regression results, and offline failure replays |

If you can contribute compute, hardware access, or joint testing, please [open a resource collaboration issue](https://github.com/XueNianOfficial/OpenSkydive/issues/new?template=sponsorship.en.md) describing what you can offer and what you want verified. Never post payment details, API keys, remote credentials, or personal data in public issues.

Stars, independent reproduction logs, and critiques of our experimental methodology are equally welcome. We always ask permission before listing any supporter by name.
