"""纯正文推理命令；不访问目标域数据，也不进行模型选择。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.inference import load_text_detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--allow-code-change", action="store_true")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text", action="append", help="可重复传入，每项一篇正文")
    inputs.add_argument("--text-file", help="UTF-8 文件，一行一篇正文")
    args = parser.parse_args()
    texts = args.text or Path(args.text_file).read_text(encoding="utf-8").splitlines()
    if not texts or any(not text.strip() for text in texts):
        parser.error("需要非空正文；空行请从输入文件移除")
    model, cfg = load_text_detector(args.run_dir, args.device, args.allow_code_change)
    probabilities = model.predict_texts(texts)
    print(
        json.dumps(
            {
                "model_id": cfg["model_id"],
                "implementation_variant": cfg["implementation_variant"],
                "results": [
                    {"p_fake": p, "class_id": int(p >= 0.5)} for p in probabilities
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
