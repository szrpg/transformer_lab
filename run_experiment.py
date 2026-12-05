"""Run one experiment using the existing transformer_lab classes."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4


def fingerprint(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def generation_logging(config):
    """Options for tracing the trained model during generation."""
    options = config.get("logging", {})
    if not isinstance(options, dict) or options.keys() - {"logits", "attention"}:
        raise ValueError("[logging] には logits と attention を指定できます。")
    logits = options.get("logits", True)
    attention = options.get("attention", "off")
    if not isinstance(logits, bool):
        raise ValueError("logging.logits は true または false を指定してください。")
    if attention not in ("off", "last_query", "full"):
        raise ValueError('logging.attention は "off", "last_query", "full" のいずれかです。')
    return {"logits": logits, "attention": attention}


def generate_probe(model, generator, tokenizer, prompt_ids, max_new_tokens, logging):
    """Capture the exact forward passes used by the existing single-sequence Generator."""
    if not logging["logits"] and logging["attention"] == "off":
        return generator.generate(prompt_ids, max_new_tokens=max_new_tokens), None

    steps = []

    def record_step(_model, inputs, output):
        logits, attention_by_layer = output
        prefix_ids = inputs[0][0].detach().cpu().tolist()
        step = {
            "step": len(steps) + 1,
            "prefix_ids": prefix_ids,
            "prefix": tokenizer.decode(prefix_ids),
        }
        if logging["logits"]:
            # 次の1文字を選ぶ直前の生スコア。配列の添字は vocab の ID。
            step["logits"] = logits[0, -1, :].detach().cpu().tolist()
        if logging["attention"] != "off":
            step["attention"] = []
            for weights in attention_by_layer:
                # バッチ次元を除き、ヘッドごとに分けたまま保存する。
                rows = weights[0]
                if logging["attention"] == "last_query":
                    rows = rows[:, -1, :]
                step["attention"].append(rows.detach().cpu().tolist())
        steps.append(step)

    hook = model.register_forward_hook(record_step)
    try:
        ids = generator.generate(prompt_ids, max_new_tokens=max_new_tokens)
    finally:
        hook.remove()

    generated_ids = ids[len(prompt_ids):]
    if len(steps) != len(generated_ids):
        raise RuntimeError("生成ステップ数と forward の記録数が一致しません。")
    for step, selected_id in zip(steps, generated_ids, strict=True):
        step["selected_id"] = selected_id
        step["selected_token"] = tokenizer.decode([selected_id])
    return ids, steps


def local_code_version(project):
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=project, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit = None

    # 作業中の変更も区別できるよう、読み込んだプロジェクト直下の .py の版を記録する。
    files = {}
    for module in tuple(sys.modules.values()):
        name = getattr(module, "__dict__", {}).get("__file__")
        if isinstance(name, str) and name.endswith(".py"):
            path = Path(name).resolve()
            if path.parent == project:
                files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"git_commit": commit, "source_sha256": files}


def run(config, historical):
    import torch

    from character_tokenizer import CharacterTokenizer
    from evaluator import Evaluator
    from generator import Generator
    from gpt_model import GPTModel
    from text_data_builder import TextDataBuilder
    from trainer import Trainer

    data = config["data"]
    model_config = config["model"]
    training = config["training"]
    generation = config["generation"]
    logging = generation_logging(config)
    if training["num_steps"] < 1 or training["log_every"] < 1:
        raise ValueError("num_steps と log_every は1以上にしてください。")
    if generation["max_new_tokens"] < 1:
        raise ValueError("max_new_tokens は1以上にしてください。")

    # 語彙を決めるのは学習用の文章だけ。文の順番とバッチの作り方もデモと同じ。
    tokenizer = CharacterTokenizer("".join(data["train"]))
    builder = TextDataBuilder(tokenizer)
    train_x, train_y = builder.build_batch(data["train"])
    eval_x, eval_y = builder.build_batch(data["evaluation"])

    requested = config["device"]
    if requested == "auto":
        requested = "mps" if torch.backends.mps.is_available() else "cpu"
    device = torch.device(requested)
    torch.manual_seed(config["seed"])
    model = GPTModel(vocab_size=tokenizer.vocab_size, **model_config).to(device)
    trainer = Trainer(model, learning_rate=training["learning_rate"])
    trainer.fit(
        train_x.to(device), train_y.to(device),
        num_steps=training["num_steps"], log_every=training["log_every"],
    )

    evaluator = Evaluator(model)
    metrics = {}
    for label, x, y in [("train", train_x, train_y), ("evaluation", eval_x, eval_y)]:
        scores = evaluator.evaluate(x.to(device), y.to(device))
        metrics[label] = scores
        print(f"{label}: Loss = {scores['loss']:.4f}, Accuracy = {scores['accuracy']:.1%}")

    generator = Generator(model)
    predictions = []
    for probe in generation["probes"]:
        prompt_ids = tokenizer.encode(probe["prompt"])
        ids, steps = generate_probe(
            model, generator, tokenizer, prompt_ids, generation["max_new_tokens"], logging
        )
        continuation = tokenizer.decode(ids[len(prompt_ids):])
        prediction = {
            **probe,
            "continuation": continuation,
            "task_match": continuation == probe["expected"],
        }
        if steps is not None:
            prediction["steps"] = steps
        predictions.append(prediction)
        print(f"{probe['prompt']} → {continuation}（正解: {probe['expected']}）")

    replay = None
    if historical is not None:
        actual = [p["continuation"] for p in predictions]
        if len(historical["continuations"]) != len(actual):
            raise ValueError("照合用ログとプロンプト件数が一致しません。")
        hits = sum(a == b for a, b in zip(actual, historical["continuations"], strict=True))
        replay = {**historical, "matches": hits, "total": len(actual)}
        print(f"前回の {historical['device']} の生成結果と一致: {hits}/{len(actual)}")

    return {
        "metrics": metrics, "generations": predictions, "historical_comparison": replay,
        "logging": logging, "vocab": tokenizer.vocab, "optimizer": type(trainer.optimizer).__name__,
        "optimizer_defaults": trainer.optimizer.defaults,
        "environment": {"device": str(device), "python": platform.python_version(),
                        "torch": str(torch.__version__), "platform": platform.platform()},
        "code": local_code_version(Path(__file__).resolve().parent),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()
    raw = args.config.read_bytes()
    config = tomllib.loads(raw.decode("utf-8"))
    config_id = fingerprint(config)
    # 出力の詳しさだけを変えた実験でも、従来の参照結果と照合できる。
    experiment_id = fingerprint({key: value for key, value in config.items() if key != "logging"})

    historical = None
    reference_bytes = None
    if "reference" in config:
        reference_path = args.config.resolve().parent / config["reference"]
        reference_bytes = reference_path.read_bytes()
        reference = json.loads(reference_bytes)
        by_config = reference["by_config"]
        reference_id = config_id if config_id in by_config else experiment_id
        if reference_id in by_config:
            historical = {"device": reference["observed_device"],
                          "continuations": by_config[reference_id]}

    started = datetime.now(UTC)
    report = run(config, historical)
    report.update({"started_utc": started.isoformat(), "config_sha256": config_id,
                   "experiment_sha256": experiment_id, "data_sha256": fingerprint(config["data"])})

    args.output_dir.mkdir(parents=True, exist_ok=True)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    destination = args.output_dir / f"{args.config.stem}_{stamp}_{uuid4().hex[:8]}"
    # 完了した1回分をまとめて保存する。同じ設定で再実行しても別のフォルダになる。
    with tempfile.TemporaryDirectory(dir=args.output_dir) as tmp:
        stage = Path(tmp) / "run"
        stage.mkdir()
        (stage / "config.toml").write_bytes(raw)
        if reference_bytes is not None:
            ref_name = Path(config["reference"])
            if not ref_name.is_absolute() and ".." not in ref_name.parts:
                target = stage / ref_name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(reference_bytes)
        (stage / "result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        stage.rename(destination)
    print(f"保存先: {destination}")


if __name__ == "__main__":
    main()
