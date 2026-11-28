# sarashina-med-lora-kd

sarashina2.2-0.5B-instruct に医療ドメインの回答蒸留（sequence-level KD）を LoRA で行うコードです。無料版 Google Colab（T4 GPU）で動くように作っています。

## 構成

| ファイル | 内容 |
| --- | --- |
| `colab_pipeline.ipynb` | Colab 用ノートブック。上から実行すると生成・学習・評価まで進む |
| `seeds.py` | 質問生成のシード（診療科 × カテゴリ × 質問者） |
| `generate_data.py` | 教師モデルで質問・回答を生成し、重複除去と自動審査をして train/val/test に分ける |
| `train_lora.py` | LoRA 学習。回答部分だけで損失を取る |
| `eval_igakuqa.py` | IgakuQA（医師国家試験 2018〜2022）でベースと LoRA の正答率を比べる |

## モデル

- 生徒: [sbintuitions/sarashina2.2-0.5b-instruct-v0.1](https://huggingface.co/sbintuitions/sarashina2.2-0.5b-instruct-v0.1)（MIT）
- 教師: [tokyotech-llm/Medical-Qwen3-Swallow-8B](https://huggingface.co/tokyotech-llm/Medical-Qwen3-Swallow-8B)（Apache 2.0）を vLLM で 4bit 量子化して使用
- LoRA: rank 16 / alpha 32 / q,k,v,o,gate,up,down の全線形層。学習パラメータ 10,076,160 個、fp32 で約 40MB

## 使い方

1. Colab で `colab_pipeline.ipynb` を開き、ランタイムを T4 GPU にする
2. 設定セルで `RUN_NAME` と `N_TARGET`（試作 200 / 本番 5000）を決める
3. すべてのセルを実行する。結果は Google ドライブの `MyDrive/sarashina_med_kd/<RUN_NAME>/` に保存され、途中で切れても再実行で続きから再開する

## 注意

教師・生徒ともに研究開発用で、医療機器として検証されていません。学習したモデルの回答を医療上の判断に使わないでください。
