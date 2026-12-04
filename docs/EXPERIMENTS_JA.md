# 実験手順：3つの方式をコマンドで切り替える

`train_dino_qwen.py` の `--method` で、次の3方式を同じデータ・同じ出力形式・同じ評価で比較できます。

| `--method` | 学習するもの | スコア・痛みの程度・Boxを決めるもの | 説明文を書くもの |
|---|---|---|---|
| `end_to_end`（既定） | projector、DINO最終ブロック、Qwen LoRA | Qwen（DINOトークンと自身の視覚エンコーダを参照） | Qwen（学習あり） |
| `dino_then_llm` | DINO最終ブロックと線形ヘッド | DINOヘッド | 凍結Qwen（画像とDINOの判定を文章で受け取る） |
| `llm_only` | Qwen LoRA | Qwenのみ（DINOは使わない） | Qwen（学習あり） |

## 0. 準備

サーバー（student-gpu、A40）の `/workspace/JREP/lencioni_regions` に、zip内の次のファイルを上書き・追加してください。

- `train_dino_qwen.py`（更新）
- `locate_crops.py`（新規）
- `tests/test_dino_qwen.py`（新規）
- `docs/ARCHITECTURE.md`、`docs/EXPERIMENTS_JA.md`、`README.md`

以下のコマンドはすべて次のディレクトリで実行します。

```bash
cd /workspace/JREP/lencioni_regions
```

配線の確認（重み不要、1分以内）：

```bash
/workspace/venvs/jrep/bin/python -B -m pytest -q -p no:cacheprovider tests/test_dino_qwen.py
```

## 1. Boxの教師データを作る（最初に1回だけ）

データセット付属の部位切り出し画像を全顔画像の中から探し、その位置をBoxの教師にします。

```bash
/workspace/venvs/jrep/bin/python -B locate_crops.py --manifest data/server_fullface/fullface_manifest.jsonl --images-root /workspace/datasets/lencioni_mendeley --out runs/crop_boxes
```

`runs/crop_boxes/summary.json` で `accepted` が `targets` と同じ（267）であることを確認してください。
これは人手で確認した解剖学的Boxではなく、データセット作成者の切り出し位置です。

## 2. 3方式を実行する

```bash
/workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method end_to_end --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/cmp_end_to_end_s42
```

```bash
/workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method dino_then_llm --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/cmp_dino_then_llm_s42
```

```bash
/workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method llm_only --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/cmp_llm_only_s42
```

まとめて実行する場合：

```bash
for m in end_to_end dino_then_llm llm_only; do /workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method $m --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/cmp_${m}_s42; done
```

目安（A40、既定の300ステップ）：`end_to_end` 約7分・14 GB、`dino_then_llm` 約1.5分・9 GB、`llm_only` 約5分・13 GB。

注意：
- `--out` は毎回新しいフォルダ名にしてください。既存フォルダへの上書きは拒否されます。
- 学習はM1〜M4（66枚）、評価は `--held-out` のグループ（既定M5、23枚）です。**M6/M7は最終評価用なので使いません。**

## 3. 主なオプション

| オプション | 既定値 | 意味 |
|---|---|---|
| `--steps` | 300 | 学習ステップ数（1ステップ=1画像） |
| `--lr` | 1e-4 | 学習率（DINO最終ブロックはこの0.1倍） |
| `--seed` | 42 | 乱数シード |
| `--held-out` | M5 | 開発評価に使うグループ（M1〜M5） |
| `--dino-grid` | 7 | DINOトークンの1辺の数（1, 2, 4, 7, 14, 28） |
| `--max-new-tokens` | 320 | 生成の最大トークン数 |
| `--projector-only` | オフ | `end_to_end` のみ：DINOとQwenを凍結しprojectorだけ学習 |
| `--no-qwen-vision` | オフ | `end_to_end` のみ：Qwen自身の視覚エンコーダに画像を渡さない |

全オプションは `train_dino_qwen.py -h` で確認できます。

## 4. 結果の見方

各 `--out` フォルダに次のファイルができます。

| ファイル | 内容 |
|---|---|
| `summary.json` | 学習前（`before`）・学習後（`after`）の指標。まずこれを見る |
| `predictions_after.jsonl` | 開発用23枚それぞれの正解と生成された回答（説明文を含む） |
| `training.jsonl` | ステップごとの損失 |
| `first_step.json` | 最初のステップで各部品に勾配が届き、更新されたことの確認 |
| `run.json` | 引数・ハッシュ・環境など再現用の情報 |
| `trained_parameters.pt` | 学習したパラメータ |

`summary.json` の主な指標：
- `invalid_answers`：JSONとして不正な回答の数（0が望ましい）
- `pain_level.accuracy` / `macro_f1`：痛みの程度（3クラス）
- `pain_binary_accuracy`：痛みあり／なし
- `regions.<部位>.score.accuracy`：部位スコア（耳・眼・口鼻部）
- `regions.<部位>.mean_iou_including_misses`：BoxのIoU
- `after_blank_dino`（`end_to_end` のみ）：DINOトークンを空にしたときの成績。`after` との差がDINOの寄与

`before` は学習前の状態です。`llm_only` ではゼロショットのQwen、`dino_then_llm` ではランダムなヘッドに相当します。

## 5. 現時点の結果と注意

既定設定・1回ずつの結果は [ARCHITECTURE.md](ARCHITECTURE.md) の最後の表にあります。**これは動作確認であり、精度の根拠ではありません。**

- 開発用23枚のうち18枚が痛みありなので、常に「痛みあり」と答えるだけで痛みあり／なしは0.78になります。必ずこの値と比べてください。3クラスでは最多クラスだけを答えると0.48です。
- 1シード・23枚では方式間の差は判断できません。
- `dino_then_llm` は既定設定では学習不足です（損失0.69、Boxが不正確）。公平な比較の前に調整が必要です。
- `dino_then_llm` の説明文は学習も採点もされていません。DINOの判定が誤っていても、Qwenがそのまま追認する例がありました。
- 説明文の教師は、ラベルから機械的に作った定型文です。専門家の記述ではありません。

## 6. 次にやってほしい実験

1. **シードを変えて繰り返す**（3方式 × シード3つ以上）。平均とばらつきを報告してください。

```bash
for s in 1 2 3; do for m in end_to_end dino_then_llm llm_only; do /workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method $m --seed $s --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/cmp_${m}_s$s; done; done
```

2. **`dino_then_llm` の調整**。例：ステップ数と学習率を増やす。

```bash
/workspace/venvs/jrep/bin/python -B train_dino_qwen.py --method dino_then_llm --steps 2000 --lr 3e-4 --annotations runs/crop_boxes/crop_boxes.jsonl --out /workspace/JREP/lencioni_regions/runs/dino_then_llm_2000_3e-4
```

3. **開発グループを変える**（`--held-out M1` 〜 `M5`）。5通りの平均を取ると23枚より安定します。
4. 設定の選択はすべてM1〜M5の中で行い、設定を固定するまでM6/M7は評価しないでください。

実験ごとに、コマンド、`--out` フォルダ名、`summary.json` の主な数値、気づいた点を記録してください。
