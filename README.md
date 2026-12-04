# Lencioni facial-region experiments

[実験のHTML出力例と開き方](reports/README.md)

**全顔画像からのBounding Box生成を追加しました。**
部位切り出し版に加え、全顔版の2ベースライン、Boxの人手注釈、IoU評価、GPU試験があります。
- [全顔実験の手順・評価範囲](docs/FULLFACE.md)
- [DINOとQwenの現在の接続／将来の共同学習案](docs/ARCHITECTURE.md)
- [サーバーでの短時間GPU試験](docs/SERVER.md)

全顔ベースラインAでは予測スコアを文章で渡します。別の試作では、DINO＋SVMの判定値を領域ごとに分解し、寄与領域と入力画像をQwenに渡して説明します。実行方法と、分類の共同学習を試した別実験との違いは[構成と試作](docs/ARCHITECTURE.md#current-pilots)を参照してください。

耳・眼・口鼻部のHGS由来の所見を0/1/2で分類し、日本語で説明する独立実験です。
既存の `haf_explanation` のコード・キャッシュ・結果には書き込みません。
**これは馬全体のPain/No Pain、臨床診断、HGS総得点の分類ではありません。**

## 実装した範囲

- A: 凍結DINO ViT-B/8 → 部位別StandardScaler＋SVM → 固定予測と元画像によるQwen説明。
- B: Qwen3-VL-4B-Instructに画像1枚・対象部位・共通採点基準を与え、分類と説明を生成。
- C: LoRAは未実装・未学習。説明教師データも未確認です。
- DINOとQwenの共同学習（痛みの程度・Box・説明を1つの損失で学習）は `train_dino_qwen.py`。[手順](docs/ARCHITECTURE.md#end-to-end-training-train_dino_qwenpy)。A40での初回実行結果も同ページ（精度の根拠にはまだならない）。`--method` で共同学習 / DINOのみ学習→Qwenが説明 / Qwenのみ を切り替えられます。HAF全顔への転用は含めません。
- 推論スクリプトはオフライン専用です。`prepare_models.py --allow-download` だけが明示的に公式重みを取得します。サーバーへの自動接続・API課金処理はありません。

## データと確認済みの制約

出典:
- Mendeley V3: https://data.mendeley.com/datasets/t8rtzcgwxm/3 (CC BY 4.0)
- 原著: https://doi.org/10.1371/journal.pone.0258672
- HF: https://huggingface.co/datasets/oliveirabruno01/openfarm-horse-grimace-region
- HF監査対象版: `ba5799d2c29886e238f8a069fb3501d1d91444f5`
- 整理版生成コード: https://github.com/ob1-s/OpenFARM/blob/5fc50ee2633194d326b7e1844647b5b0127384f7/notebooks/data/horse_grimace_region_data.ipynb

`M1..M5 = train`、`M6,M7 = test` を固定します。M番号は元ファイル名から抽出した
**グループID**です。実個体に1対1対応すること、個体が分割間をまたがらないことは未確認です。
コード・レポートでも「horse-heldoutを検証済み」とは表現しません。

| 部位 | 元ファイルのコード | 0 | 1 | 2 |
|---|---|---:|---:|---:|
| ears | A | 1991 | 201 | 185 |
| eyes | B | 477 | 488 | 471 |
| mouth_nostrils | C | 505 | 393 | 136 |

これは今回の実配布・ローカル監査の件数です。論文記載の耳・口鼻部の件数とは一部異なります。
眼は眼窩の引き締まりと眼上部の緊張をまとめた領域ラベルです。口鼻部も複数所見を含みます。
`0=not_present / 1=moderately_present / 2=obviously_present` です。

- rawの学習3,931枚／テスト916枚だけを対象にします。
- balanced `train/test` はrawの抽出版です。4分割を足し合わせません。
- `Dataset-120` は既存の領域画像と重複するため、学習・独立テストに追加しません。
- 重複判定はJPEGバイトのSHA-256に加え、復号RGBの寸法＋全画素を使います。
- 同じ画像で部位・ラベル・M番号・splitが食い違えば停止します。
- 同一ラベル・グループの完全重複は1画像に集約し、元ファイルは削除しません。
- 学習2,896画像、テスト916画像になります。テストには今回完全重複がなく、全画像が残ります。
- 番号付きファイル名から元フレームの時刻や個体を推定しません。
- 完全重複なしでも個体独立・撮影系列独立とは限りません。近似重複候補は未解決です。
- Qwenの事前学習に本データが含まれていたかも未確認です。

重複除去後の各クラス件数:

| split | 部位 | 0 | 1 | 2 | 合計 |
|---|---|---:|---:|---:|---:|
| train | ears | 1252 | 108 | 93 | 1453 |
| train | eyes | 250 | 296 | 290 | 836 |
| train | mouth_nostrils | 308 | 218 | 81 | 607 |
| test | ears | 345 | 45 | 62 | 452 |
| test | eyes | 89 | 98 | 114 | 301 |
| test | mouth_nostrils | 54 | 78 | 31 | 163 |

## ディレクトリと処理

| ファイル | 役割 |
|---|---|
| `prepare_data.py` | ローカル元データ、または事前配置済みHF raw Parquetから台帳作成・照合・重複除去 |
| `audit_similarity.py` | pHashによる通常向き／左右反転の分割間類似候補。個体識別はしない |
| `extract_dino.py` | ローカルのDINOコードと重みだけで特徴抽出 |
| `train_svm.py` | trainだけで部位別SVMの選択・学習、開発用OOF予測を保存 |
| `predict_svm.py` | 学習済みSVMを固定してtest予測。fit処理なし |
| `qwen_infer.py` | A/B推論、入力だけを確認するdry-run、応答構造の検査 |
| `evaluate.py` | 同じ画像集合上の分類比較・混同行列・説明レビュー表 |
| `tests/test_pipeline.py` | 重み不要のCPUテスト。合成特徴と偽応答は実験結果ではない |

HAFから引き継いだ条件: DINO `dino_vitb8`、768次元、`ImageOps.pad` 224×224、
bicubic・黒埋め・ImageNet正規化。旧2値の閾値・馬対応表・動画平均集約・5枚選別は流用しません。
今回の分類は**領域画像ごと**です。SVMマージンは確率として扱いません。

## ローカルで完了した確認

実データの台帳は `data/prepared/manifest.csv`、監査は `data/prepared/audit.json`、
重複対応は `data/prepared/duplicate_members.csv` にあります。画像そのものは参照するだけです。
`runs/development_requests_B` は各部位2枚の実画像を確認した**入力のみ**のdry-runです。
このフォルダには予測や性能結果はありません。

**サーバー上で実DINOの特徴抽出と実Qwenの少量推論を実行しました。**
接続先で確認したGPUはNVIDIA A40です。結果と制約は [STATUS.md](docs/STATUS.md) を参照してください。
SVMを含むモデルA全体、分類精度、領域・説明の視覚的正しさは未検証です。
CPUテストは接続・分割・失敗処理を検証し、視覚的正しさを検証するものではありません。

## GPUサーバーでの実行

この節は実験を再現・拡張する手順です。永続保存先 `/workspace` を使います。
今回確認した環境はtorch 2.8.0+cu129、torchvision 0.23.0+cu129、Transformers 4.57.1です。

1. このディレクトリを `/workspace/JREP/lencioni_regions` に配置。
2. 元データを `/workspace/datasets/lencioni_mendeley` に配置。
3. 信頼できる公式DINOコード、公式ViT-B/8重み、Qwen3-VL-4B-Instructの完全なsnapshotを
   `/workspace/models` 以下に配置。明示的な取得手順は [SERVER.md](docs/SERVER.md) を参照。
4. サーバーのCUDAドライバーに合うPyTorch/torchvisionの組み合わせを準備。
   既存の互換なPyTorchを使用し、FlashAttentionは必須にせずSDPAを使います。
   `requirements-gpu.txt` を使う仮想環境も `/workspace` 内に作成してください。

Qwenの確認した公式config版は `ebb281ec70b05090aa6165b016eac8ec08e71b17`。
4B構成を検査しますが、同じ構成を持つ別チェックポイントとの重み同一性は保証しません。
Instructの公式snapshotを使用し、その版と取得元を実験記録に残してください。
重みのファイル名・サイズ、configハッシュ、実パラメータ数、snapshotディレクトリ名を記録します。

```bash
cd /workspace/JREP/lencioni_regions
export REGION_SOURCE=/workspace/datasets/lencioni_mendeley
export DINO_CODE=/workspace/models/dino
export DINO_WEIGHTS=/workspace/models/dino_vitbase8_pretrain.pth
export QWEN_WEIGHTS=/workspace/models/Qwen3-VL-4B-Instruct

# ローカルから持ち込んだ台帳は画像rootが異なるため、サーバー用の新しい台帳を作る。
python prepare_data.py --local-source "$REGION_SOURCE" --out data/server_prepared

# 元データの代わりにHF版を使う場合は、固定版のraw Parquetだけを事前配置する。
# python prepare_data.py --hf-parquet-dir /workspace/datasets/openfarm_parquet --out data/server_prepared
# この場合の画像rootは data/server_prepared（ここに独立コピーを作成）となる。

python audit_similarity.py --manifest data/server_prepared/manifest.csv \
  --images-root "$REGION_SOURCE" --out data/server_similarity

# まず開発用の少量入力を確認。モデル読み込みなし。
python qwen_infer.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --model B --dry-run --out runs/server_requests_B

# DINOはtrainのみを抽出。全3部位を対象とする。
python extract_dino.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --split train --dino-repo "$DINO_CODE" --checkpoint "$DINO_WEIGHTS" --out runs/dino_train

# train内でSVMを選択。testの特徴・ラベルは学習へ渡さない。
python train_svm.py --manifest data/server_prepared/manifest.csv \
  --features runs/dino_train/features.npz --out runs/svm

# まず各部位2枚ずつ。Aはnested OOF予測を使い、学習画像へのin-sample予測を避ける。
python qwen_infer.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --model A --classifier-predictions runs/svm/development_predictions.jsonl \
  --model-path "$QWEN_WEIGHTS" --out runs/dev_A_smoke
python qwen_infer.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --model B --model-path "$QWEN_WEIGHTS" --out runs/dev_B_smoke
python evaluate.py --manifest data/server_prepared/manifest.csv \
  --predictions runs/dev_A_smoke/predictions.jsonl runs/dev_B_smoke/predictions.jsonl \
  --out runs/dev_comparison_smoke
```

上の少量推論が通った後、必要ならtrain側で `--limit-per-region 0` の開発比較を実施します。
プロンプトや設定の選択はtrain側だけで完了させます。開発結果を見てプロンプトを調整した場合、
開発成績は最終性能とみなしません。少量6画像の精度も性能の根拠にはしません。

設定を固定した後のtest評価は**別工程**です。近似重複候補とM番号の未確認性を報告に残します。

```bash
python extract_dino.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --split test --dino-repo "$DINO_CODE" --checkpoint "$DINO_WEIGHTS" --out runs/dino_test
python predict_svm.py --manifest data/server_prepared/manifest.csv --features runs/dino_test/features.npz \
  --classifiers runs/svm/classifiers.pkl --out runs/svm_test
python qwen_infer.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --model A --split test --limit-per-region 0 --classifier-predictions runs/svm_test/predictions.jsonl \
  --model-path "$QWEN_WEIGHTS" --out runs/test_A
python qwen_infer.py --manifest data/server_prepared/manifest.csv --images-root "$REGION_SOURCE" \
  --model B --split test --limit-per-region 0 --model-path "$QWEN_WEIGHTS" --out runs/test_B
python evaluate.py --manifest data/server_prepared/manifest.csv \
  --predictions runs/test_A/predictions.jsonl runs/test_B/predictions.jsonl --out runs/test_comparison
```

すべての出力先は既存ディレクトリへの上書きを拒否します。再実行時は新しいrun名を使います。
途中失敗時の応答はJSONLに残り、黙って除外しません。再開・キャッシュ混合は今回は実装していません。
SVMのpickleはこの実験で自分が生成したものだけを読み込んでください。

## モデル選択とリーク対策

- 各部位に独立のSVM。標準化は常にそのfoldの学習画像だけでfit。
- 初期候補はlinear、C=0.1/1/10。`--kernels linear rbf` で事前指定比較も可能。
- trainのM1〜M5だけで、外側5グループ・内側4グループのnested CVによる開発用OOF予測。
- 最終ハイパーパラメータはtrain内の5グループ検証の平均Macro-F1で選び、train全体へ再適合。
- testはfit・C選択・プロンプト選択・停止条件に使わない。予測コマンドも分離。
- 事前学習済みの凍結DINOはラベル非依存。train/testで同じ重み・コード・前処理を要求。
- A/Bとも同じsample IDの画像1枚ずつを入力。分類器による画像の選別なし。
- Qwenへ正解、M番号、元パス、元ファイル名を文字列で渡さない。画像＋部位＋基準のみ。
- AにはSVMの予測だけを追加。予測との不一致所見も記述でき、無理に正当化させない。
- テストに近似重複候補があることを、分類性能を見てから都合よく除外する理由にしない。
  除外方針を変更する場合は性能と独立した監査根拠・全方式共通の固定台帳で新しい実験にする。

## 保存・評価

予測JSONLには `sample_id, region, group_id, split, true_score, predicted_score, model, status`、
説明、観察所見、不確実性、元応答、入力テンプレートの版・ハッシュ、台帳ハッシュを記録します。
`true_score` は生成終了後の評価用記録で、モデルへのプロンプトには入りません。
`requests.jsonl` と `run.json` に再現情報を保存します。

- 部位別Accuracy、Macro-F1、MAE、3×3混同行列、クラス別件数・Precision/Recall/F1。
- グループ別成績とグループ平均Macro-F1も出力。実個体単位の性能とは断定しない。
- Bの不正JSON等は予測null。Accuracy/Macro-F1では失敗に数える。
  MAEは有効予測だけの値とcoverageを併記し、不正出力を最大誤差2とした値も出力。
  混同行列に入らない不正予測は正解クラス別件数を別記。
- Aの説明失敗でSVM分類を消さない。分類性能と生成失敗率を別々に保存。
- 同じ画像集合で比較し、不一致なら標準では停止。
  `--allow-partial` は明示的な部分比較のみで、対象外件数を報告。
- `schema_score_consistent` はJSONの型・値とAの固定スコアの一致だけ。
  説明文の意味や視覚的正しさの自動評価ではない。
- `human_review.csv` の整合性・視覚的根拠・幻覚・評価者欄は空欄。
  独立した評価者が画像と照合する。分類正解率を説明正確性に転用しない。
  このCSVは方式名を含む作業用表であり、盲検評価システムではない。

## 軽量テスト

```bash
python -B -m pytest -q -p no:cacheprovider
```

合成特徴・偽Qwen応答を一時ディレクトリにのみ作り、nested CVからA/Bの保存・比較までを検証。
実DINO/Qwenの成績や推論の動作確認としては報告しません。

## 次段階

1. 少量GPU試験の応答を確認し、評価不能・スコアと説明の不整合を明示する。モデルA全体の実行はSVM学習後に検証。
2. train側でプロンプトとSVM条件を確定後、固定testを評価。
3. 専門家による説明評価。説明教師がなければLoRAは分類学習と説明学習を分けて計画。
4. DINO-Qwen接続やHAF転用は別実験。M番号の意味・撮影系列の情報復元も継続課題。
