# 実験の出力例

GitHubのファイル画面でHTMLをダウンロードし、ブラウザで開いてください。画像はHTMLに入っています。

| レポート | 内容 |
| --- | --- |
| [最初の全顔出力](gpu_fullface_smoke.html) | 全顔1枚をQwen単体に入力。耳・眼・口鼻部のBox、部位スコア、説明の動作確認。 |
| [全顔A/Bの比較例](fullface_development_examples.html) | 学習側89枚の開発実験から選んだ代表例5枚。方式AとBの予測を比較。 |
| [SVMの寄与BoxとQwenの説明Box](spatial_context_examples.html) | 部位の切り出し画像6例。オレンジはSVMの寄与、緑はQwenが所見を記述した領域。 |

いずれも開発段階の出力例です。Boxの正解注釈や、未使用のM6・M7での性能評価は含まれません。

画像の出典は Lencioni, Sousa, Sardinha, Romero and Zanella (2021), [Automatic Pain Assessment in Horses, v3](https://data.mendeley.com/datasets/t8rtzcgwxm/3), Mendeley Data, DOI 10.17632/t8rtzcgwxm.3。ライセンスは [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。画像にリサイズ・切り出し・モデル出力の枠を加えています。
