# RF005 のアトラス登録で内部構造を一致させるには

2026-12-08。対象は SHIELD 透明化ラットと Waxholm Space。今回は既存の登録結果、原著、実装、利用者と開発者の公開 Issue を照合した。

## RF005 の残差を踏まえた追加調査

**最も直接的な先例は、透明化ラット半脳の自家蛍光を Waxholm MRI に合わせた Branch らの研究である。** 欠損を含む標本でも、対応する組織がある確率を位置ごとに推定し、その確率で各位置から変形に加わる力を調整できる。標本側の暗い裂け目がどの解剖ラベルに相当するかは別の問いであり、この方法でも確定できない。[Branch らの2019年プレプリント](https://sites.krieger.jhu.edu/gallagher-lab/files/2021/03/Branch-2019.pdf) · [原理を記載した Tward らの原著](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2020.00052/full)

| 問題 | 先行研究での対処と検証 |
|---|---|
| 欠損や明暗差が誤った対応を作る | Branch らはラット自家蛍光と MRI の輝度の対応、滑らかな変形、損傷・背景らしさを反復して推定した。2019年稿のラットでの根拠は皮質・皮質下の重ね合わせ図。同系統の CloudReg にはラットと Waxholm の例があり、別のマウス3標本で、読み取れる内部・外部の目印を調べた標本別平均誤差は227、242、274 µmだった。[Branch](../summaries/2019-branch-cleared-rat-waxholm.md) · [Tward](../summaries/2020-tward-missing-tissue.md) · [CloudReg](../summaries/2021-chandrashekhar-cloudreg.md) |
| 外形を詰めるほど内部が崩れる | Schubert らはラット組織と Waxholm で、変形の自由度を上げると全脳の重なりが0.97–0.98になっても前脳内に不自然な変形が出ることを示した。自由度を下げ、処理で大きく動いた嗅球の断面を登録計算から除き、独立に描いた海馬複合体の境界を比較した。受容体標本では海馬の結果が改善した。隣接構造を壊すほどの局所修正は避け、残差を記録した。[Fig. 6 と Discussion](https://www.frontiersin.org/journals/neuroanatomy/articles/10.3389/fnana.2016.00051/full) · [読書メモ](../summaries/2016-schubert-waxholm-deformation.md) |
| 透明化後の形や脳室の開きが参照と違う | Tian らは同じマウスを頭蓋内の固定状態で MRI 撮像し、SHIELD 後の光学像を15–20組の手動対応点と自動変形で戻した。変形は領域依存で、固定状態の MRI にも脳室虚脱が残った。Perens らは iDISCO+ マウスの光学参照で脳室が既存アトラスより広く、脈絡叢信号を隣へ誤配分しうると記載した。光学参照の作製時に脳室近傍の注釈を手修正した。[Tian](../summaries/2023-tian-shield-same-brain-mri.md) · [Perens](../summaries/2021-perens-lsfm-atlas.md) |
| 内部精度の判定 | MIRACL はマウスの自家蛍光で変形を推定し、線条体・海馬・視床・皮質などで別に読んだ平均約30点／匹を検証に使った。脳卒中モデル10匹の CLARITY → Allen の平均誤差は130 ± 40 µm。標本、採点構造、比較対象が違うため、RF005 の合格値には転用できない。[Goubran](../summaries/2019-goubran-miracl.md) |

今回の追加調査はラット半脳と Waxholm を優先し、同じ透明化法での変形、変形自由度、内部の精度評価を対照にした。Google Drive の書名検索で Goubran らの PDF を確認し、他は主に公開原著、著者公開稿、学位論文の対応表を読んだ。関連するラット同一個体の学会報告には、アフィン変換でかなり対応した例もある。いずれにも RF005 の再登録や位置誤差の新規測定は含まれない。[同一個体ラットの学会報告メモ](../summaries/2024-hanmer-rat-same-specimen.md)

## 先行調査と公開 Issue

**同じ種類の問題は報告されている。** 最も近い解剖学的な先例は Perens らの透明化マウス脳で、標準アトラスより光学テンプレートの脳室が広く、脈絡叢の蛍光が隣の領域に割り当てられうると報告している。欠損の先例は ABBA の Issue 117 にあり、部分的に嗅球や小脳を失った切片では自動登録の結果が安定しなかった。どちらも RF005 の原因を特定する証拠とは異なる。 [Perens らの原著](https://pmc.ncbi.nlm.nih.gov/articles/PMC8233272/) · [ABBA の利用者報告](https://github.com/BIOP/ijp-imagetoatlas/issues/117)

## 実装と評価

| 手法 | 内部の何を使い、どのように動かすか | 解剖学的な検証と適用範囲 |
|---|---|---|
| BrainJ | 標本・アトラスそれぞれの脳マスク内で、構造画像の輝度の対応を Mattes 相互情報量で採点する。アフィンで全体を合わせ、3D B-spline の制御点を移動する。標準の全脳設定に、核や脳室ごとの目的関数はない。 | マウスの連続組織切片を再構成するワークフロー。過去の良い結果は、当時の標本の構造像と参照像に対応が十分あった場合と整合する。RF005 の MRI–蛍光間で同等の対応が得られるかは未検証。[マクロ・設定・Issue の記録](../summaries/2020-botta-brainj.md) |
| aMAP / brainreg の NiftyReg 系 | 全体位置合わせの後、局所制御格子を動かす。aMAP 原著は相互情報量と相互相関を比較して、128 ビンの正規化相互情報量を採用。変形の急な曲がりには罰則をかけた。 | aMAP は評価用のマウス4脳・9構造で、人の合意輪郭に対する Dice 中央値が自動 0.92、人 0.91。設定変更に対して少数の目印間距離では拾えなかった差が領域の重なりで検出された。[aMAP 原著と brainreg の Issue](../summaries/2016-niedworok-amap.md) |
| ABBA v0.25.0 | Waxholm ラットの冠状断では DeepSlice が前後位置・切断角度などを初期化。その後、各断面のアトラス画像と標本画像で Elastix のアフィン、2D B-spline を計算する。複数の構造チャンネルがあれば、対応させた画像対が等しく寄与する。BigWarp では同じ構造の点を人が指定できる。 | 原著は自動登録直後と手動修正後の各段階を専門家の輪郭と Dice で比較した。独立な断面変形を連ねて使う場合には前後方向の連続性も調べる必要がある。[原著・v0.25.0 手順・Issue](../summaries/2025-chiaruttini-abba.md) |
| mBrainAligner | アトラスの領域境界が交わる点や強く曲がる点を複数の断面方向から抽出。標本側では近傍の濃淡勾配、輪郭の向き、学習済みの領域確率を手掛かりに対応を推定する。隣り合う目印の位置関係を保つように同時に動かし、滑らかな3D変形を求める。 | 著者公開稿の比較は同じ全体位置合わせから開始。マウス fMOST 31脳の6領域で各領域の Dice 中央値は 0.82–0.90。ラットの Waxholm 用の学習特徴と目印は別途検証が必要。[原著・公開稿・コード](../summaries/2022-qu-mbrainaligner.md) |
| Perens らのライトシート用アトラス | 透明化脳の自家蛍光で平均参照像を作る。Allen の領域ラベルを移すときは全脳を合わせた後、6つの大きな解剖群を別々に再登録し、脳室近傍を手修正。各標本を登録するときには、その作成済み光学参照を使える。 | 同じ手順でマウス10脳を光学参照と Allen に登録し、全脳に分布する27点の大半で光学参照の位置誤差が小さかった。標本の処理は iDISCO+。[原著・比較条件](../summaries/2021-perens-lsfm-atlas.md) |

ラットにも直接の先例がある。Gubra のグループは摘出前 MRI と AdipoClear 系の摘出後ライトシート像からラットの平均参照像を作り、Waxholm → MRI → ライトシートの順で領域定義を移している。2024年のポスターでは MRI 16脳、ライトシート30脳で、テンプレート間隔は25 µm。これは標準座標を保ちながら撮像法の差を一度まとめて吸収する方法の実例である。RF005 に適用できる版の参照像・ラベル・変換一式の入手性と、SHIELD 標本での内部境界精度は今回確認できなかった。 [ラットの一次資料と条件](../summaries/2024-barrado-rat-template.md)

## GitHub で過去に何が議論されたか

| プロジェクト | 投稿内容 | 返信・確認された結果 |
|---|---|---|
| ABBA | 矢状切片の嗅球または小脳が欠け、矩形の範囲を指定しても外側の切片で結果が不安定。 | 開発者は BigWarp の対応点を提案。投稿者は通常7–8点の手動指定で自分の標本が実用的に合ったと返信。定量誤差は示していない。[Issue 117 と返信](https://github.com/BIOP/ijp-imagetoatlas/issues/117#issuecomment-984824866) |
| ABBA のラット用 DeepSlice | Waxholm の版と左右非対称性が発端。開発者はローカル実行時の Keras 互換性を修正して Issue を閉じた。旧環境の49切片では、断面の横・縦倍率が約0.32・0.52になり、前後位置や角度も乱れた。 | Keras 2 互換環境では倍率が等方的な約1倍に戻り、前後方向の並びと角度が安定したという開発者報告。修正は v0.25.0 タグの履歴に含まれる。左右別の領域境界精度や脳室幅の評価は示されていない。RF005 の保存済み3D登録は DeepSlice を経由しない。[Issue 220 の終了コメント](https://github.com/BIOP/ijp-imagetoatlas/issues/220#issuecomment-5483008034) · [修正と49切片での結果](https://github.com/BIOP/ijp-imagetoatlas/commit/c0642f8c9982371e6d1ee0137f4f5eb2acb52764) · [v0.25.0 までの履歴](https://github.com/BIOP/ijp-imagetoatlas/compare/c0642f8c9982371e6d1ee0137f4f5eb2acb52764...ImageToAtlasRegister-0.25.0) |
| BrainJ | 後方約3 mmの連続切片は相互に整列したが、アトラス登録で小脳が大脳皮質に対応してしまった。 | 調査時点で返信なし。前後位置の初期化や撮像範囲の誤対応に近い事例。[Issue 16](https://github.com/lahammond/BrainJ/issues/16) |
| brainreg | ライトシート標本でパラメータを変えても精度が不足。別件ではアトラスを替えたときに2標本で画像がゆがんだ。 | 前者はフォーラム案内。後者は投稿者が Allen に戻し、開発者は参照像との組合せを指摘。後方半分だけの取得に対しては開発者が2Dの ABBA も候補に挙げた。[精度の報告](https://github.com/brainglobe/brainreg/issues/138) · [参照像による差](https://github.com/brainglobe/brainreg/issues/95) · [欠損の事例](https://github.com/brainglobe/brainreg/issues/241) |
| aMAP の Python 実装 | スキャンした前後範囲に合わせてアトラスの一部だけを使いたいという要望。 | 機能要望であり、内部精度の改善測定はない。[Issue 18](https://github.com/SainsburyWellcomeCentre/amap_python/issues/18) |
| mBrainAligner | 公式コードを収録した Vaa3D リポジトリでは切片数と補間の質問があった。 | そこに RF005 と同様の脳室の開き・内部境界ずれを検証した報告は見つからなかった。[Issue 45](https://github.com/Vaa3D/vaa3d_tools/issues/45) |
| Gubra | 2021 年論文の光学アトラス配布リポジトリの公開 Issue は0件。 | 脳室の差を直接報告した場所は原著の考察。マウス用の別のマルチモーダル配布物にはラベル値の報告があり、ラベル番号の問題を解剖学的誤登録の事例には数えていない。[公開 Issue](https://github.com/Gubra-ApS/LSFM-mouse-brain-atlas/issues) · [別配布物の Issue 2](https://github.com/Gubra-ApS/Multi-modal-mouse-brain-atlas/issues/2) |

## RF005で採用した方法と評価

文献調査後、RF005では外形と内部の目印を合わせ、左右の側脳室を3Dの空洞として追跡した。最後の補正では線条体側の壁を固定し、中央側の壁を左右方向に動かした。左右の壁の位置、中央の組織の幅と中点をそれぞれ評価した。補正に使った断面と、最後の補正から外した断面の結果は実行記録に分けて記載している。[実装と使用方法](../../../src/lightsheet/README.md#anatomical-refinement) · [RF005の測定結果と制約](../../../plan_and_log/2026-11-27-lightsheet-setup.md#native-waxholm-registration-and-anatomical-checks)

## 調査範囲

- 公式 GitHub REST API で open・closed の両方を取得し、PR を除いた件名と本文を検索した。対象は ABBA 245件、BrainJ 16件、brainreg 113件、aMAP Python 27件、mBrainAligner 収録リポジトリ12件、Gubra の原著配布リポジトリ0件。該当例は個別の返信も読んだ。開発者の返信と利用者の改善報告を区別した。公開先をまたぐ網羅的な不在証明ではない。
- Google Drive とローカルの Paperpile 書誌を検索した。Botta らの出版版とプレプリントの書誌を確認した。他の主要論文は主に公開原著・著者公開稿・公式ドキュメントで照合した。ライブラリへの追加は行っていない。
- 数値は研究ごとの撮像法、動物種、構造、正解作成法に依存する。この文献比較に合わせた RF005 の再登録や新しい精度測定は行っていない。
