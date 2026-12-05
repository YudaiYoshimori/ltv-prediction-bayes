# Databricksでの開発・本番運用の設計

**この文書は設計です。** 2章の軽量モデルは手元で試作しましたが、Databricksの部分は実装も確認もしていません。
製品の仕様は2026年12月時点の公式ドキュメントなどに基づきます。名称は現在のものを使います。

| 以前の名称 | 現在の名称 |
|---|---|
| Databricks Workflows / Jobs | Lakeflow Jobs |
| Databricks Asset Bundles | Declarative Automation Bundles(以下「バンドル」) |
| Lakehouse Monitoring | Data profiling |
| Feature Store | Feature Store(Unity Catalog の特徴量テーブル / Feature Views) |

## 0. 前提(違っていれば設計が変わります)

- クラウドは **AWS**。**日本市場、東京リージョン**(`ap-northeast-1`)
- 顧客数は**1万人**、購買履歴は**1年**。**軽く計算することを優先**する
- 説明変数は、ゲームプレイ時間の代わりに**気温・天気などの外部変数**を使う
- 推論は**バッチ**(日次または週次)。リアルタイムAPIは作らない
- 入力は、アプリの購買イベントと、地域ごとの気象データ
- 環境は `dev` / `staging` / `prod` の3つ。Unity Catalog のカタログで分ける
- 本番へは**コードを展開**し、本番データでの学習は `prod` で行う

## 1. 全体像

```mermaid
flowchart LR
    E["購買ログ(S3)"] --> F["特徴量作成<br/>(日次)"]
    W["気象の実績と予報"] --> F
    F --> FT[("特徴量テーブル")]
    FT --> TR["学習<br/>(月次)"]
    TR --> ML["MLflow<br/>記録と登録"]
    TR --> V["検証ゲート"]
    V -->|合格| CH["Champion"]
    CH --> SC["推論<br/>(日次)"]
    FT --> SC
    SC --> P[("予測と<br/>パラメータ")]
    P --> CP["施策の割り当て"]
    CP --> LOG[("配布ログ")]
    P --> MON["監視<br/>ドリフトと精度"]
    FT --> MON
    LOG --> MON
    MON -->|基準を超えた| AL["通知・再学習の判断"]
    AL --> TR
```

## 2. 外部変数(気象)を入れるモデル

### 今のコードとの違い

今のモデルでは、説明変数 `z` は購買間隔にだけ効き、**1つの間隔の中では変わりません**。気温や天気は毎日変わるため、式の変更が必要です。

### 試作した範囲(`ltv_pred_Abe/src/weather_model.py`)

| 項目 | 試作 | 後で |
|---|---|---|
| 気象の入れ先 | 購買ペースのみ | 離脱率 |
| 気象の係数 | 全顧客で共通 | 顧客ごと(階層) |
| 変数 | 気温、雨 | 平年差、曜日・祝日、施策の有無 |
| 推定 | 経験ベイズ(Laplace近似) | 必要ならMCMCと比較 |

ダミーデータの結果と限界は、READMEにあります。以下の式のうち、離脱率の $\gamma$ は未実装( $\gamma = 0$ )です。

### 影響の入れ先

| 入れ先 | 意味 | 方針 |
|---|---|---|
| 購買ペース | 暑い日は早く次を買う | **最初に入れる** |
| 離脱率(生存) | 気象の影響で、アプリで買わなくなる | 次の段階で入れて比べる |

離脱は直接観測できず、気象は同じ地域の全員に共通です。そのため「涼しくて間隔が空いた」のか「離脱した」のかは、区別が難しくなります。
離脱率にだけ入れると、一時的な買い控えを離脱と取り違えるおそれがあります。両方を試せる形にして、バックテストで良くなる場合だけ採用します。

### 式

顧客 $i$、前回の購買からの日数 $s$、暦の日付 $t$ とします。 $x_t$ は顧客の地域のその日の気象です。

**購買ペース**(その日に購買する確率。前日まで買っていない場合):

```math
p_i(s, t) = 1 - \frac{1 + \exp\bigl(-a_i + b_i (s-1) + \beta_i^{\top} x_t\bigr)}{1 + \exp\bigl(-a_i + b_i s + \beta_i^{\top} x_t\bigr)}
```

$x_t$ がずっと一定なら、今のモデルの生存関数と同じ形になります( $s = 0$ にすぐ再購買する確率を除く。数値でも一致を確認しました)。 $\beta$ が正の変数は、購買を早めます。式では $x_t$ に地域の違いも含みます。

**離脱率**(その日に離脱する確率):

```math
\nu_i(t) = 1 - \exp\bigl(-\mu_i \, e^{\gamma^{\top} w_t}\bigr)
```

- $\beta$ は、まず**全顧客で共通**にします(1人1年分では、個人ごとの効果はほとんど推定できないと考えます)
- $\gamma$ は**全顧客で共通**。顧客ごとには推定できないと考えます
- $w_t$ は、直近28日の平均気温の平年差のような**ゆっくり変わる変数**にします
- $\gamma = 0$ なら、離脱率は今と同じ一定の値です

### 変数の候補

| 変数 | 狙い |
|---|---|
| 日最高気温(例: 25℃を超えた分) | 暑さで飲料が増える |
| 気温の平年差 | 季節の割に暑い・寒い |
| 降水の有無・降水量 | 外出が減る |
| 曜日・祝日 | 気象と混ざらないように入れる |
| 年周期(sin / cos) | 気温以外の季節要因と分ける |
| 自社の施策の有無 | クーポンの影響を気象の影響と取り違えないために必須 |

**今回は1年分の前提です。** 1年分では、気温の効果と、ほかの季節要因・事業の伸び・施策を分けられません。係数は「気温の効果」と断定せず、季節をまとめた効果として扱います。地域が複数あると区別しやすくなります。2年目がたまったら見直します。年周期の項は、気温と重なるため、1年分の間は入れません。

### 予測の計算の変更

- 今の CLTV の再生方程式は、説明変数が一定である前提のため、使えなくなります。
- 代わりに、「前回の購買からの日数」ごとの確率を、1日ずつ更新して計算します。翌月の購買確率と、割引後の購買回数が求まります。
- 尤度も日単位に書き換えます。試作は `weather_model.py` にまとめ、今の `hierarchical.py` は残しています。

**将来の気象**は分からないため、次のように置きます。

| 期間 | 使う値 |
|---|---|
| 約2週間先まで | 気象の予報 |
| それ以降(CLTVの1年) | 平年値(試作の方法)。重くなければ、過去の各年を当てはめて平均する |

気温の平均値を1本入れる方法は簡単ですが、式が非線形なので、結果の平均とは一致しません。

### 採用の判断

1. ダミーデータに気温の効果を加え、係数が戻るかを確認する
2. (A) 気象なし、(B) 購買ペースのみ、(C) 購買ペースと離脱率 をバックテストで比べる

今の飲料ダミーデータには季節の波があり、それを持たないモデルは購買本数を多く予測しました。最初の検証に使えます。

## 3. リポジトリ構成(案)

```text
.
├── databricks.yml                  # バンドル定義(dev / staging / prod)
├── resources/
│   ├── weather_job.yml
│   ├── feature_job.yml
│   ├── training_job.yml
│   ├── inference_job.yml
│   └── monitoring_job.yml
├── conf/
│   └── model.yml                   # 推定の設定、検証の基準値、監視のしきい値
├── pyproject.toml                  # wheel を作る
├── src/ltv/
│   ├── core/                       # 今の数式と推定(Sparkに依存しない)
│   ├── data/
│   │   ├── contracts.py            # 入力の列・型・値の範囲
│   │   ├── validate.py
│   │   ├── ingest_weather.py      # 実績と予報の取り込み
│   │   └── build_features.py
│   ├── training/
│   │   ├── train.py
│   │   ├── backtest.py             # 過去時点で学習し、その後の実績と比べる
│   │   ├── validate_model.py       # 検証ゲート
│   │   └── promote.py              # エイリアスの付け替え
│   ├── inference/
│   │   ├── pyfunc_model.py         # MLflowに登録するモデル
│   │   ├── batch_score.py
│   │   └── assign_campaign.py
│   └── monitoring/
│       ├── setup_profiles.py       # Data profiling の作成
│       ├── check_drift.py
│       └── evaluate_matured.py     # 実績がそろった予測の精度確認
├── tests/
│   ├── unit/                       # GitHub Actions で実行
│   └── integration/                # staging で小さいデータを流す
├── docs/
│   └── runbook.md                  # 失敗時の対応と戻し方
└── .github/workflows/
    ├── test.yml
    ├── bundle-validate.yml
    └── deploy.yml
```

- 今の `ltv_pred_Abe/src/` は `src/ltv/core/` に移します。`src` という名前のままだと、wheel にしたときに他と衝突しやすいためです。
- 数式と推定は Spark に依存させません。手元と GitHub Actions でテストできる状態を保ちます。
- ノートブックは調査用に限り、ジョブからは呼びません。

## 4. ① 学習・検証のモジュール化とジョブ

各 `.py` は `main()` を持ち、引数(`--catalog`、`--schema`、`--as-of-date` など)で動かします。wheel にして、ジョブのタスクから呼びます。

| ジョブ | 頻度(案) | タスク(順番) |
|---|---|---|
| 気象 | 日次 | 実績の取り込み → 予報の取り込み(発表日ごとに保存) |
| 特徴量 | 日次 | 入力の検証 → 特徴量作成 |
| 学習 | 月次と、手動 | バックテスト → 学習 → 検証ゲート → 登録 → 昇格 |
| 推論 | 日次(特徴量の後) | Champion の読み込み → 全顧客の推論 → 施策の割り当て |
| 監視 | 日次 | Data profiling の更新 → ドリフト確認 → 精度確認 → 通知 |

**同じ日付で再実行しても結果が重複しないように**、書き込みはキー(`user_id`, `as_of_date`)で上書きします。

### 軽量構成(1万人)

手元(2コア、ダミーデータ1万人・1年)の測定です。Databricks上では測っていません。

| 処理 | 頻度 | 時間 |
|---|---|---|
| 学習(母集団と気象の係数) | 月次 | 約1分半 |
| 顧客ごとの推定(母集団は固定) | 日次 | 約10秒 |
| 予測(1年先まで) | 日次 | 約10秒 |
| 必要メモリ | - | 約1GB |

- **小さい構成1つで足ります。** Spark による分散(`mapInPandas`)、GPU、モデルサービングは使いません。
- 特徴量の作成だけ Spark SQL で行い、推定は pandas / NumPy に取り出して実行します。
- ジョブは当面、「気象 → 特徴量 → 推論」の日次1本と、「学習」の月次1本にまとめます。監視は日次ジョブの最後のタスクにします。
- サーバーレスかジョブ用クラスタかは、起動時間と費用を dev で比べて決めます。

顧客が大きく増えたら(目安として10万人以上)、分割実行を検討します。

## 5. ② MLflow:記録と劣化の確認

### 記録するもの

| 種類 | 内容 |
|---|---|
| パラメータ | warmup、サンプル数、チェーン数、シード、抽出人数、観測期間 |
| タグ | Gitのコミット、バンドルの環境、`as_of_date` |
| データ | 学習に使った特徴量テーブルの名前とバージョン(`mlflow.log_input`) |
| 収束 | `converged`、反復回数(軽量版)。MCMC版は `max_r_hat` など |
| 気象の係数 | $\beta$ の値と、前回からの変化 |
| 精度 | バックテストの指標(下の表) |
| 成果物 | 母集団パラメータ(`m_*`, `s_*`, `omega`)、較正の図、設定ファイル |
| モデル | `pyfunc` として登録(`catalog.schema.ltv_model`) |

モデルの本体は**母集団パラメータと気象の係数**です。推論では、これを固定して顧客ごとのパラメータを求めます。

### 検証ゲート(昇格の条件)

実データには「真のパラメータ」がないため、**過去の時点で学習し、その後の実績と比べます**。基準値は出発点の案で、実データを見て決め直します。

| 指標 | 基準(案) |
|---|---|
| 推定の収束(`converged`) | 収束していること |
| 気象の係数 | 符号と大きさが前回から大きく変わらない |
| 30日以内の購買:予測合計 / 実績合計 | 0.9〜1.1 |
| 30日以内の購買:Brierスコア | 単純な基準モデル(直近90日の頻度)より良い |
| 同上 | 現行の Champion より悪化していない |

以前の試作(季節性なし)は、飲料のダミーデータで購買本数を9〜12%多く予測しました。軽量版をそのデータで確かめることは、まだしていません。

履歴が1年なので、バックテストは「前半9か月で学習し、後半3か月で確認」のようになります。この場合、学習にない季節を予測することになる点に注意します。

CLTV(365日)の実績がそろうのは1年後です。それまでは、30日と90日の実績で代わりに確認します。

### 昇格と戻し方

- 合格した版に `challenger`、昇格した版に `champion` のエイリアスを付けます。推論は常に `champion` を読みます。
- 戻すときは、`champion` を前の版に付け替えます。
- MLflow 3 の deployment jobs(評価 → 承認 → 展開)は、確認時点で **Public Preview**、承認の仕組みは実験的な扱いです。最初は自動の検証ゲートと手動の昇格にし、後で検討します。

## 6. ③ 特徴量とパラメータの保存(Unity Catalog)

| テーブル | 主キー | 主な列 |
|---|---|---|
| `features.customer_purchase` | `user_id`, `as_of_date`(時系列キー) | `purchase_dates`, `expenditures`(配列)、`region`、`recency`、要約値 |
| `features.weather_daily` | `region`, `date` | 観測した気温、降水量、平年差 |
| `features.weather_forecast` | `region`, `target_date`, `issued_date` | 予報値 |
| `features.customer_ltv_params` | `user_id`, `as_of_date`(時系列キー) | `model_version`, `a`, `b`, `mu`, `log_m` |
| `ml.population_params` | `model_version`, `name` | `value`(母集団の平均と標準偏差、気象の係数) |
| `ml.training_snapshot` | `model_version`, `user_id` | 学習に使った行(監視の基準にもする) |
| `ml.predictions` | `user_id`, `as_of_date`, `model_version` | 翌月確率、継続確率、CLTV、状態、要約値 |
| `ml.campaign_log` | `user_id`, `assigned_at` | 施策、割り当て確率、対照群かどうか |

- **学習は特徴量テーブルから**作ります。`FeatureEngineeringClient.create_training_set` を使うと、モデルと特徴量の系譜が Unity Catalog に残ります。時点指定の結合で、将来の情報が混ざらないようにします。
- **学習後のパラメータは出力**です。施策の割り当てや分析で参照しますが、次の学習の入力にはしません(自分の予測を学習し直すことになるため)。
- 公式には新規では Feature Views が推奨されています。ここでは、配列の列と推定パラメータを自分で書き込むため、**特徴量テーブル**を使います。直近N日の集計値は、後で Feature Views にできます。
- `fe.log_model` と `fe.score_batch` による自動結合は、配列の列と独自の `pyfunc` で動くかを、最初に小さく試します。

### 気象データの入手

- 過去の観測値は、気象庁の過去データから取得できます。予報は、2週間気温予報などのCSVが提供されています。
- 気象庁ホームページの内容は、出典を書けば商用でも利用できます。表示用のJSONは仕様が保証されていないため、依存しない構成にします。
- **過去に発表された予報**を後から入手できるかは、確認できていません。**取り込みを早く始めて、発表日ごとに保存する**ことを勧めます。
- 自動で大量に取得する場合の方法(提供元の指定する経路、有償の配信など)は、導入前に確認します。

### 入力の定義で決めること

- 気象は、`region` と日付で結合します。顧客の地域をどう決めるか(登録情報、購入場所など)
- **学習は観測値、推論は予報値**になります。バックテストでは「その時点で出ていた予報」も使い、差を確認します
- 同じ日の複数の購買は、1回にまとめます
- 返品、0円(特典の利用)の扱い。金額は正の値が必要です
- `recency` は `as_of_date` を基準に計算します

## 7. ④ Data profiling:ドリフトの検知

| 対象 | プロファイル | 基準テーブル | 見るもの |
|---|---|---|---|
| `features.customer_purchase` | 時系列 | 学習時のスナップショット | 入力の分布、欠損 |
| `ml.predictions` | 推論 | 学習時の予測 | 予測値の分布 |

- 推論プロファイルには、時刻(`as_of_date`)、モデルID(`model_version`)、予測の列と、分類か回帰かの指定が必要です。購買確率をどう指定するかは、最初に小さく試して決めます。
- 配列の列はそのままでは比べにくいので、**要約値**(直近90日の購買回数・平均間隔・平均金額、`recency`、気温の平年差)を列として持ちます。
- 全期間の累計値は、時間がたつだけで増えて「ドリフト」になります。監視用の要約値は**固定の期間**で計算します。
- 基準テーブルは、時刻の列を除いて、監視対象と同じ列構成にします。
- 結果は `*_drift_metrics` テーブルに出ます。数値の列は PSI などで、`drift_type = 'BASELINE'` を見ます。
- しきい値の案: PSI 0.1以上で注意、0.2以上で対応。SQLアラートで通知します。
- ドリフトだけで自動の再学習はしません。**確認 → 再学習の判断 → 検証ゲート**の順にします。

### 注意:気象は季節で必ず変わる

学習時の1年分と、ある1か月の気温を比べると、毎回ドリフトと判定されます。気温そのものではなく**平年差**を監視するか、前年の同じ時期と比べます。
あわせて、予報と観測の差を記録します。

### 注意:実績が30日遅れて届く

時系列と推論のプロファイルは、標準では**直近30日分**だけを計算します(変更はDatabricksへの相談が必要)。「30日以内に買ったか」の実績は30日後にそろうため、Data profiling の精度指標だけに頼れません。
そこで、精度は `evaluate_matured.py` で計算して、テーブルと MLflow に記録します。Data profiling は主に入力と予測の分布に使います。

## 8. 環境と展開

| 環境 | カタログ | 展開のきっかけ | データ |
|---|---|---|---|
| dev | `ltv_dev` | 開発者が手動 | 抽出またはダミー |
| staging | `ltv_staging` | `main` へのマージ | 本番に近い抽出。統合テストを実行 |
| prod | `ltv_prod` | 承認後(GitHub Environments) | 本番 |

- PR: 単体テストと `databricks bundle validate`
- 展開: `databricks bundle deploy -t <環境>`
- 認証: GitHub Actions の OIDC(workload identity federation)で、長期のトークンを保存しない
- 本番のジョブは、権限を絞ったサービスプリンシパルで実行

### AWSの構成

| 項目 | 内容 |
|---|---|
| リージョン | 東京(`ap-northeast-1`)。サーバーレスのジョブとデータ品質監視は対応地域です |
| 生データ | S3に置き、Unity Catalog の storage credential(IAMロール)と external location で参照 |
| 取り込み | Auto Loader で増分を読み込む |
| ワークスペース | 案: `prod` は分ける。`dev` と `staging` は共用も可 |
| 気象の取得 | ジョブから外部サイトへ接続できるか、ネットワークの設定を確認 |
| 地域情報 | 都道府県などの粗い単位にし、利用目的への同意を確認 |

`databricks.yml` の骨組み(未検証の例):

```yaml
bundle:
  name: ltv-predict
include:
  - resources/*.yml
variables:
  catalog:
    description: Unity Catalog name
targets:
  dev:
    mode: development
    default: true
    variables: { catalog: ltv_dev }
  staging:
    variables: { catalog: ltv_staging }
  prod:
    mode: production
    variables: { catalog: ltv_prod }
```

## 9. 追加の提案(MLエンジニア / MLOpsの視点)

### 本番の前に必須(今のコードに足りないもの)

| 項目 | 理由 |
|---|---|
| 軽量版の実データでの検証 | ダミーデータでしか確認していません。離脱率への気象の影響も未実装です |
| モデルの保存と読み込み | `WeatherModel` にも `HierarchicalEstimator` にも、保存する機能がありません |
| 金額と CLTV の組み立て | 軽量版には金額の推定(`order_value`)がありますが、CLTV(金額)としての精度は未確認です |
| Python 3.12 への対応 | サーバーレス環境バージョン5や Databricks Runtime ML は Python 3.12 です。手元の 3.12.3 で、今のテスト9件は通りました。GitHub Actions にも 3.12 を追加します |
| 依存の固定 | NumPy、JAX などの版が、Databricks の標準の版と違う可能性があります。ジョブの環境定義で固定し、staging で確認します |

### 運用で重要

| 項目 | 内容 |
|---|---|
| 入力の検証 | 列、型、重複、負の間隔、件数の急変。失敗したら後続を止める |
| 対照群の確保 | 施策を一部の顧客に配らず、配布ログに割り当て確率を残す。**効果の測定と再学習に必須** |
| 施策の影響の分離 | クーポンで増えた購買が学習データに入ると、普段の購買ペースが高く見えます。配布の有無を記録して扱いを決める |
| 推論の安全装置 | 件数、欠損、予測の合計が前回から大きく変わったら、配布を止める |
| 手順書 | 失敗時の対応、モデルの戻し方、連絡先 |
| 権限と個人情報 | カタログの権限、利用目的、削除依頼への対応(特徴量、予測、スナップショットのすべて) |
| 費用 | ジョブごとのタグと、予算の通知 |

## 10. 実装の順番(案)

| 段階 | 内容 | 完了の目安 |
|---|---|---|
| 0 | 気象の予報の保存を始める | 日次で蓄積できている |
| 1(試作済み) | 軽量モデル(購買ペースに気象)、ダミーデータで検証 | 係数が戻る。1万人が数分で終わる |
| 2 | 実データで確認、保存と読み込み、金額を含む CLTV | 気象なしと比べて悪化しない |
| 3 | バンドル、日次と月次のジョブ、MLflow | dev で最後まで流れる |
| 4 | バックテスト、検証ゲート、昇格 | 基準値を決める |
| 5 | Data profiling、精度確認、通知 | staging で意図的なドリフトを検知できる |
| 6 | 本番展開、対照群、配布ログ | 少人数から開始 |
| 後で | 離脱率への気象の影響を追加して比較 | 良くなる場合だけ採用 |

## 11. 決める必要があること

1. 顧客の地域が分かる情報があるか
2. 実データのテーブル構成
3. 推論の頻度(日次でよいか)
4. 本番への昇格を誰が承認するか

## 参考(公式ドキュメント)

- [Bundles](https://docs.databricks.com/aws/en/dev-tools/cli/bundle-commands)
- [Feature Store](https://docs.databricks.com/aws/en/machine-learning/feature-store/)
- [時点指定の結合](https://docs.databricks.com/aws/en/machine-learning/feature-store/time-series)
- [MLOps workflows](https://docs.databricks.com/aws/en/machine-learning/mlops/mlops-workflow)
- [MLflow 3 deployment jobs](https://docs.databricks.com/aws/en/mlflow/deployment-job)
- [Data profiling](https://docs.databricks.com/aws/en/data-governance/unity-catalog/data-quality-monitoring/data-profiling/)
- [Data profiling の出力テーブル](https://docs.databricks.com/aws/en/data-governance/unity-catalog/data-quality-monitoring/data-profiling/monitor-output)
- [GitHub Actions の workload identity federation](https://docs.databricks.com/aws/en/dev-tools/auth/provider-github)
- [サーバーレス環境バージョン5](https://docs.databricks.com/aws/en/release-notes/serverless/environment-version/five)
- [Databricks on AWS の機能と地域](https://docs.databricks.com/aws/en/resources/feature-region-support)
- [気象庁ホームページの利用規約](https://www.jma.go.jp/jma/kishou/info/coment.html)
- [気象庁 過去の気象データ・ダウンロード](https://www.data.jma.go.jp/risk/obsdl/index.php)
- [気象データ高度利用ポータルサイト](https://www.data.jma.go.jp/developer/index.html)
