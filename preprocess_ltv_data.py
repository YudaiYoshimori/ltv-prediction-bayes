class Features(TypedDict):
    '''尤度関数の記述に必要な変数を格納する辞書の型を定義

    Args:
        intervals(List[float]): 購買間隔日数のリスト
        recency(float): 最終購買時点から観測打ち切り時点までの経過日数
        expenditures(List[float]) 各購買における支払い金額
        T(float): 観測期間開始から打ち切りまでの経過時間
        playtimes(List[float])：各購買時点で発生したゲームプレイ時間
    '''
    intervals: List[int]
    recency: float
    expenditures: List[float]
    T: float

class CustomerFeatures(TypedDict):
    customer_id: int
    features: Features

def extract_features(customer_id: int, customer_df: pd.DataFrame) -> CustomerFeatures:
    '''分析対象のユーザーのデータから、尤度の記述に必要な変数を取得します

    Args:
        df(pd.DataFrame): 以下の列が含まれるものです。
            customer_id: int64
            date: datetime64[ns]
            total_amount: float64
    '''

    def _extract_intervals(customer_df: pd.DataFrame) -> List[int]:
        '''各購買の間隔を計算'''
        intervals = customer_df['date'].diff().dt.days.tolist()
        # 先頭が nan になるので取り除く
        return intervals[1:]

    def _extract_recency(customer_df: pd.DataFrame) -> int:
        '''最終購買時点から観測打ち切り時点までの経過日数を計算'''
        observation_end = pd.to_datetime('1998-06-30')
        last_purchase = customer_df['date'].max()
        return (observation_end - last_purchase).days

    def _extract_expenditures(customer_df: pd.DataFrame) -> List[float]:
        '''各時点の購買金額を取得'''
        return customer_df['total_amount'].tolist()
    
    def _extract_pre_expenditures(customer_df: pd.DataFrame) -> List[float]:
        '''一つ前の購買金額を格納したリストを作成'''
        expenditures = _extract_expenditures(customer_df)
        pre_expenditures = expenditures[:-1]  # 最初の要素に0を追加し、最後の要素を削除
        return pre_expenditures
    
    def _extract_playtimes(customer_df: pd.DataFrame) -> List[float]:
        '''購買間隔ごとにゲームプレイ時間を集計'''
        purchase_dates = customer_df['date'].unique()
        play_time = []
        
        for i in range(1, len(purchase_dates)):
            # 2つの購入日付間のデータをフィルタリング
            start_date = purchase_dates[i - 1]
            end_date = purchase_dates[i]
            interval_df = customer_df[(customer_df['date'] > start_date) & (customer_df['date'] <= end_date)]
            # 該当期間の game_time を合計
            play_time.append(interval_df['game_time'].sum())
        
        return play_time

    def _extract_T(customer_df: pd.DataFrame) -> int:
        '''最初の購買が発生してから打ち切りまでの経過時間'''
        observation_end = pd.to_datetime('1998-06-30')
        observation_start = customer_df['date'].min()
        return (observation_end - observation_start).days

    intervals = _extract_intervals(customer_df)
    recency = _extract_recency(customer_df)
    expenditures = _extract_expenditures(customer_df)
    #pre_expenditures = _extract_pre_expenditures(customer_df) #前回購買時の支払額
    T = _extract_T(customer_df)
    playtimes = _extract_playtimes(customer_df)

    result: CustomerFeatures = {
        'customer_id': customer_id,
        'features': {
            'intervals': intervals ,
            'recency': recency,
            'expenditures': expenditures,
            #'pre_expenditures': pre_expenditures,
            'T': T,
            'playtimes':playtimes
        }
    }

    return result