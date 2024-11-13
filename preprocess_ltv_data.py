class Features(TypedDict):
    '''尤度関数の記述に必要な変数を格納する辞書の型を定義

    Args:
        intervals(List[float]): 購買間隔日数のリスト
        recency(float): 最終購買時点から観測打ち切り時点までの経過日数
        expenditures(List[float]) 各購買における支払い金額
        T(float): 観測期間開始から打ち切りまでの経過時間
        playtimes(List[float])：各購買時点で発生したゲームプレイ時間
        last_expenditure(float): 最後の購買金額
        step(int): 購買間隔の数（購買回数 - 1）
    '''
    intervals: List[int]
    recency: float
    expenditures: List[float]
    T: float
    last_expenditure: float
    step: int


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

    def _extract_playtimes(customer_df: pd.DataFrame) -> List[float]:
        '''非線形に比例する形でゲームプレイ時間を生成'''
        intervals = _extract_intervals(customer_df)
        playtimes = [0.5 * 0.8 ** (1.0 * interval) for interval in intervals]
    
        return playtimes

    def _extract_T(customer_df: pd.DataFrame) -> int:
        '''最初の購買が発生してから打ち切りまでの経過時間'''
        observation_end = pd.to_datetime('1998-06-30')
        observation_start = customer_df['date'].min()
        return (observation_end - observation_start).days

    intervals = _extract_intervals(customer_df)
    recency = _extract_recency(customer_df)
    expenditures = _extract_expenditures(customer_df)
    T = _extract_T(customer_df)
    playtimes = _extract_playtimes(customer_df)

    # 最後の購買金額をlast_expenditureとして格納し、expendituresのリストから削除
    last_expenditure = expenditures[-1]
    expenditures = expenditures[:-1]

    # 購買間隔の数（step）を計算
    step = len(intervals)

    result: CustomerFeatures = {
        'customer_id': customer_id,
        'features': {
            'intervals': intervals,
            'recency': recency,
            'expenditures': expenditures,
            'T': T,
            'playtimes': playtimes,
            'last_expenditure': last_expenditure,
            'step': step
        }
    }

    return result