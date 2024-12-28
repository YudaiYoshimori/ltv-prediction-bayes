# Gini係数
def gini_coefficient(y_true, y_pred):
    # 両方の配列を降順でソート
    sorted_indices = np.argsort(-y_pred)
    sorted_true = y_true[sorted_indices]

    # 累積分布を計算
    cum_actual = np.cumsum(sorted_true)
    sum_actual = np.sum(sorted_true)

    # 正規化して係数を計算
    gini_sum = np.sum((cum_actual / sum_actual) - (np.arange(len(y_true)) + 1) / len(y_true))
    return gini_sum / len(y_true)

# MAE
def calculate_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)

# 分位点チャート
def decile_chart(y_true, y_pred):
    # 両方の配列を降順でソート
    sorted_indices = np.argsort(-y_pred)
    y_true_sorted = y_true[sorted_indices]
    y_pred_sorted = y_pred[sorted_indices]

    # 10等分する
    n = len(y_true) // 10
    actual_means = [np.mean(y_true_sorted[i * n:(i + 1) * n]) for i in range(10)]
    predicted_means = [np.mean(y_pred_sorted[i * n:(i + 1) * n]) for i in range(10)]

    # プロット
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 11), actual_means, marker='o', label='Actual LTV')
    plt.plot(range(1, 11), predicted_means, marker='x', label='Predicted LTV')
    plt.xlabel("Decile")
    plt.ylabel("Average LTV")
    plt.legend()
    plt.title("Decile Chart for Model Calibration")
    plt.show()

# 合わせて
def evaluate_model(y_true, y_pred):
    # Gini係数
    gini = gini_coefficient(y_true, y_pred)
    print(f"Gini Coefficient: {gini:.4f}")

    # MAE
    mae = calculate_mae(y_true, y_pred)
    print(f"Mean Absolute Error (MAE): {mae:.4f}")

    # 分位点チャートのプロット
    decile_chart(y_true, y_pred)