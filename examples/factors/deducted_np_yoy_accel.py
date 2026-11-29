def factor(fields):
    """扣非归母净利润同比增速变化；需要已接入公告时间对齐的财报面板。"""
    if "deducted_np_yoy_accel" not in fields:
        raise ValueError("尚未加载财报PIT面板，请先按docs/PERFORMANCE_GROWTH_FACTORS.md准备数据")
    return fields["deducted_np_yoy_accel"].copy()
