def factor(fields):
    """归母净利润同比增速变化；需要已接入公告时间对齐的财报面板。"""
    if "np_yoy_accel" not in fields:
        raise ValueError("尚未加载财报PIT面板，请先按docs/PERFORMANCE_GROWTH_FACTORS.md准备数据")
    return fields["np_yoy_accel"].copy()
