def factor(fields):
    """扣非归母净利润单季度同比增速；需要已接入公告时间对齐的财报面板。"""
    if "deducted_np_yoy" not in fields:
        raise ValueError("尚未加载财报PIT面板，请先按docs/PERFORMANCE_GROWTH_FACTORS.md准备数据")
    return fields["deducted_np_yoy"].copy()
